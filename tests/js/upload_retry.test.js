// Run: node tests/js/upload_retry.test.js   (exercises uploadWithRetry() from static/app.js with a stubbed upload)
const fs = require('fs');
const src = fs.readFileSync(require('path').join(__dirname, '..', '..', 'static', 'app.js'), 'utf8');
const body = src.match(/async function uploadWithRetry[\s\S]*?\n}\n/)[0];
class ApiError extends Error { constructor(status, message, details, code) { super(message); this.status = status; this.code = code; } }
const make = (script) => {
  const calls = []; let i = 0;
  const ctx = { calls, ApiError, sleep: async () => {}, show: () => {}, $: () => ({ textContent: '' }),
    upload: async (fd, key) => { calls.push(key); const step = script[Math.min(i++, script.length - 1)]; if (step instanceof Error) throw step; return step; } };
  const fn = new Function(...Object.keys(ctx), `${body}; return uploadWithRetry;`)(...Object.values(ctx));
  return { fn, calls };
};
(async () => {
  let ok = true; const check = (name, cond) => { console.log((cond ? 'PASS ' : 'FAIL ') + name); ok = ok && cond; };
  // network drop twice, then success: same key every time, resolves with the job
  let t = make([new ApiError(0, 'net'), new ApiError(0, 'net'), { job_id: 'x' }]);
  const r = await t.fn({}, 'KEY-1', () => {});
  check('retries network errors with the SAME key', r.job_id === 'x' && t.calls.length === 3 && new Set(t.calls).size === 1);
  // 503 and "request in progress" are retryable
  t = make([new ApiError(503, 'full'), new ApiError(409, 'busy', null, 'request_in_progress'), { job_id: 'y' }]);
  check('retries 503 and 409 request_in_progress', (await t.fn({}, 'K', () => {})).job_id === 'y');
  // client errors are NOT retried
  for (const [status, code] of [[422, 'validation_error'], [415, 'unsupported_media'], [429, 'quota_exceeded'], [413, 'x'], [409, 'conflict']]) {
    t = make([new ApiError(status, 'no', null, code)]);
    let threw = false; try { await t.fn({}, 'K', () => {}); } catch (e) { threw = e.status === status; }
    check(`does not retry ${status}/${code}`, threw && t.calls.length === 1);
  }
  // gives up after 3 retries (4 attempts total)
  t = make([new ApiError(0, 'net')]);
  let gaveUp = false; try { await t.fn({}, 'K', () => {}); } catch (e) { gaveUp = true; }
  check('gives up after 4 attempts', gaveUp && t.calls.length === 4);
  process.exit(ok ? 0 : 1);
})();
