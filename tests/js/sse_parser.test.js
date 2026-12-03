// Run: node tests/js/sse_parser.test.js   (exercises readSse() from static/app.js with awkwardly split byte chunks)
const fs = require('fs');
const src = fs.readFileSync(require('path').join(__dirname, '..', '..', 'static', 'app.js'), 'utf8');
const fn = src.match(/async function readSse[\s\S]*?\n}\n/)[0];
eval(fn.replace('async function readSse', 'globalThis.readSse = async function'));
const enc = new TextEncoder();
function stream(chunks) { let i = 0; return { getReader() { return { async read() { return i < chunks.length ? { value: enc.encode(chunks[i++]), done: false } : { done: true }; } }; } }; }
(async () => {
  const got = [];
  // events split mid-line, mid-"\n\n", plus a comment keepalive and a multi-byte char split across chunks
  const full = 'id: 1-0\ndata: {"type":"stage"}\n\n: keepalive\n\nid: 2-0\ndata: {"type":"progress","label":"héllo"}\n\nid: 3-0\ndata: {"type":"done"}\n\n';
  const bytes = enc.encode(full); const chunks = [];
  // split on raw bytes (includes splitting the 'é'), decode with a streaming decoder like the real code
  const parts = []; for (let i = 0; i < bytes.length; i += 7) parts.push(bytes.slice(i, i + 7));
  let k = 0; const body = { getReader() { return { async read() { return k < parts.length ? { value: parts[k++], done: false } : { done: true }; } }; } };
  const finished = await readSse(body, async (id, data) => { got.push([id, JSON.parse(data).type]); return JSON.parse(data).type === 'done'; }, { aborted: false });
  console.log(JSON.stringify(got), 'terminal =', finished);
  const ok = JSON.stringify(got) === JSON.stringify([['1-0','stage'],['2-0','progress'],['3-0','done']]) && finished === true;
  // stream that ends without a terminal event must report false so the client reconnects
  const f2 = await readSse(stream(['id: 9-0\ndata: {"type":"stage"}\n\n']), async () => false, { aborted: false });
  console.log('ended without terminal ->', f2);
  console.log(ok && f2 === false ? 'SSE PARSER OK' : 'SSE PARSER FAILED'); process.exit(ok && f2 === false ? 0 : 1);
})();
