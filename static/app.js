'use strict';
/* No inline scripts, no CDN, no innerHTML with data: every value from the server is written with textContent. */

const $ = (id) => document.getElementById(id);
const TERMINAL = new Set(['done', 'error', 'cancelled']);
let token = sessionStorage.getItem('mom_token');
let tokenExp = Number(sessionStorage.getItem('mom_exp') || 0);
let me = null;
let refreshTimer = null;
const current = { id: null, abort: null };

class ApiError extends Error {
  constructor(status, message, details, code) { super(message); this.status = status; this.details = details; this.code = code; }
}

/* ------------------------------------------------------------------ helpers */
function el(tag, text, cls) { const n = document.createElement(tag); if (text != null) n.textContent = text; if (cls) n.className = cls; return n; }
function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }
function show(n, on = true) { n.hidden = !on; }
function fmtDate(s) { return s ? new Date(s).toLocaleString() : ''; }
function fmtDur(sec) { if (!sec) return ''; const m = Math.round(sec / 60); return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`; }
function sleep(ms, signal) {
  return new Promise((res) => { const t = setTimeout(res, ms); signal?.addEventListener('abort', () => { clearTimeout(t); res(); }, { once: true }); });
}
function errText(e) {
  if (e instanceof ApiError && Array.isArray(e.details) && e.details.length) return `${e.message}: ${e.details.map((d) => `${d.field} ${d.problem}`).join('; ')}`;
  return e.message || 'Something went wrong';
}

async function api(path, opts = {}) {
  const headers = new Headers(opts.headers || {});
  if (token) headers.set('Authorization', `Bearer ${token}`);
  const res = await fetch(path, { ...opts, headers });
  if (res.status === 401 && token && !path.startsWith('/api/auth/login')) { signOut('Your session expired. Please sign in again.'); throw new ApiError(401, 'Session expired'); }
  if (!res.ok) {
    let msg = res.statusText, details;
    try { const b = await res.json(); msg = b.error?.message || msg; details = b.error?.details; } catch { /* not JSON */ }
    if (res.status === 429) msg += ` (try again in ${res.headers.get('Retry-After') || 'a few'} s)`;
    throw new ApiError(res.status, msg, details);
  }
  return res;
}
const json = async (path, opts) => (await api(path, opts)).json();
const postJson = (path, body) => json(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });

/* ------------------------------------------------------------------ auth */
function setSession(t) {
  token = t.access_token; tokenExp = t.expires_at;
  sessionStorage.setItem('mom_token', token); sessionStorage.setItem('mom_exp', String(tokenExp));
  clearTimeout(refreshTimer);
  const ms = Math.max(5000, (tokenExp - 120) * 1000 - Date.now());
  refreshTimer = setTimeout(async () => { try { setSession(await postJson('/api/auth/refresh', {})); } catch { /* 401 handler signs out */ } }, ms);
}
function signOut(message) {
  fetch('/api/auth/logout', { method: 'POST', credentials: 'same-origin' }).catch(() => {});
  stopStream(); clearTimeout(refreshTimer);
  token = null; me = null; sessionStorage.clear();
  show($('app'), false); show($('whoami'), false); show($('auth'));
  const e = $('auth-error'); e.textContent = message || ''; show(e, !!message);
}
async function enterApp() {
  me = await json('/api/auth/me');
  $('who-text').textContent = `${me.email} · ${me.tenant_name}`;
  $('retention-note').textContent = `Results are kept for ${me.retention_hours} hours and then securely deleted. You can delete them sooner.`;
  show($('auth'), false); show($('app')); show($('whoami'));
  await refreshList();
  const m = /^#job=([0-9a-f]{32})$/.exec(location.hash);
  if (m) openJob(m[1]); else showNew();
}
async function authSubmit(path, body, errBox) {
  show(errBox, false);
  try { setSession(await postJson(path, body)); await enterApp(); } catch (e) { errBox.textContent = errText(e); show(errBox); }
}
$('form-login').addEventListener('submit', (ev) => { ev.preventDefault(); authSubmit('/api/auth/login', { email: $('login-email').value, password: $('login-password').value }, $('auth-error')); });
$('form-register').addEventListener('submit', (ev) => { ev.preventDefault(); authSubmit('/api/auth/register', { tenant_name: $('reg-tenant').value, email: $('reg-email').value, password: $('reg-password').value }, $('auth-error')); });
$('tab-login').addEventListener('click', () => { $('tab-login').classList.add('active'); $('tab-register').classList.remove('active'); show($('form-login')); show($('form-register'), false); });
$('tab-register').addEventListener('click', () => { $('tab-register').classList.add('active'); $('tab-login').classList.remove('active'); show($('form-register')); show($('form-login'), false); });
$('logout').addEventListener('click', () => signOut(''));

/* ------------------------------------------------------------------ job list */
async function refreshList() {
  const jobs = await json('/api/jobs?limit=50');
  const ul = $('job-list'); clear(ul); show($('job-list-empty'), jobs.length === 0);
  for (const j of jobs) {
    const li = el('li'); const b = el('button'); b.type = 'button';
    if (j.id === current.id) b.classList.add('active');
    b.append(el('span', j.title || 'Untitled meeting', 't'));
    const s = el('span', null, 's'); s.append(el('span', j.status, `badge ${j.status}`), document.createTextNode(fmtDate(j.created_at)));
    b.append(s); b.addEventListener('click', () => openJob(j.id)); li.append(b); ul.append(li);
  }
}

/* ------------------------------------------------------------------ new meeting form */
function showNew() { stopStream(); current.id = null; location.hash = ''; show($('view-job'), false); show($('view-new')); refreshList(); }
$('new-job').addEventListener('click', showNew);

function updateVoiceConsent() { show($('consent-voice-row'), $('samples').children.length > 0); }
$('add-sample').addEventListener('click', () => {
  const row = el('div', null, 'sample');
  const name = el('input'); name.placeholder = 'Name, e.g. Asha'; name.maxLength = 60; name.required = true;
  const file = el('input'); file.type = 'file'; file.required = true; file.accept = '.mp4,.m4a,.mov,.mkv,.webm,.avi,.mp3,.wav,.flac,.ogg,.aac';
  const rm = el('button', 'Remove', 'secondary small'); rm.type = 'button';
  rm.addEventListener('click', () => { row.remove(); updateVoiceConsent(); });
  for (const [label, input] of [['Name', name], ['Clip', file]]) { const l = el('label', label); l.append(input); row.append(l); }
  row.append(rm); $('samples').append(row); updateVoiceConsent();
});

/* One Idempotency-Key per logical upload. If the response is lost (network drop, 503, "still uploading"), the SAME key
   is sent again and the server returns the original job instead of creating a duplicate that would waste GPU time. */
function upload(formData, key, onProgress) {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest(); x.open('POST', '/api/jobs'); x.setRequestHeader('Authorization', `Bearer ${token}`);
    x.setRequestHeader('Idempotency-Key', key);
    x.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
    x.onerror = () => reject(new ApiError(0, 'Network error during upload'));
    x.onload = () => {
      let body = {}; try { body = JSON.parse(x.responseText); } catch { /* ignore */ }
      if (x.status === 401) { signOut('Your session expired. Please sign in again.'); return reject(new ApiError(401, 'Session expired')); }
      if (x.status >= 200 && x.status < 300) return resolve(body);
      reject(new ApiError(x.status, body.error?.message || `Upload failed (${x.status})`, body.error?.details, body.error?.code));
    };
    x.send(formData);
  });
}

async function uploadWithRetry(formData, key, onProgress) {
  for (let attempt = 0; ; attempt++) {
    try { return await upload(formData, key, onProgress); } catch (e) {
      const retryable = e.status === 0 || e.status === 503 || (e.status === 409 && e.code === 'request_in_progress');
      if (!retryable || attempt >= 3) throw e;
      $('new-error').textContent = 'Connection problem, retrying…'; show($('new-error'));
      await sleep(Math.min(2000 * (attempt + 1), 8000));
      show($('new-error'), false);
    }
  }
}

$('form-new').addEventListener('submit', async (ev) => {
  ev.preventDefault(); show($('new-error'), false);
  const rows = [...$('samples').children]; const hasSamples = rows.length > 0;
  if (!$('consent-recording').checked) return fail('Please confirm the recording consent.');
  if (hasSamples && !$('consent-voice').checked) return fail('Please confirm consent for the voice samples.');
  const fd = new FormData();
  fd.append('video', $('video').files[0]);
  for (const [k, id] of [['title', 'title'], ['date', 'date'], ['location', 'location'], ['num_speakers', 'num-speakers']]) { const v = $(id).value.trim(); if (v) fd.append(k, v); }
  fd.append('recording_consent', 'true'); fd.append('voice_sample_consent', String(hasSamples && $('consent-voice').checked));
  for (const r of rows) { const [n, f] = r.querySelectorAll('input'); fd.append('sample_names', n.value.trim()); fd.append('sample_files', f.files[0]); }
  const btn = $('submit-new'), prog = $('upload-progress'); btn.disabled = true; prog.value = 0; show(prog);
  try {
    const created = await uploadWithRetry(fd, crypto.randomUUID(), (p) => { prog.value = p; });
    $('form-new').reset(); clear($('samples')); updateVoiceConsent();
    await refreshList(); openJob(created.job_id);
  } catch (e) { fail(errText(e)); } finally { btn.disabled = false; show(prog, false); }
  function fail(msg) { $('new-error').textContent = msg; show($('new-error')); }
});

/* ------------------------------------------------------------------ job view */
function stopStream() { current.abort?.abort(); current.abort = null; }

async function openJob(id) {
  stopStream(); current.id = id; location.hash = `job=${id}`;
  show($('view-new'), false); show($('view-job'));
  for (const n of ['results', 'transcript-box', 'job-error', 'conn-note', 'cancel-job', 'delete-job']) show($(n), false);
  $('job-title').textContent = 'Loading…'; show($('progress-box'));
  try {
    const job = await json(`/api/jobs/${id}`); renderJob(job); refreshList();
    if (TERMINAL.has(job.status)) { if (!job.purged) await loadResult(); } else startStream(id);
  } catch (e) { $('job-title').textContent = 'Meeting'; $('job-error').textContent = errText(e); show($('job-error')); }
}

function renderJob(job) {
  if (job.id !== current.id) return;
  $('job-title').textContent = job.title || 'Untitled meeting';
  const bits = [fmtDate(job.created_at), job.meeting_date, job.location, fmtDur(job.media_seconds)].filter(Boolean);
  if (job.expires_at && !job.purged) bits.push(`kept until ${fmtDate(job.expires_at)}`);
  $('job-meta').textContent = bits.join(' · ');
  const active = !TERMINAL.has(job.status);
  show($('progress-box'), active); setProgress(job.progress, job.cancel_requested ? 'Cancelling…' : (job.stage_label || (job.status === 'queued' ? 'Queued' : '')));
  show($('cancel-job'), active && !job.cancel_requested); show($('delete-job'), !active && !job.purged);
  const err = job.status === 'error' ? (job.error_message || 'Processing failed') : job.status === 'cancelled' ? 'This job was cancelled.' : job.purged ? 'The data for this meeting was deleted.' : '';
  $('job-error').textContent = err; show($('job-error'), !!err);
}
function setProgress(p, label) { $('bar-fill').style.width = `${Math.round((p || 0) * 100)}%`; $('stage-label').textContent = label || ''; }

async function loadResult() {
  const id = current.id; const r = await json(`/api/jobs/${id}/result`); if (id !== current.id) return;
  renderJob(r.job);
  const fill = (ul, items) => { clear(ul); (items.length ? items : ['None recorded.']).forEach((t) => ul.append(el('li', t))); };
  if (r.minutes) {
    const m = r.minutes;
    $('r-summary').textContent = m.summary; fill($('r-attendees'), m.attendees); fill($('r-discussion'), m.discussion_points); fill($('r-decisions'), m.decisions);
    const tb = $('r-actions').tBodies[0]; clear(tb);
    if (!m.action_items.length) { const tr = el('tr'); const td = el('td', 'None recorded.'); td.colSpan = 3; tr.append(td); tb.append(tr); }
    for (const a of m.action_items) { const tr = el('tr'); [a.action, a.owner, a.deadline].forEach((v) => tr.append(el('td', v))); tb.append(tr); }
    clear($('notes-list')); m.verification_notes.forEach((n) => $('notes-list').append(el('li', n))); show($('notes-box'), m.verification_notes.length > 0);
    const sb = $('r-speakers').tBodies[0]; clear(sb);
    for (const [spk, s] of Object.entries(r.speakers)) { const tr = el('tr'); [spk, s.name || '—', s.score ?? '', s.margin ?? '', s.reason.replaceAll('_', ' ')].forEach((v) => tr.append(el('td', String(v)))); sb.append(tr); }
    const q = $('r-quality'); clear(q);
    for (const [k, v] of Object.entries(r.job.quality || {})) { q.append(el('dt', k.replaceAll('_', ' ')), el('dd', String(v))); }
    show($('results'));
  }
  if (r.transcript) { $('r-transcript').textContent = r.transcript; show($('transcript-box')); $('dl-transcript').hidden = false; }
  $('dl-minutes').hidden = !r.minutes;
}

/* ------------------------------------------------------------------ live updates (SSE over fetch, resumable) */
async function readSse(body, onEvent, signal) {
  const reader = body.getReader(), dec = new TextDecoder(); let buf = '';
  while (!signal.aborted) {
    const { value, done } = await reader.read(); if (done) return false;
    buf += dec.decode(value, { stream: true });
    let i;
    while ((i = buf.indexOf('\n\n')) !== -1) {
      const block = buf.slice(0, i); buf = buf.slice(i + 2);
      let id = null, data = '';
      for (const line of block.split('\n')) { if (line.startsWith('id:')) id = line.slice(3).trim(); else if (line.startsWith('data:')) data += line.slice(5).trim(); }
      if (data && (await onEvent(id, data))) return true;
    }
  }
  return true;
}

async function startStream(id) {
  const ctl = new AbortController(); current.abort = ctl; let lastId = null, backoff = 1000;
  while (!ctl.signal.aborted && current.id === id) {
    try {
      const headers = { Authorization: `Bearer ${token}` }; if (lastId) headers['Last-Event-ID'] = lastId;
      const res = await fetch(`/api/jobs/${id}/events`, { headers, signal: ctl.signal });
      if (res.status === 401) { signOut('Your session expired. Please sign in again.'); return; }
      if (res.status === 404) return;
      if (!res.ok) throw new Error(`stream ${res.status}`);
      show($('conn-note'), false); backoff = 1000;
      if (await readSse(res.body, async (evId, data) => { if (evId) lastId = evId; return handleEvent(id, JSON.parse(data)); }, ctl.signal)) return;
    } catch (e) {
      if (ctl.signal.aborted) return;
      $('conn-note').textContent = 'Connection lost. Reconnecting…'; show($('conn-note'));
    }
    await sleep(backoff, ctl.signal); backoff = Math.min(backoff * 2, 15000);
  }
}

async function handleEvent(id, ev) {
  if (id !== current.id) return true;
  switch (ev.type) {
    case 'stage': case 'progress': setProgress(ev.progress, ev.label); return false;
    case 'snapshot': setProgress(ev.progress, ev.label || ev.status); return false;
    case 'transcript_ready': try { await loadResult(); } catch { /* partial result not ready yet */ } return false;
    case 'done': case 'error': case 'cancelled':
      renderJob(await json(`/api/jobs/${id}`)); if (ev.type === 'done' || ev.type === 'error') { try { await loadResult(); } catch { /* no content */ } }
      refreshList(); return true;
    case 'timeout': $('conn-note').textContent = 'Live updates paused. Reload the page to resume.'; show($('conn-note')); return true;
    default: return false;
  }
}

/* ------------------------------------------------------------------ actions */
$('cancel-job').addEventListener('click', async () => {
  try { renderJob(await postJson(`/api/jobs/${current.id}/cancel`, {})); refreshList(); } catch (e) { $('job-error').textContent = errText(e); show($('job-error')); }
});
$('delete-job').addEventListener('click', async () => {
  if (!confirm('Permanently delete this meeting’s transcript and minutes now? This cannot be undone.')) return;
  try { await api(`/api/jobs/${current.id}`, { method: 'DELETE' }); showNew(); } catch (e) { $('job-error').textContent = errText(e); show($('job-error')); }
});
async function download(path, name) {
  try {
    const blob = await (await api(path)).blob(); const a = el('a'); a.href = URL.createObjectURL(blob); a.download = name; document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  } catch (e) { $('job-error').textContent = errText(e); show($('job-error')); }
}
$('dl-minutes').addEventListener('click', () => download(`/api/jobs/${current.id}/minutes.md`, `minutes-${current.id.slice(0, 8)}.md`));
$('dl-transcript').addEventListener('click', () => download(`/api/jobs/${current.id}/transcript.txt`, `transcript-${current.id.slice(0, 8)}.txt`));

/* ------------------------------------------------------------------ boot */
(async () => {
  try { const cfg = await (await fetch('/api/auth/config')).json(); show($('tab-register'), !!cfg.registration_open); } catch { /* ignore */ }
  if (token && tokenExp * 1000 > Date.now()) {
    try { setSession({ access_token: token, expires_at: tokenExp }); await enterApp(); return; } catch { signOut(''); }
  }
  show($('auth'));
})();
