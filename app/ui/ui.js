// App window: switch, QR code, and a Task-Manager-style live panel per connected phone GPU.

const $ = id => document.getElementById(id);
const api = window.phonegpu;
const HISTORY = 60; // seconds of graph history

const panels = new Map(); // worker id -> { el, busy[], link[], last }
let busyToggle = false;

$('power').addEventListener('change', async e => {
  busyToggle = true;
  e.target.disabled = true;
  $('headline').textContent = e.target.checked ? 'Turning on…' : 'Turning off…';
  await api.toggle(e.target.checked);
  e.target.disabled = false;
  busyToggle = false;
});

function render(s) {
  if (!busyToggle) $('power').checked = s.running;
  // The iPhone app's own link does AI only: it is not a GPU (its game page is).
  const phones = s.workers.filter(w => w.ready && !w.native);
  const appLinked = s.workers.some(w => w.ready && w.native);
  const cable = s.urls[0]?.usbHotspot;

  $('headline').textContent = busyToggle ? $('headline').textContent
    : !s.running ? 'Off'
    : phones.length ? `${phones.length} phone GPU${phones.length > 1 ? 's' : ''} live`
    : appLinked ? 'On · iPhone app connected (AI); its Games tab adds the GPU'
    : 'On · waiting for your phone';

  $('off-card').hidden = s.running;
  $('error').hidden = !s.error;
  $('error').textContent = s.error || '';

  // Hide the QR code once a phone is connected; it comes back if the phone leaves.
  const showQr = s.running && !phones.length && !appLinked;
  $('qr-card').hidden = !showQr;
  if (showQr) {
    if (s.qr) {
      $('qr').src = s.qr;
      $('qr').hidden = false;
      $('qr-url').textContent = s.qrUrl;
      $('link-kind').textContent = cable ? '⚡ Using the USB cable' : 'Using Wi-Fi';
      $('link-kind').className = 'link ' + (cable ? 'cable' : 'wifi');
    } else {
      $('qr').hidden = true;
      $('qr-url').textContent = '';
      $('link-kind').textContent = 'No network. Plug in your iPhone and turn on Personal Hotspot, or join Wi-Fi.';
      $('link-kind').className = 'link wifi';
    }
  }
  $('cable-hint').hidden = !s.running || cable || phones.some(p => p.usbCable);

  // Per-phone panels
  const seen = new Set();
  for (const w of phones) {
    seen.add(w.id);
    let p = panels.get(w.id);
    if (!p) {
      const el = $('gpu-tpl').content.firstElementChild.cloneNode(true);
      $('gpus').appendChild(el);
      p = { el, busy: Array(HISTORY).fill(0), link: Array(HISTORY).fill(0), last: null };
      panels.set(w.id, p);
    }
    updatePanel(p, w);
  }
  for (const [id, p] of panels) if (!seen.has(id)) { p.el.remove(); panels.delete(id); }
  renderFeatures(s, phones);
}

function updatePanel(p, w) {
  const now = performance.now();
  const st = w.stats;
  if (p.last) {
    const dt = (now - p.last.t) / 1000;
    if (dt > 0.2) {
      const busy = Math.min(100, ((st.gpuMs - p.last.gpuMs) / 1000 / dt) * 100);
      const mbps = ((st.bytesToPhone + st.bytesFromPhone) - p.last.bytes) / 1e6 / dt;
      p.busy.push(Math.max(0, busy)); p.busy.shift();
      p.link.push(Math.max(0, mbps)); p.link.shift();
      p.last = { t: now, gpuMs: st.gpuMs, bytes: st.bytesToPhone + st.bytesFromPhone };
    }
  } else {
    p.last = { t: now, gpuMs: st.gpuMs, bytes: st.bytesToPhone + st.bytesFromPhone };
  }

  const a = w.info?.adapter || {};
  const q = sel => p.el.querySelector(sel);
  q('.gpu-name').textContent = `${w.isIphone ? 'iPhone' : 'Browser'} GPU ${w.id}`;
  q('.gpu-sub').textContent = [a.vendor, a.architecture].filter(Boolean).join(' · ') || 'WebGPU';
  q('.busy-val').textContent = `${Math.round(p.busy.at(-1))}%`;
  q('.link-val').textContent = `${p.link.at(-1).toFixed(1)} MB/s`;
  q('.ping').textContent = st.rttMs == null ? '–' : `${st.rttMs} ms`;
  q('.jobs').textContent = st.jobs;
  q('.conn').textContent = w.usbCable ? 'USB cable' : 'Wi-Fi';
  q('.wake').textContent = w.phoneStats?.wakeLock ? 'yes' : 'no';
  drawGraph(q('canvas.busy'), p.busy, 100, '#3ddc97');
  drawGraph(q('canvas.link'), p.link, Math.max(1, ...p.link) * 1.2, '#6ea8ff');
}

function drawGraph(canvas, values, max, color) {
  const ctx = canvas.getContext('2d');
  const { width: W, height: H } = canvas;
  ctx.clearRect(0, 0, W, H);
  ctx.strokeStyle = '#1d232c'; ctx.lineWidth = 1;
  for (let i = 1; i < 4; i++) { const y = (H / 4) * i; ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }
  const step = W / (values.length - 1);
  ctx.beginPath();
  values.forEach((v, i) => { const x = i * step, y = H - (v / max) * (H - 4) - 2; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
  ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.stroke();
  ctx.lineTo(W, H); ctx.lineTo(0, H); ctx.closePath();
  ctx.fillStyle = color + '22'; ctx.fill();
}

function addLog(line) {
  const el = $('log');
  el.textContent += line + '\n';
  el.scrollTop = el.scrollHeight;
}

function renderOverlay(on) {
  $('overlay-btn').classList.toggle('on', on);
  $('overlay-pill').textContent = on ? 'ON' : 'OFF';
  $('overlay-sub').textContent = on ? 'Showing over the game · Ctrl+Shift+G to hide' : 'Off · Ctrl+Shift+G';
}
$('overlay-btn').addEventListener('click', async () => renderOverlay(await api.overlay(!$('overlay-btn').classList.contains('on'))));
api.onOverlay(renderOverlay);
api.overlayOn().then(renderOverlay);

api.onState(render);
api.onLog(addLog);
api.state().then(render);
api.logs().then(lines => lines.forEach(addLog));

// ---- games: a list of added games (Steam or any .exe); the chosen one launches
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; }
function showGame(st) {
  if (st.error) gameMessage(st.error);
  const list = $('game-list');
  list.textContent = '';
  for (const g of st.games) {
    const row = el('div', 'model' + (g.exe === st.exe ? ' chosen' : ''));
    const txt = el('div', 'mtxt');
    txt.append(el('span', 'mname', g.name), el('span', 'mnote', g.exe));
    row.append(txt);
    if (g.appid) row.append(el('span', 'chip', 'Steam'));
    if (g.missing) row.append(el('span', 'chip bad', 'missing'));
    else if (g.exe === st.exe) row.append(el('span', 'chip ok', 'chosen'));
    const rm = el('button', 'mbtn', 'Remove');
    rm.addEventListener('click', async e => { e.stopPropagation(); showGame(await api.removeGame(g.exe)); });
    row.append(rm);
    row.addEventListener('click', async () => { gameMessage(''); showGame(await api.selectGame(g.exe)); });
    list.append(row);
  }
  $('game-empty').hidden = st.games.length > 0;
  const ok = !!st.exe;
  $('game-run').disabled = !ok;
  $('game-run-dual').disabled = !ok;
}
function gameMessage(text) {
  $('game-msg').hidden = !text;
  $('game-msg').textContent = text || '';
}
api.game().then(showGame);
$('game-pick').addEventListener('click', async () => { gameMessage(''); showGame(await api.pickGame()); });

let steamList = [];
function renderSteam() {
  const q = $('steam-search').value.trim().toLowerCase();
  const list = $('steam-list');
  list.textContent = '';
  for (const g of steamList.filter(g => !q || g.name.toLowerCase().includes(q))) {
    const row = el('div', 'model');
    const txt = el('div', 'mtxt');
    txt.append(el('span', 'mname', g.name), el('span', 'mnote', g.exe || 'Program not found: you choose it when adding'));
    const add = el('button', 'mbtn primary', 'Add');
    add.addEventListener('click', async e => {
      e.stopPropagation();
      add.disabled = true;
      const st = await api.addSteamGame(g.appid);
      showGame(st);
      if (!st.error) $('steam-panel').hidden = true;
      add.disabled = false;
    });
    row.append(txt, add);
    list.append(row);
  }
}
$('game-steam').addEventListener('click', async () => {
  gameMessage('');
  $('steam-panel').hidden = false;
  $('steam-msg').textContent = 'Looking for Steam games…';
  const r = await api.steamGames();
  steamList = r.games || [];
  $('steam-msg').textContent = !r.steam ? 'Steam is not installed on this laptop.'
    : steamList.length ? `${steamList.length} installed game${steamList.length === 1 ? '' : 's'} (most recently played first).`
    : 'No installed Steam games found.';
  renderSteam();
  $('steam-search').focus();
});
$('steam-search').addEventListener('input', renderSteam);
$('steam-close').addEventListener('click', () => { $('steam-panel').hidden = true; });
$('game-run').addEventListener('click', async () => {
  gameMessage('');
  const r = await api.launchGame('phone');
  if (!r.ok) gameMessage(r.error);
});
$('game-run-dual').addEventListener('click', async () => {
  gameMessage('');
  const r = await api.launchGame('dual');
  if (!r.ok) gameMessage(r.error);
});

// ================================================================ tabs

let tab = localStorage.getItem('tab') || 'phone';
let featureState = { phones: [], gameActive: false, ai: null };
function showTab(name) {
  tab = name;
  localStorage.setItem('tab', name);
  document.querySelectorAll('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  document.querySelectorAll('.pane').forEach(p => { p.hidden = p.id !== 'pane-' + name; });
  updateNotes();
}
document.querySelectorAll('.tabs button').forEach(b => b.addEventListener('click', () => showTab(b.dataset.tab)));
showTab(tab);

function updateNotes() {
  const feature = tab === 'chat' || tab === 'video' || tab === 'speed';
  $('need-phone').hidden = !(feature || tab === 'games') || featureState.phones.length > 0;
  $('game-busy').hidden = !feature || !featureState.gameActive || !featureState.phones.length;
}

function renderFeatures(s, phones) {
  const best = phones.find(p => p.native) || phones.find(p => p.isIphone) || phones.find(p => !p.local) || phones[0] || null;
  featureState = { phones, gameActive: !!s.gameActive, ai: best?.ai || null };
  const engine = s.aiEngine || 'web';
  if (engine !== ai.engine) {
    ai.engine = engine; ai.catalogFor = null; ai.cached = {}; ai.msg = null;
    ai.chosen = localStorage.getItem('ai-model-' + engine) || null;
    setEngineUi(engine);
    api.aiModels().then(setModels);
  }
  updateNotes();
  renderAi();
  const none = !phones.length;
  if (!speed.busy) $('speed-run').disabled = none;
  if (!video.busy) $('video-start').disabled = none || !video.file;
  $('chat-send').disabled = none || chat.busy;
  if (!none) refreshCatalog(false);
}

// ================================================================ AI chat

const ai = { models: [], chosen: localStorage.getItem('ai-model') || null, busy: null, cached: {}, catalog: [], catalogFor: null, engine: null };
const chat = { messages: [], busy: false, id: 0, bubble: null, text: '' };
const SYSTEM = 'You are a helpful assistant running on the user\'s iPhone. Answer clearly and concisely.';
const modelLabel = id => ai.models.find(m => m.id === id)?.label || id;
const aiPhone = () => featureState.phones.length > 0;

function setModels(list) {
  ai.models = list;
  if (!ai.models.some(m => m.id === ai.chosen)) ai.chosen = ai.models[0]?.id || null;
  renderAi();
}
api.aiModels().then(setModels);

// Ask the phone which models it already stores (and for WebLLM's full list), once per connection.
async function refreshCatalog(force) {
  const phone = featureState.phones.find(p => p.native) || featureState.phones.find(p => p.isIphone) || featureState.phones[0];
  if (!phone || (!force && ai.catalogFor === phone.id)) return;
  ai.catalogFor = phone.id;
  const r = await api.aiCatalog(ai.models.map(m => m.id));
  if (!r.ok) { ai.catalogFor = null; return; }
  ai.cached = r.cached || {};
  ai.catalog = r.models || [];
  if (ai.engine === 'native') { renderAi(); return; }
  const sel = $('imp-catalog');
  const have = new Set(ai.models.map(m => m.id));
  sel.innerHTML = '';
  const extra = ai.catalog.filter(m => !have.has(m.id)).sort((a, b) => (a.vramMB || 1e9) - (b.vramMB || 1e9));
  for (const m of extra) {
    const o = document.createElement('option');
    o.value = m.id;
    o.textContent = `${m.id.replace(/-MLC$/, '')}${m.vramMB ? ` · needs about ${(m.vramMB / 1024).toFixed(1)} GB` : ''}`;
    sel.appendChild(o);
  }
  if (!extra.length) sel.innerHTML = '<option value="">Everything in the catalog is already in your list</option>';
  renderAi();
}

function modelState(m) {
  const st = featureState.ai || {};
  if (ai.busy?.model === m.id) return { chip: ai.busy.kind === 'download' ? 'Downloading' : 'Loading', cls: 'busy' };
  if (st.model === m.id) return { chip: 'Loaded', cls: 'live' };
  if (st.crashed === m.id) return { chip: ai.engine === 'native' ? 'Too big' : 'Too big for Safari', cls: 'bad' };
  if (ai.cached[m.id]) return { chip: 'On the phone', cls: 'ok' };
  return { chip: 'Not downloaded', cls: '' };
}

function renderAi() {
  const st = featureState.ai || {};
  const list = $('ai-list');
  list.innerHTML = '';
  for (const m of ai.models) {
    const s = modelState(m);
    const row = document.createElement('div');
    row.className = 'model' + (m.id === ai.chosen ? ' chosen' : '');
    row.innerHTML = `<div class="mtxt"><span class="mname"></span><span class="mnote"></span></div><span class="chip ${s.cls}"></span>`;
    row.querySelector('.mname').textContent = m.label;
    row.querySelector('.mnote').textContent = [m.gb ? `about ${m.gb} GB` : null, m.note].filter(Boolean).join(' · ');
    row.querySelector('.chip').textContent = s.chip;
    row.addEventListener('click', () => { ai.chosen = m.id; localStorage.setItem('ai-model-' + ai.engine, m.id); renderAi(); });
    const add = (label, fn, primary, disabled) => {
      const b = document.createElement('button');
      b.className = 'mbtn' + (primary ? ' primary' : '');
      b.textContent = label;
      b.disabled = !!disabled;
      b.addEventListener('click', e => { e.stopPropagation(); fn(); });
      row.appendChild(b);
    };
    const busy = !!ai.busy || !aiPhone();
    if (!ai.cached[m.id] && st.model !== m.id) add('Download', () => aiRun('download', m.id), false, busy);
    if (st.model !== m.id) add('Use', () => aiRun('load', m.id), true, busy);
    if (ai.cached[m.id] || st.model === m.id) add('Delete', () => aiDeleteModel(m.id), false, busy);
    if (m.imported) add('✕', () => aiRemove(m.id), false, !!ai.busy);
    list.appendChild(row);
  }

  const bar = $('ai-bar');
  const working = ai.busy || st.loading || st.downloading;
  bar.hidden = !working;
  $('ai-op-row').hidden = !(ai.busy?.kind === 'download' || st.downloading);
  if (working) {
    bar.firstElementChild.style.width = `${Math.round((st.progress || 0) * 100)}%`;
    $('ai-status').textContent = st.text ? shorten(st.text) : ai.busy?.kind === 'download' ? 'Starting the download…' : 'Loading on the phone…';
  } else if (ai.msg) {
    $('ai-status').textContent = ai.msg;
  } else if (st.model) {
    $('ai-status').textContent = `Loaded on the iPhone: ${modelLabel(st.model)}. Chat below, or use it from Claude Code.`;
  } else if (st.crashed) {
    $('ai-status').textContent = `${modelLabel(st.crashed)} needed more memory than ${ai.engine === 'native' ? 'iOS gave the app' : 'Safari gives a page on this phone'}. Pick a smaller model.`;
  } else {
    const m = ai.models.find(x => x.id === ai.chosen);
    $('ai-status').textContent = !aiPhone() ? 'Connect your iPhone to download and use models.'
      : m ? `Nothing loaded. Downloads continue where they stopped if the phone drops out.` : 'No model loaded.';
  }
}
function shorten(t) { return t.length > 140 ? t.slice(0, 137) + '…' : t; }

api.onAiProgress(ev => {
  if (ev.kind !== 'progress') return;
  featureState.ai = { ...(featureState.ai || {}), progress: ev.progress, text: ev.text };
  renderAi();
});

async function aiRun(kind, model) {
  ai.busy = { kind, model }; ai.msg = null;
  renderAi();
  const r = kind === 'download' ? await api.aiDownload(model) : await api.aiLoad(model);
  ai.busy = null;
  if (r.ok) {
    ai.cached[model] = true;
    if (kind === 'load') { ai.chosen = model; localStorage.setItem('ai-model-' + ai.engine, model); }
    ai.msg = kind === 'download' ? `${modelLabel(model)} is on the phone. Press Use to load it.` : null;
  } else {
    ai.msg = `${kind === 'download' ? 'Download' : 'Loading'} stopped: ${r.error}`;
  }
  renderAi();
  refreshCatalog(true);
}
async function aiDeleteModel(model) {
  ai.busy = { kind: 'delete', model }; ai.msg = null;
  renderAi();
  const r = await api.aiDelete(model);
  ai.busy = null;
  if (r.ok) { ai.cached[model] = false; ai.msg = `${modelLabel(model)} was removed from the phone's storage.`; }
  else ai.msg = `Could not delete: ${r.error}`;
  renderAi();
}
async function aiRemove(id) {
  setModels(await api.aiRemoveImport(id));
}
$('ai-stop').addEventListener('click', () => api.aiStopDownload());

// ---- importing
function impError(t) { $('imp-error').hidden = !t; $('imp-error').textContent = t || ''; }
$('ai-import-toggle').addEventListener('click', () => {
  $('ai-import').hidden = !$('ai-import').hidden;
  impError('');
  if (!$('ai-import').hidden) refreshCatalog(true);
});
const catalogLibs = () => ai.catalog.map(m => ({ id: m.id, lib: m.lib }));
async function imported(r, chooseLast) {
  if (!r.ok) { impError(r.error); return; }
  if (r.canceled) return;
  impError('');
  setModels(r.models);
  if (chooseLast) { ai.chosen = r.models[r.models.length - 1].id; localStorage.setItem('ai-model-' + ai.engine, ai.chosen); }
  $('ai-import').hidden = true;
  refreshCatalog(true);
}
$('imp-catalog-add').addEventListener('click', async () => {
  const id = $('imp-catalog').value;
  if (!id) return;
  const m = ai.catalog.find(x => x.id === id);
  imported(await api.aiImportCatalog({ id, gb: m?.vramMB ? Math.round(m.vramMB / 102.4) / 10 : null }), true);
});
$('imp-link-add').addEventListener('click', async () => {
  $('imp-link-add').disabled = true;
  imported(await api.aiImportLink({ url: $('imp-url').value, lib: $('imp-lib').value, catalog: catalogLibs() }), true);
  $('imp-link-add').disabled = false;
});
$('imp-folder').addEventListener('click', async () => imported(await api.aiImportFolder({ catalog: catalogLibs() }), true));
$('imp-gguf').addEventListener('click', async () => imported(await api.aiImportGgufFile(), true));

// Which engine the phone runs models with: the iPhone app (GGUF, llama.cpp) or the Safari page (WebLLM).
function setEngineUi(engine) {
  const app = engine === 'native';
  $('ai-title').textContent = app ? 'Models in the PhoneGPU AI app' : 'Models in Safari on your iPhone';
  $('imp-catalog-block').hidden = app;
  $('imp-lib').hidden = app;
  $('imp-folder').hidden = app;
  $('imp-gguf').hidden = !app;
  $('imp-url').placeholder = app ? 'https://huggingface.co/…/resolve/main/model-Q4_K_M.gguf' : 'https://huggingface.co/mlc-ai/Phi-3.5-mini-instruct-q4f16_1-MLC';
  $('imp-link-hint').textContent = app ? 'A single .gguf file (Q4_K_M is a good size). The phone downloads it straight from the link.'
    : 'A model converted for WebLLM. For GGUF models, open the PhoneGPU AI app on the iPhone.';
  $('imp-local-hint').textContent = app ? 'A .gguf file on this laptop. The phone downloads it from here, over the cable, with no internet needed.'
    : 'A model converted for WebLLM (MLC format). The phone downloads it from this laptop, over the cable, with no internet needed. GGUF files need the iPhone app.';
}

// ---- the iPhone app
function appMsg(t, bad) { $('app-msg').textContent = t; $('app-msg').className = 'small ' + (bad ? 'error' : 'dim'); }
function showAppInfo(i) {
  if (!i.tool) { appMsg('The installer (tools\\impactor\\plumesign.exe) is missing.', true); $('app-install').disabled = true; return; }
  const r = i.renew || {};
  if (r.state === 'running' || r.state === 'waiting' || r.state === 'failed') { appMsg(r.message, r.state === 'failed'); return; }
  if (i.installed) {
    const left = Math.ceil((Date.parse(i.expires) - Date.now()) / 86400e3);
    const when = r.state === 'done' ? r.message : `Installed ${new Date(i.installed).toLocaleDateString()}.`;
    appMsg(left > 0 ? `${when} Works for ${left} more day${left === 1 ? '' : 's'}; it renews itself whenever the iPhone is plugged in after 3 days.`
      : 'The app on the iPhone has expired (7 days with a free Apple ID): plug the iPhone in to renew it, or press Install.', left <= 0);
  } else appMsg('');
}
async function refreshAppInfo() { showAppInfo(await api.iphoneAppInfo()); }
api.onIphoneApp(showAppInfo);
setInterval(refreshAppInfo, 60000);
refreshAppInfo();
$('app-install').addEventListener('click', async () => {
  $('app-install').disabled = true;
  appMsg('Getting the latest app build…');
  const r = await api.iphoneAppInstall();
  $('app-install').disabled = false;
  if (r.ok) appMsg(`Opened the install window (app build ${r.built ? new Date(r.built).toLocaleString() : 'latest'}, ${r.sizeMB} MB). Follow the steps there.`);
  else appMsg(r.error, true);
  setTimeout(refreshAppInfo, 60000);
});

// ---- Claude Code
api.claudeInfo().then(i => {
  $('cc-mcp-cmd').textContent = i.mcpCommand;
  $('cc-env').textContent = `set ANTHROPIC_BASE_URL=${i.baseUrl}  &  set ANTHROPIC_AUTH_TOKEN=phonegpu  &  claude`;
});
function ccMsg(t, bad) { $('cc-msg').textContent = t; $('cc-msg').className = 'small ' + (bad ? 'error' : 'ok-text'); }
$('cc-mcp').addEventListener('click', async () => {
  $('cc-mcp').disabled = true;
  const r = await api.claudeAddMcp();
  $('cc-mcp').disabled = false;
  if (r.ok) ccMsg(r.already ? 'Already added. In Claude Code, ask it to use the phone AI.' : 'Added. Start a new Claude Code session, then ask it to use the phone AI (/mcp shows it).');
  else ccMsg(r.error, true);
});
$('cc-open').addEventListener('click', async () => {
  await api.claudeOpen();
  ccMsg(aiPhone() ? 'Opened a Claude Code window that talks to the phone.' : 'Opened Claude Code; connect the phone so it can answer.');
});

function addBubble(role, text) {
  $('chat-empty').hidden = true;
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.textContent = text;
  $('chat-log').appendChild(el);
  $('chat-log').scrollTop = $('chat-log').scrollHeight;
  return el;
}

async function sendChat() {
  const text = $('chat-input').value.trim();
  if (!text || chat.busy || !featureState.phones.length) return;
  $('chat-input').value = '';
  chat.messages.push({ role: 'user', content: text });
  addBubble('user', text);
  chat.busy = true;
  const id = ++chat.id;
  chat.text = '';
  chat.bubble = addBubble('assistant', '…');
  $('chat-send').disabled = true;
  $('chat-stop').hidden = false;
  const t0 = performance.now();
  const r = await api.chat({ id, model: ai.chosen, messages: [{ role: 'system', content: SYSTEM }, ...chat.messages] });
  chat.busy = false;
  $('chat-stop').hidden = true;
  $('chat-send').disabled = !featureState.phones.length;
  if (r.ok) {
    const answer = r.text || chat.text;
    chat.bubble.textContent = answer || '(no answer)';
    chat.messages.push({ role: 'assistant', content: answer });
    const toks = r.usage?.completion_tokens;
    const meta = document.createElement('span');
    meta.className = 'meta';
    const secs = (performance.now() - t0) / 1000;
    meta.textContent = toks ? `${toks} tokens · ${(toks / secs).toFixed(1)} tokens/s on the iPhone` : `${secs.toFixed(1)} s`;
    chat.bubble.appendChild(meta);
  } else {
    chat.bubble.classList.add('error');
    chat.bubble.textContent = chat.text ? chat.text + '\n\n' + r.error : r.error;
    chat.messages.pop(); // let the user retry the same question
  }
  chat.bubble = null;
  $('chat-log').scrollTop = $('chat-log').scrollHeight;
}

api.onChatDelta(({ id, text }) => {
  if (id !== chat.id || !chat.bubble) return;
  chat.text += text;
  chat.bubble.textContent = chat.text;
  $('chat-log').scrollTop = $('chat-log').scrollHeight;
});
$('chat-send').addEventListener('click', sendChat);
$('chat-stop').addEventListener('click', () => api.chatStop(chat.id));
$('chat-input').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
$('chat-new').addEventListener('click', () => {
  if (chat.busy) return;
  chat.messages = [];
  $('chat-log').querySelectorAll('.msg').forEach(m => m.remove());
  $('chat-empty').hidden = false;
});

// ================================================================ video

const video = { file: null, busy: false };
const fmtMB = b => b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : (b / 1e6).toFixed(1) + ' MB';
const fmtTime = s => { s = Math.round(s); const m = Math.floor(s / 60); return m ? `${m}m ${String(s % 60).padStart(2, '0')}s` : `${s}s`; };
function videoError(t) { $('video-error').hidden = !t; $('video-error').textContent = t || ''; }

$('video-pick').addEventListener('click', async () => {
  if (video.busy) return;
  const r = await api.pickVideo();
  if (!r) return;
  videoError('');
  $('video-done').hidden = true;
  $('video-status').textContent = '';
  $('video-path').textContent = r.path;
  if (!r.ok) {
    video.file = null;
    $('video-info').textContent = '';
    videoError(r.error);
  } else {
    video.file = r.path;
    $('video-info').textContent = `${r.codec} · ${r.width}×${r.height} · ${r.fps.toFixed(r.fps % 1 ? 2 : 0)} fps · ${fmtTime(r.seconds)} · ` +
      `${fmtMB(r.bytes)}${r.audio ? ' · with sound' : ' · no sound'}`;
  }
  $('video-start').disabled = !video.file || !featureState.phones.length;
});

$('video-start').addEventListener('click', async () => {
  if (!video.file || video.busy) return;
  videoError('');
  $('video-done').hidden = true;
  video.busy = true;
  $('video-start').disabled = true;
  $('video-pick').disabled = true;
  $('video-cancel').hidden = false;
  $('video-bar').hidden = false;
  $('video-bar').firstElementChild.style.width = '0%';
  $('video-status').textContent = 'Starting on the iPhone…';
  const r = await api.videoStart({ input: video.file, codec: $('video-codec').value, size: $('video-size').value, quality: $('video-quality').value });
  video.busy = false;
  $('video-pick').disabled = false;
  $('video-cancel').hidden = true;
  $('video-start').disabled = !featureState.phones.length;
  if (r.ok) {
    $('video-bar').firstElementChild.style.width = '100%';
    $('video-status').textContent = `${r.frames} frames in ${fmtTime(r.seconds)} (${(r.frames / r.seconds).toFixed(0)} fps)`;
    $('video-result').textContent = `Saved: ${r.codec} ${r.width}×${r.height}, ${fmtMB(r.bytes)} (was ${fmtMB(r.inBytes)})`;
    $('video-done').hidden = false;
  } else {
    $('video-bar').hidden = true;
    $('video-status').textContent = '';
    if (!r.cancelled) videoError(r.error === 'cancelled' ? 'Cancelled.' : r.error);
  }
});
$('video-cancel').addEventListener('click', () => api.videoCancel());
$('video-show').addEventListener('click', () => api.showVideo());
api.onVideoProgress(p => {
  if (p.stage === 'video') {
    $('video-bar').firstElementChild.style.width = `${Math.round((p.done / p.total) * 100)}%`;
    $('video-status').textContent = `${p.done} / ${p.total} frames · ${p.fps.toFixed(0)} fps · ${fmtMB(p.outBytes)} written` +
      (p.etaSec != null && p.done ? ` · about ${fmtTime(p.etaSec)} left` : '');
  } else if (p.stage === 'audio') {
    $('video-status').textContent = 'Copying the sound…';
  } else if (p.stage === 'finishing') {
    $('video-status').textContent = 'Writing the file…';
  }
});

// ================================================================ speed test

const speed = { busy: false };
api.onSpeedStep(t => { $('speed-status').textContent = t; });

// The same arithmetic test on this laptop's GPU, for comparison.
async function laptopGflops() {
  if (!navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) return null;
  const device = await adapter.requestDevice();
  try {
    const b = await api.gpuBench();
    const module = device.createShaderModule({ code: b.wgsl });
    const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } });
    const buf = device.createBuffer({ size: b.groups * 256 * 16, usage: GPUBufferUsage.STORAGE });
    const bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
    const run = async repeat => {
      const enc = device.createCommandEncoder();
      const pass = enc.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bg);
      for (let i = 0; i < repeat; i++) pass.dispatchWorkgroups(b.groups);
      pass.end();
      const t = performance.now();
      device.queue.submit([enc.finish()]);
      await device.queue.onSubmittedWorkDone();
      return performance.now() - t;
    };
    await run(1);
    let best = Infinity;
    for (let i = 0; i < 3; i++) best = Math.min(best, await run(b.repeat));
    return b.flops * b.repeat / (best / 1000) / 1e9;
  } finally {
    device.destroy();
  }
}

const fmtGf = g => g == null ? 'n/a' : g >= 1000 ? (g / 1000).toFixed(2) + ' TFLOPS' : g.toFixed(0) + ' GFLOPS';
$('speed-run').addEventListener('click', async () => {
  if (speed.busy) return;
  speed.busy = true;
  $('speed-run').disabled = true;
  $('speed-verdict').innerHTML = '';
  $('speed-status').textContent = 'Starting…';
  const r = await api.speedTest();
  let laptop = null;
  if (r.ok) {
    $('speed-status').textContent = 'Measuring this laptop\'s GPU…';
    laptop = await laptopGflops().catch(() => null);
  }
  speed.busy = false;
  $('speed-run').disabled = !featureState.phones.length;
  if (!r.ok) { $('speed-status').textContent = 'Speed test failed: ' + r.error; return; }
  $('speed-status').textContent = '';
  $('speed-results').hidden = false;
  $('sp-ping').textContent = `${r.pingMs.toFixed(0)} ms`;
  $('sp-up').textContent = `${r.upMBs.toFixed(1)} MB/s`;
  $('sp-down').textContent = `${r.downMBs.toFixed(1)} MB/s`;
  $('sp-conn').textContent = r.usbCable ? 'USB cable' : 'Wi-Fi';
  $('sp-phone').textContent = fmtGf(r.phoneGflops);
  $('sp-laptop').textContent = fmtGf(laptop);

  const v = [];
  const up = r.upMBs;
  if (up < 5) v.push(`<b>Link: too slow for games</b> (${up.toFixed(1)} MB/s). AI chat works well; video converts at about the speed the file can be sent.`);
  else if (up < 25) v.push(`<b>Link: OK for AI and video</b>, borderline for games (${up.toFixed(1)} MB/s).`);
  else v.push(`<b>Link: fast</b> (${up.toFixed(1)} MB/s). Good for everything this app does.`);
  if (r.pingMs > 30) v.push(`<b>Ping ${r.pingMs.toFixed(0)} ms</b> is high: games will feel laggy. A USB cable usually gets this under 5 ms.`);
  if (laptop && r.phoneGflops) {
    const x = r.phoneGflops / laptop;
    v.push(x >= 1 ? `<b>The iPhone GPU is ${x.toFixed(1)}× faster</b> than this laptop's at raw maths.`
      : `<b>This laptop's GPU is ${(1 / x).toFixed(1)}× faster</b> than the iPhone's at raw maths.`);
  }
  if (!r.usbCable) v.push('For the fastest link, use the USB cable with Personal Hotspot (see the Phone tab).');
  $('speed-verdict').innerHTML = v.map(t => `<li>${t}</li>`).join('');
});
