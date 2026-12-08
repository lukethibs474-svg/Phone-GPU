// PhoneGPU desktop app: one switch to turn the laptop side on, a QR code for the phone,
// and a live view of connected phone GPUs.

import { app, BrowserWindow, dialog, globalShortcut, ipcMain, shell } from 'electron';
import { spawn } from 'node:child_process';
import { constants as osConstants, setPriority } from 'node:os';
import { appendFileSync, closeSync, existsSync, openSync, readFileSync, readSync, readdirSync, statSync, writeFileSync } from 'node:fs';
import { basename, dirname, extname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import QRCode from 'qrcode';
import { AI_MODELS, GPU_BENCH, PhoneGpuDaemon } from '../phonegpud/daemon.js';
import { probeVideo, transcodeVideo } from './video.js';
import { steamGames } from './steam.js';
import { GameOverlay } from './overlay.js';

const here = dirname(fileURLToPath(import.meta.url));
const daemon = new PhoneGpuDaemon();
const overlay = new GameOverlay(here, daemon);
const OVERLAY_HOTKEY = 'CommandOrControl+Shift+G';
overlay.onChange = on => win?.webContents.send('overlay-on', on);
const logs = [];
let win = null;
let qrFor = null;
let qrImage = null;
let lastError = null;

if (!app.requestSingleInstanceLock()) app.quit();
// A running game keeps the laptop's CPU busy; this app passes every frame's work on to the phone,
// so it must not wait behind the game for CPU time.
try { setPriority(process.pid, osConstants.priority.PRIORITY_HIGH); }
catch { try { setPriority(process.pid, osConstants.priority.PRIORITY_ABOVE_NORMAL); } catch {} }
// Dual-GPU mode renders on this laptop's GPU too: use the fast one, not the power-saving one.
app.commandLine.appendSwitch('force_high_performance_gpu');
app.on('second-instance', () => { if (win) { win.show(); win.focus(); } });

daemon.on('log', line => {
  logs.push(line);
  if (logs.length > 200) logs.shift();
  win?.webContents.send('log', line);
});

async function snapshot() {
  const status = daemon.status();
  const best = status.urls[0] || null;
  if (best?.qr !== qrFor) {
    qrFor = best?.qr || null;
    qrImage = qrFor
      ? await QRCode.toDataURL(qrFor, { margin: 1, width: 560, color: { dark: '#0b0d10', light: '#ffffff' } })
      : null;
  }
  return { ...status, qr: qrImage, qrUrl: qrFor, error: lastError };
}

async function push() {
  if (win && !win.isDestroyed()) win.webContents.send('state', await snapshot());
}

ipcMain.handle('state', () => snapshot());
ipcMain.handle('overlay', (_e, on) => { overlay.toggle(on); return overlay.on; });
ipcMain.handle('overlay-state', () => overlay.on);
ipcMain.handle('logs', () => logs);

// ---- games: pick an .exe here and start it through the launcher (no drag-and-drop needed)
const root = join(here, '..');
const gameFile = () => join(app.getPath('userData'), 'game.json');
// game.json: { exe: the chosen game, games: [{ name, exe, appid? }] } (older files have only exe)
function gameList() {
  let d = {};
  try { d = JSON.parse(readFileSync(gameFile(), 'utf8')); } catch {}
  const games = Array.isArray(d.games) ? d.games.filter(g => g?.exe) : [];
  if (d.exe && !games.some(g => g.exe === d.exe)) games.unshift({ name: basename(d.exe, extname(d.exe)), exe: d.exe });
  return { exe: d.exe && games.some(g => g.exe === d.exe) ? d.exe : games[0]?.exe || null, games };
}
function saveGames(d) { writeFileSync(gameFile(), JSON.stringify(d, null, 2)); return gameState(); }
const gameState = () => {
  const d = gameList();
  return { ...d, games: d.games.map(g => ({ ...g, missing: !existsSync(g.exe) })) };
};
const savedGame = () => gameList().games.find(g => g.exe === gameList().exe) || null;
function addGame(entry) {
  const d = gameList();
  d.games = [entry, ...d.games.filter(g => g.exe.toLowerCase() !== entry.exe.toLowerCase())];
  d.exe = entry.exe;
  return saveGames(d);
}
ipcMain.handle('game', () => gameState());
ipcMain.handle('pick-game', async () => {
  const r = await dialog.showOpenDialog(win, {
    title: 'Choose the game to run on your iPhone', properties: ['openFile'],
    filters: [{ name: 'Programs', extensions: ['exe'] }],
  });
  if (r.canceled || !r.filePaths[0]) return gameState();
  const exe = r.filePaths[0];
  // A game inside a Steam library keeps its Steam id, so it starts the Steam way.
  const steamGame = (await steamGames().catch(() => ({ games: [] }))).games
    .find(g => exe.toLowerCase().startsWith(g.folder.toLowerCase() + '\\'));
  return addGame({ name: steamGame?.name || basename(exe, extname(exe)), exe, ...(steamGame ? { appid: steamGame.appid } : {}) });
});
ipcMain.handle('steam-games', () => steamGames().catch(e => ({ steam: null, games: [], error: e.message })));
ipcMain.handle('add-steam-game', async (_e, appid, exe) => {
  const g = (await steamGames()).games.find(x => x.appid === String(appid));
  if (!g) return { ...gameState(), error: 'That game is not installed in Steam any more.' };
  let chosen = exe || g.exe;
  if (!chosen) {
    const r = await dialog.showOpenDialog(win, { title: `Choose ${g.name}'s program`, defaultPath: g.folder, properties: ['openFile'],
      filters: [{ name: 'Programs', extensions: ['exe'] }] });
    if (r.canceled || !r.filePaths[0]) return gameState();
    chosen = r.filePaths[0];
  }
  return addGame({ name: g.name, exe: chosen, appid: g.appid });
});
ipcMain.handle('select-game', (_e, exe) => { const d = gameList(); if (d.games.some(g => g.exe === exe)) d.exe = exe; return saveGames(d); });
ipcMain.handle('remove-game', (_e, exe) => {
  const d = gameList();
  d.games = d.games.filter(g => g.exe !== exe);
  if (d.exe === exe) d.exe = d.games[0]?.exe || null;
  return saveGames(d);
});
// Dual-GPU mode: a hidden worker page in this app renders every other frame on the laptop's GPU.
let laptopGpu = null;
function openLaptopGpu() {
  if (laptopGpu && !laptopGpu.isDestroyed()) return;
  laptopGpu = new BrowserWindow({
    show: false, width: 480, height: 360, title: 'PhoneGPU laptop GPU',
    webPreferences: { backgroundThrottling: false, contextIsolation: true, sandbox: true },
  });
  laptopGpu.loadURL(`http://127.0.0.1:${daemon.localPort}/worker?autostart=1`);
  laptopGpu.on('closed', () => { laptopGpu = null; });
  daemon.log('dual GPU: the laptop GPU worker is starting');
}
function closeLaptopGpu() {
  if (laptopGpu && !laptopGpu.isDestroyed()) laptopGpu.destroy();
  laptopGpu = null;
}

ipcMain.handle('launch-game', async (_e, mode) => {
  const game = savedGame();
  const exe = game?.exe;
  const dual = mode === 'dual';
  if (!exe) return { ok: false, error: 'Choose the game first.' };
  if (!existsSync(exe)) return { ok: false, error: `${game.name} is not at ${exe} any more (uninstalled or moved?). Add it again.` };
  if (!daemon.status().running) return { ok: false, error: 'Turn the switch on and connect your iPhone first.' };
  if (dual) {
    openLaptopGpu();
    // give the page a moment to connect, so the game sees both GPUs from its first frame
    for (let i = 0; i < 40 && !daemon.status().workers.some(w => w.ready && w.local); i++) await new Promise(r => setTimeout(r, 100));
    if (!daemon.status().workers.some(w => w.ready && w.local)) daemon.log('dual GPU: the laptop GPU is not ready yet; the game starts on the phone and adds it when it is');
  } else {
    closeLaptopGpu();
  }
  // The launcher needs a console window: it asks before downloading DXVK and reports problems.
  const script = join(root, 'launcher', 'run-on-phone.ps1');
  spawn('cmd.exe', ['/c', 'start', 'PhoneGPU game', 'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script, exe],
    { cwd: root, detached: true, stdio: 'ignore', windowsHide: false, env: { ...process.env, PHONEGPU_DUAL_GPU: dual ? '1' : '0', PHONEGPU_STEAM_APPID: game.appid || '' } }).unref();
  daemon.log(dual ? `starting ${game.name} in dual-GPU mode (iPhone + laptop GPU)` : `starting ${game.name} on the iPhone GPU`);
  return { ok: true };
});
// ---- speed test: link and phone GPU (the laptop GPU half runs in the window, ui.js)
ipcMain.handle('speed-test', async () => {
  try { return { ok: true, ...(await daemon.speedTest(step => win?.webContents.send('speed-step', step))) }; }
  catch (e) { return { ok: false, error: e.message }; }
});
ipcMain.handle('gpu-bench', () => ({ wgsl: GPU_BENCH.wgsl, groups: GPU_BENCH.groups, repeat: GPU_BENCH.repeat, flops: GPU_BENCH.flops }));

// ---- AI chat: the model runs in Safari on the phone
const chats = new Map(); // request id -> handle with stop()
// Imported models live in the app's settings; the daemon serves folder imports to the phone.
const aiFile = () => join(app.getPath('userData'), 'ai-models.json');
const loadImports = () => { try { return JSON.parse(readFileSync(aiFile(), 'utf8')); } catch { return []; } };
const saveImports = list => { writeFileSync(aiFile(), JSON.stringify(list, null, 2)); daemon.setCustomModels(list); };
daemon.setCustomModels(loadImports());
const aiCall = async fn => { try { return { ok: true, ...((await fn()) || {}) }; } catch (e) { return { ok: false, error: e.message }; } };
const sendAi = ev => win?.webContents.send('ai-progress', ev);
ipcMain.handle('ai-models', () => daemon.allModels());
ipcMain.handle('ai-load', (_e, model) => aiCall(() => daemon.aiLoad(model, sendAi)));
ipcMain.handle('ai-download', (_e, model) => aiCall(() => daemon.aiDownload(model, sendAi)));
ipcMain.handle('ai-stop-download', () => { daemon.aiStopDownload(); return true; });
ipcMain.handle('ai-delete', (_e, model) => aiCall(() => daemon.aiDelete(model)));
ipcMain.handle('ai-catalog', (_e, check) => aiCall(() => daemon.aiCatalog(check)));
ipcMain.handle('ai-remove-import', (_e, id) => { saveImports(loadImports().filter(m => m.id !== id)); return daemon.allModels(); });
const safeId = t => String(t).replace(/[^A-Za-z0-9._-]+/g, '-').slice(0, 80);
const gbOfIndex = idx => Math.round((idx?.records || []).reduce((s, r) => s + (r.nbytes || 0), 0) / 1e8) / 10 || null;
function addImport(entry) {
  const list = loadImports().filter(m => m.id !== entry.id);
  list.push(entry);
  saveImports(list);
  return daemon.allModels();
}
// One of WebLLM's own models (from the phone's catalog): WebLLM already knows where it lives.
ipcMain.handle('ai-import-catalog', (_e, { id, gb }) => aiCall(() => ({ models: addImport({ id, label: id.replace(/-MLC$/, ''), gb }) })));
// A link to an MLC-format model (Hugging Face), plus its WebGPU library (.wasm) unless WebLLM knows it.
ipcMain.handle('ai-import-link', (_e, { url, lib, label, catalog }) => aiCall(async () => {
  url = String(url || '').trim().replace(/\/+$/, '');
  if (/\.gguf(\?.*)?$/i.test(url)) return { models: await importGgufLink(url, label) };
  if (!/^https:\/\//.test(url)) throw new Error('Paste the https:// link of the model (for example a huggingface.co/mlc-ai/… page).');
  const base = /^https:\/\/huggingface\.co\/[^/]+\/[^/]+$/.test(url) ? url + '/resolve/main/' : url + '/';
  const cfg = await fetch(base + 'mlc-chat-config.json').then(r => r.ok ? r.json() : null).catch(() => null);
  if (!cfg) throw new Error('That link has no mlc-chat-config.json: the phone can only run models converted for WebLLM (MLC format, e.g. the mlc-ai models on Hugging Face). GGUF files do not work in Safari.');
  let idx = null;
  for (const n of ['ndarray-cache.json', 'tensor-cache.json']) { idx = await fetch(base + n).then(r => r.ok ? r.json() : null).catch(() => null); if (idx) break; }
  const id = safeId(url.split('/').pop());
  const known = (catalog || []).find(m => m.id === id);
  lib = String(lib || '').trim() || known?.lib || '';
  if (!lib) throw new Error('This model is not in WebLLM\'s list, so it also needs its WebGPU library: paste the link of its .wasm file.');
  const gb = gbOfIndex(idx);
  return { models: addImport({ id, label: label || id.replace(/-MLC$/, ''), gb,
    record: { model: url, model_id: id, model_lib: lib, vram_required_MB: gb ? Math.round(gb * 1100) : undefined, overrides: { context_window_size: 4096 } } }) };
}));
// A folder on this laptop holding an MLC-format model; the phone downloads it from here over the cable.
ipcMain.handle('ai-import-folder', (_e, { catalog } = {}) => aiCall(async () => {
  const r = await dialog.showOpenDialog(win, { title: 'Choose the folder of an MLC / WebLLM model', properties: ['openDirectory'] });
  if (r.canceled || !r.filePaths[0]) return { canceled: true };
  const dir = r.filePaths[0];
  const has = f => existsSync(join(dir, f));
  if (!has('mlc-chat-config.json')) throw new Error('That folder has no mlc-chat-config.json. Choose the folder of a model converted for WebLLM (MLC format); GGUF files do not work in Safari.');
  const idxName = ['ndarray-cache.json', 'tensor-cache.json'].find(has);
  if (!idxName) throw new Error('That folder has no ndarray-cache.json (the list of weight files).');
  const idx = JSON.parse(readFileSync(join(dir, idxName), 'utf8'));
  const missing = (idx.records || []).map(x => x.dataPath).filter(f => !has(f));
  if (missing.length) throw new Error(`${missing.length} weight file(s) are missing from the folder, for example ${missing[0]}.`);
  const id = safeId(basename(dir));
  const wasm = readdirSync(dir).find(f => f.endsWith('.wasm'));
  const known = (catalog || []).find(m => m.id === id);
  if (!wasm && !known?.lib) throw new Error('Put the model\'s WebGPU library (.wasm file) in the folder too: this model is not in WebLLM\'s list.');
  const gb = gbOfIndex(idx);
  const path = `/models/${encodeURIComponent(id)}/`;
  return { models: addImport({ id, label: id.replace(/-MLC$/, ''), gb, folder: dir,
    record: { model: path, model_id: id, model_lib: wasm ? path + encodeURIComponent(wasm) : known.lib,
      vram_required_MB: gb ? Math.round(gb * 1100) : undefined, overrides: { context_window_size: 4096 } } }) };
}));

// GGUF models run in the PhoneGPU iPhone app (llama.cpp). A Hugging Face page link becomes its
// download link; the phone downloads the file itself.
async function importGgufLink(url, label) {
  if (!/^https:\/\//.test(url)) throw new Error('Paste the https:// link of the .gguf file.');
  url = url.replace(/^(https:\/\/huggingface\.co\/[^/]+\/[^/]+)\/blob\//, '$1/resolve/');
  const head = await fetch(url, { method: 'HEAD', redirect: 'follow' }).catch(() => null);
  if (!head || !head.ok) throw new Error(`That link did not answer (${head ? head.status : 'no connection'}). Use the file's download link.`);
  const bytes = Number(head.headers.get('x-linked-size') || head.headers.get('content-length')) || null;
  const file = decodeURIComponent(url.split('?')[0].split('/').pop());
  if (/-0000[1-9]-of-\d+\.gguf$/i.test(file)) throw new Error('That model is split into several files; pick a single-file .gguf (for example a Q4_K_M one).');
  const id = safeId(file.replace(/\.gguf$/i, '')).toLowerCase();
  return addImport({ id, label: label || file.replace(/\.gguf$/i, ''), gb: bytes ? Math.round(bytes / 1e8) / 10 : null, engine: 'gguf',
    record: { url, file, bytes } });
}
ipcMain.handle('ai-import-gguf-file', () => aiCall(async () => {
  const r = await dialog.showOpenDialog(win, { title: 'Choose a .gguf model file', properties: ['openFile'], filters: [{ name: 'GGUF models', extensions: ['gguf'] }] });
  if (r.canceled || !r.filePaths[0]) return { canceled: true };
  const path = r.filePaths[0], file = basename(path);
  const head = Buffer.alloc(4);
  const fd = openSync(path, 'r');
  try { readSync(fd, head, 0, 4, 0); } finally { closeSync(fd); }
  if (head.toString('latin1') !== 'GGUF') throw new Error('That file is not a GGUF model.');
  const bytes = statSync(path).size;
  const id = safeId(file.replace(/\.gguf$/i, '')).toLowerCase();
  return { models: addImport({ id, label: file.replace(/\.gguf$/i, ''), gb: Math.round(bytes / 1e8) / 10, engine: 'gguf', folder: dirname(path),
    record: { url: `/models/${encodeURIComponent(id)}/${encodeURIComponent(file)}`, file, bytes } }) };
}));

// ---- The PhoneGPU iPhone app: built on GitHub's Macs (ios-build branch), signed and installed
// over USB with the user's Apple ID by Impactor's plumesign (launcher/install-iphone-app.ps1).
const impactorDir = join(root, 'tools', 'impactor');
const runGit = (args, opts = {}) => new Promise((resolve, reject) => {
  const p = spawn('git', ['-C', root, ...args], { windowsHide: true, ...opts });
  const out = [], err = [];
  p.stdout.on('data', d => out.push(d)); p.stderr.on('data', d => err.push(d));
  p.on('error', reject);
  p.on('close', code => code === 0 ? resolve(Buffer.concat(out)) : reject(new Error(Buffer.concat(err).toString().trim() || `git exited ${code}`)));
});
const lastInstallFile = join(impactorDir, 'last-install.json');
const plumesign = join(impactorDir, 'plumesign.exe');
const ipaFile = join(impactorDir, 'PhoneGPUAI.ipa');
// Auto-renewal state, shown on the AI tab.
const renew = { state: 'idle', message: '', at: null, plugged: [] };
function iphoneAppInfo() {
  let installed = null;
  try { installed = JSON.parse(readFileSync(lastInstallFile, 'utf8').replace(/^﻿/, '')).installed; } catch {}
  return {
    tool: existsSync(plumesign),
    installed, expires: installed ? new Date(Date.parse(installed) + 7 * 86400e3).toISOString() : null,
    renew: { ...renew, plugged: renew.plugged.length > 0 },
  };
}
/** Gets the newest app build from GitHub into tools\impactor\PhoneGPUAI.ipa. */
async function fetchIpa() {
  try {
    await runGit(['fetch', '--quiet', 'origin', 'ios-build']);
  } catch (e) {
    throw new Error(/couldn't find remote ref|not found/i.test(e.message)
      ? 'The iPhone app has not been built yet: GitHub builds it a few minutes after the code is pushed. Try again shortly.'
      : /does not appear to be a git repository|No such remote|not a git repository/i.test(e.message)
        ? 'This PhoneGPU folder is not linked to its GitHub repository yet.'
        : `Could not get the app build from GitHub: ${e.message}`);
  }
  let ipa;
  try {
    ipa = await runGit(['show', 'origin/ios-build:PhoneGPUAI.ipa'], { maxBuffer: 1 << 30 });
  } catch (e) {
    throw new Error(`Could not unpack the app build: ${e.message}`);
  }
  writeFileSync(ipaFile, ipa);
  let built = null;
  try { built = JSON.parse((await runGit(['show', 'origin/ios-build:build.json'])).toString()).built; } catch {}
  return { built, sizeMB: Math.round(ipa.length / 1e5) / 10 };
}
ipcMain.handle('iphone-app-info', () => iphoneAppInfo());
ipcMain.handle('iphone-app-install', async () => {
  if (!existsSync(plumesign)) return { ok: false, error: 'tools\\impactor\\plumesign.exe is missing.' };
  if (renew.state === 'running') return { ok: false, error: 'The app is being renewed on the iPhone right now; wait a minute.' };
  try {
    const r = await fetchIpa();
    const script = join(root, 'launcher', 'install-iphone-app.ps1');
    spawn('cmd.exe', ['/c', 'start', 'Install PhoneGPU AI', 'powershell.exe', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script],
      { cwd: root, detached: true, stdio: 'ignore', windowsHide: false }).unref();
    daemon.log('installing the PhoneGPU iPhone app (see the install window)');
    return { ok: true, ...r };
  } catch (e) {
    return { ok: false, error: e.message };
  }
});

// ---- Automatic renewal: a free Apple ID's app stops working after 7 days. When the iPhone is
// plugged in by USB and the app was installed more than RENEW_AFTER_DAYS ago, it is signed and
// installed again in the background with the Apple ID saved by the first install. Never during a
// game or an AI answer: reinstalling closes the app on the phone.
const RENEW_AFTER_DAYS = 3;
const RENEW_RETRY_MS = 30 * 60e3;
const RENEW_TIMEOUT_MS = 6 * 60e3;
const renewLog = join(root, 'logs', 'iphone-renew.log');
let lastRenewTry = 0;
// USB serial (as Windows shows it) -> the iPhone's UDID: newer iPhones put a dash after 8 digits.
const udidOf = serial => /^[0-9A-F]{24}$/i.test(serial) ? `${serial.slice(0, 8)}-${serial.slice(8)}` : serial;
const runPlumesign = (args, ms) => new Promise(resolve => {
  // stdin closed: if plumesign wants to ask anything (a password, a code), it fails instead of waiting.
  const p = spawn(plumesign, args, { cwd: impactorDir, windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });
  let out = '';
  p.stdout.on('data', d => { out += d; }); p.stderr.on('data', d => { out += d; });
  const t = setTimeout(() => { out += '\n(timed out)'; p.kill(); }, ms);
  p.on('error', e => { clearTimeout(t); resolve({ code: -1, out: out + e.message }); });
  p.on('close', code => { clearTimeout(t); resolve({ code, out }); });
});
function renewLogWrite(text) {
  try { appendFileSync(renewLog, `\n==== ${new Date().toISOString()}\n${text}\n`); } catch {}
}
function setRenew(state, message) {
  Object.assign(renew, { state, message, at: new Date().toISOString() });
  win?.webContents.send('iphone-app', iphoneAppInfo());
}
function phoneBusy() {
  const gaming = Date.now() - (daemon.lastRenderAt || 0) < 60e3;
  return gaming || (daemon.aiReqs?.size || 0) > 0;
}
async function maybeRenew() {
  const serial = renew.plugged[0];
  if (!serial || renew.state === 'running' || !existsSync(plumesign)) return;
  const info = iphoneAppInfo();
  if (!info.installed) return; // never installed from here: the Install button does the first one
  if (Date.now() - Date.parse(info.installed) < RENEW_AFTER_DAYS * 86400e3) return;
  if (Date.now() - lastRenewTry < RENEW_RETRY_MS) return;
  if (phoneBusy()) {
    if (renew.state !== 'waiting') setRenew('waiting', 'The iPhone app will renew itself once the game or AI answer is finished.');
    return;
  }
  lastRenewTry = Date.now();
  setRenew('running', 'Renewing the app on the plugged-in iPhone…');
  daemon.log('renewing the PhoneGPU iPhone app (plugged in by USB)');
  try {
    const accounts = await runPlumesign(['account', 'list'], 30e3);
    if (!/@/.test(accounts.out)) throw new Error('No saved Apple ID: press "Install the iPhone app" once to sign in.');
    try { await fetchIpa(); } catch (e) {
      if (!existsSync(ipaFile)) throw e;
      renewLogWrite(`using the app build already here (${e.message})`);
    }
    const r = await runPlumesign(['sign', '--package', ipaFile, '--apple-id', '--register-and-install', '--udid', udidOf(serial)], RENEW_TIMEOUT_MS);
    renewLogWrite(r.out);
    if (r.code !== 0) {
      const why = /password|2fa|two-factor|verification|code|login|session|unauthori/i.test(r.out)
        ? 'Apple wants you to sign in again: press "Install the iPhone app".'
        : /locked|passcode/i.test(r.out) ? 'Unlock the iPhone; it tries again in 30 minutes (or press Install).'
          : 'It tries again in 30 minutes, or press "Install the iPhone app".';
      throw new Error(`Renewing did not work. ${why} (details: logs\\iphone-renew.log)`);
    }
    writeFileSync(lastInstallFile, JSON.stringify({ installed: new Date().toISOString(), auto: true }, null, 2));
    setRenew('done', `Renewed automatically ${new Date().toLocaleString()}.`);
    daemon.log('the PhoneGPU iPhone app was renewed for another 7 days');
  } catch (e) {
    setRenew('failed', e.message);
    daemon.log(`iPhone app renewal: ${e.message}`);
  }
}
let iphoneWatcher = null;
function watchIphone() {
  const script = join(root, 'launcher', 'watch-iphone.ps1');
  if (!existsSync(script)) return;
  iphoneWatcher = spawn('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script],
    { windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'] });
  let buf = '';
  iphoneWatcher.stdout.on('data', d => {
    buf += d;
    let i;
    while ((i = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
      if (!line.startsWith('IPHONES')) continue;
      const now = line.slice(7).trim().split(',').filter(Boolean);
      const fresh = now.some(s => !renew.plugged.includes(s));
      renew.plugged = now;
      if (fresh) lastRenewTry = 0; // plugged in again: try now, even if the last try failed
      maybeRenew();
    }
  });
  iphoneWatcher.on('close', () => { iphoneWatcher = null; });
}

// ---- Claude Code: the phone's model as an MCP tool, or as the model Claude Code itself talks to
const mcpScript = join(root, 'phonegpud', 'mcp.js');
const claudeInfo = () => ({
  mcpCommand: `claude mcp add --scope user phone-ai -- node "${mcpScript}"`,
  baseUrl: `http://127.0.0.1:${daemon.localPort}`,
});
ipcMain.handle('claude-info', () => claudeInfo());
ipcMain.handle('claude-add-mcp', () => new Promise(resolve => {
  const p = spawn(claudeInfo().mcpCommand, { shell: true, windowsHide: true }); // the path has a space: one quoted command line
  let out = '';
  p.stdout.on('data', d => { out += d; }); p.stderr.on('data', d => { out += d; });
  p.on('error', e => resolve({ ok: false, error: e.message }));
  p.on('close', code => {
    if (code === 0 || /already exists/i.test(out)) resolve({ ok: true, already: /already exists/i.test(out) });
    else resolve({ ok: false, error: /not recognized|not found|ENOENT/i.test(out) ? 'Claude Code (the claude command) is not installed on this laptop.' : out.trim().slice(-400) || `exit ${code}` });
  });
}));
ipcMain.handle('claude-open', () => {
  const env = { ...process.env, ANTHROPIC_BASE_URL: claudeInfo().baseUrl, ANTHROPIC_AUTH_TOKEN: 'phonegpu', ANTHROPIC_API_KEY: '' ,
    CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC: '1' };
  spawn('cmd.exe', ['/c', 'start', 'Claude Code on the iPhone', 'cmd.exe', '/k', 'claude'],
    { cwd: app.getPath('home'), detached: true, stdio: 'ignore', windowsHide: false, env }).unref();
  return true;
});
ipcMain.handle('ai-unload', async () => { await daemon.aiUnload().catch(() => {}); return true; });
ipcMain.handle('chat', async (_e, { id, messages, model }) => {
  const handle = { onEvent: ev => win?.webContents.send('ai-progress', ev) };
  chats.set(id, handle);
  try {
    const r = await daemon.chat({ messages, model }, text => win?.webContents.send('chat-delta', { id, text }), handle);
    return { ok: true, text: r.text, usage: r.usage || null };
  } catch (e) {
    return { ok: false, error: e.message };
  } finally { chats.delete(id); }
});
ipcMain.handle('chat-stop', (_e, id) => { chats.get(id)?.stop?.(); return true; });

// ---- video: re-encode a file with the phone's hardware encoder
let videoAbort = null, lastVideoOut = null;
ipcMain.handle('pick-video', async () => {
  const r = await dialog.showOpenDialog(win, {
    title: 'Choose a video to convert on your iPhone', properties: ['openFile'],
    filters: [{ name: 'Videos', extensions: ['mp4', 'mov', 'm4v'] }],
  });
  if (r.canceled || !r.filePaths[0]) return null;
  try { return { ok: true, path: r.filePaths[0], ...(await probeVideo(r.filePaths[0])).summary }; }
  catch (e) { return { ok: false, path: r.filePaths[0], error: e.message }; }
});
ipcMain.handle('video-start', async (_e, opts) => {
  if (videoAbort) return { ok: false, error: 'A video is already converting.' };
  if (!opts?.input) return { ok: false, error: 'Choose a video first.' };
  const save = await dialog.showSaveDialog(win, {
    title: 'Save the converted video as',
    defaultPath: join(dirname(opts.input), basename(opts.input, extname(opts.input)) + '-iphone.mp4'),
    filters: [{ name: 'MP4 video', extensions: ['mp4'] }],
  });
  if (save.canceled || !save.filePath) return { ok: false, cancelled: true };
  const ac = new AbortController();
  videoAbort = ac;
  try {
    daemon.log(`converting ${basename(opts.input)} on the iPhone`);
    const r = await transcodeVideo(daemon, { input: opts.input, output: save.filePath, codec: opts.codec, size: Number(opts.size) || 0,
      quality: opts.quality }, p => win?.webContents.send('video-progress', p), ac.signal);
    lastVideoOut = r.output;
    daemon.log(`video saved: ${r.output} (${r.frames} frames in ${r.seconds.toFixed(1)} s)`);
    return { ok: true, ...r };
  } catch (e) {
    daemon.log(`video conversion stopped: ${e.message}`);
    return { ok: false, error: e.message };
  } finally { videoAbort = null; }
});
ipcMain.handle('video-cancel', () => { videoAbort?.abort(); return true; });
ipcMain.handle('show-video', () => { if (lastVideoOut) shell.showItemInFolder(lastVideoOut); return true; });

ipcMain.handle('toggle', async (_e, on) => {
  lastError = null;
  try {
    if (on) await daemon.start(); else await daemon.stop();
  } catch (e) {
    lastError = e.message;
    daemon.log(`could not turn on: ${e.message}`);
  }
  await push();
});

function createWindow() {
  win = new BrowserWindow({
    width: 520, height: 860, minWidth: 440, minHeight: 640,
    title: 'PhoneGPU', backgroundColor: '#0b0d10', autoHideMenuBar: true,
    webPreferences: { preload: join(here, 'preload.cjs'), contextIsolation: true, sandbox: true },
  });
  win.removeMenu();
  win.loadFile(join(here, 'ui', 'index.html'));
  win.on('closed', () => { overlay.close(); closeLaptopGpu(); win = null; });
  win.webContents.setWindowOpenHandler(({ url }) => { shell.openExternal(url); return { action: 'deny' }; });
}

daemon.on('change', push);
setInterval(push, 1000);

app.whenReady().then(async () => {
  createWindow();
  watchIphone();
  if (!globalShortcut.register(OVERLAY_HOTKEY, () => overlay.toggle())) {
    daemon.log('Ctrl+Shift+G is taken by another app; use the overlay button instead');
  }
  if (process.env.PHONEGPU_OVERLAY === '1') overlay.toggle(true);
  if (process.env.PHONEGPU_AUTOSTART === '1') {
    await daemon.start().catch(e => { lastError = e.message; });
    push();
  }
});
// Closing the main window quits everything, including the overlay.
app.on('will-quit', () => { globalShortcut.unregisterAll(); iphoneWatcher?.kill(); });
app.on('window-all-closed', async () => {
  overlay.close();
  closeLaptopGpu();
  await daemon.stop().catch(() => {});
  app.quit();
});
