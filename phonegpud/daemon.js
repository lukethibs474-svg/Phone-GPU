// The PhoneGPU daemon as a module that can be switched on and off (used by the desktop app
// and by server.js on the command line).
//
//   https://<laptop-ip>:8443/   phone worker page (Safari, WebGPU), WebSocket at /ws
//   http://<laptop-ip>:8080/    QR landing page: checks certificate trust, then sends the phone on
//   http://127.0.0.1:8765/      job API for local programs (/api/job, /api/status)

import { createServer as createHttp } from 'node:http';
import { createServer as createHttps } from 'node:https';
import { readFile } from 'node:fs/promises';
import { createReadStream, existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { createHash, randomBytes } from 'node:crypto';
import { deflateRaw, constants as zc } from 'node:zlib';
import { EventEmitter } from 'node:events';
import { dirname, extname, join, normalize, resolve as resolvePath, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { acceptUpgrade } from './ws.js';
import { ensureCerts, localIPv4s } from './certs.js';
import { encodeMessage, decodeMessage, chunkMessage, Reassembler, DEFLATE_MAGIC } from '../web/protocol.js';

const ROOT = dirname(dirname(fileURLToPath(import.meta.url)));
const WEB = join(ROOT, 'web');
const DEFAULT_CERT_DIR = join(ROOT, 'certs');

const JOB_TIMEOUT_MS = 120_000;
const PER_WORKER_INFLIGHT = 64; // the phone starts jobs in order anyway; a low cap only left it idle between jobs
const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.wgsl': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml', '.png': 'image/png',
};

/** Chat models offered in the app (WebLLM builds that fit in Safari's memory on an iPhone). */
export const AI_MODELS = [
  { id: 'Llama-3.2-1B-Instruct-q4f16_1-MLC', label: 'Llama 3.2 1B', note: 'fastest', gb: 0.9 },
  { id: 'Qwen2.5-1.5B-Instruct-q4f16_1-MLC', label: 'Qwen 2.5 1.5B', note: 'smarter', gb: 1.6 },
  { id: 'Llama-3.2-3B-Instruct-q4f16_1-MLC', label: 'Llama 3.2 3B', note: 'best answers, needs the most memory', gb: 2.3 },
];
/**
 * Models for the native iPhone app (llama.cpp, GGUF files). A native app may use much more memory
 * than a Safari page, so bigger models fit. Downloaded straight from Hugging Face by the phone.
 */
const HF = (repo, file) => `https://huggingface.co/${repo}/resolve/main/${file}`;
export const NATIVE_MODELS = [
  { id: 'llama-3.2-1b-q4', label: 'Llama 3.2 1B', note: 'fastest', gb: 0.8, url: HF('bartowski/Llama-3.2-1B-Instruct-GGUF', 'Llama-3.2-1B-Instruct-Q4_K_M.gguf'), bytes: 807694464 },
  { id: 'qwen-2.5-1.5b-q4', label: 'Qwen 2.5 1.5B', note: 'quick and capable', gb: 1.1, url: HF('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf'), bytes: 1117320736 },
  { id: 'gemma-2-2b-q4', label: 'Gemma 2 2B', note: 'good writing', gb: 1.7, url: HF('bartowski/gemma-2-2b-it-GGUF', 'gemma-2-2b-it-Q4_K_M.gguf'), bytes: 1708582752 },
  { id: 'llama-3.2-3b-q4', label: 'Llama 3.2 3B', note: 'better answers', gb: 2.0, url: HF('bartowski/Llama-3.2-3B-Instruct-GGUF', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf'), bytes: 2019377696 },
  { id: 'qwen-2.5-3b-q4', label: 'Qwen 2.5 3B', note: 'better answers', gb: 2.1, url: HF('Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q4_k_m.gguf'), bytes: 2104932768 },
  { id: 'phi-3.5-mini-q4', label: 'Phi 3.5 mini (3.8B)', note: 'strong reasoning', gb: 2.4, url: HF('bartowski/Phi-3.5-mini-instruct-GGUF', 'Phi-3.5-mini-instruct-Q4_K_M.gguf'), bytes: 2393232672 },
  { id: 'qwen-2.5-7b-q4', label: 'Qwen 2.5 7B', note: 'best answers, needs a lot of memory', gb: 4.7, url: HF('bartowski/Qwen2.5-7B-Instruct-GGUF', 'Qwen2.5-7B-Instruct-Q4_K_M.gguf'), bytes: 4683074240 },
  { id: 'llama-3.1-8b-q4', label: 'Llama 3.1 8B', note: 'best answers, needs a lot of memory', gb: 4.9, url: HF('bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 'Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf'), bytes: 4920739232 },
];
export const DEFAULT_NATIVE_MODEL = NATIVE_MODELS[0].id;
/** How long an AI request waits for the phone to come back after it drops (Safari reloads the page). */
const AI_RECONNECT_MS = 90_000;
export const DEFAULT_AI_MODEL = AI_MODELS[0].id;

/** Arithmetic benchmark: 4 independent FMA chains per thread, shared with the laptop-side test. */
export const GPU_BENCH = {
  wgsl: `@group(0) @binding(0) var<storage, read_write> out: array<vec4f>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  var a = vec4f(f32(id.x) * 1e-7, 0.5, 0.25, 0.125);
  var b = a + 0.1; var c = a + 0.2; var d = a + 0.3;
  let m = vec4f(0.99991); let k = vec4f(0.00007);
  for (var i = 0u; i < 512u; i++) {
    a = fma(a, m, k); b = fma(b, m, k); c = fma(c, m, k); d = fma(d, m, k);
    a = fma(a, m, k); b = fma(b, m, k); c = fma(c, m, k); d = fma(d, m, k);
  }
  out[id.x] = a + b + c + d;
}`,
  groups: 4096,               // x 256 threads
  repeat: 8,
  get flops() { return this.groups * 256 * 512 * 8 * 4 * 2; },
  job(repeat) {
    return { type: 'compute', wgsl: this.wgsl, entry: 'main', workgroups: [this.groups, 1, 1], repeat,
      bindings: [{ name: 'out', binding: 0, kind: 'scratch', size: this.groups * 256 * 16 }] };
  },
};

/** True for the address Windows gets when an iPhone shares its connection over USB. */
export const isUsbHotspot = ip => ip.startsWith('172.20.10.');

export class PhoneGpuDaemon extends EventEmitter {
  constructor({ localPort = 8765, httpsPort = 8443, setupPort = 8080, certDir = DEFAULT_CERT_DIR } = {}) {
    super();
    Object.assign(this, { localPort, httpsPort, setupPort, certDir });
    this.running = false;
    this.workers = new Map();
    this.queue = [];
    this.inflight = new Map();
    this.nextWorkerId = 1;
    this.nextJobId = 1;
    this.frameTimes = []; // when each game frame came back from the phone (last few seconds)
    this.frameSize = null;
    this.gameStats = null; // live numbers for the game: see statsTick()
    this.statsPrev = new Map(); // worker id -> { t, gpuMs, bytesFromPhone }
    this.aiReqs = new Map(); // AI request id -> { worker, onEvent, resolve, reject }
    this.nextAiId = 1;
    this.customModels = []; // imported models: { id, label, gb, record, folder? } (the app keeps the list)
    this.servers = [];
    this.timers = [];
  }

  /** Hash of the phone page's code, re-read when the files change (so edits reach the phone). */
  get buildId() {
    const stamp = ['worker.js', 'protocol.js'].map(f => { try { return statSync(join(WEB, f)).mtimeMs; } catch { return 0; } }).join('/');
    if (stamp !== this.buildStamp) {
      this.buildStamp = stamp;
      this.buildHash = createHash('sha1')
        .update(readFileSync(join(WEB, 'worker.js'))).update(readFileSync(join(WEB, 'protocol.js')))
        .digest('hex').slice(0, 12);
    }
    return this.buildHash;
  }

  log(msg) {
    this.emit('log', `${new Date().toTimeString().slice(0, 8)} ${msg}`);
  }

  changed() { this.emit('change'); }

  // ---------------------------------------------------------------- start / stop

  async start() {
    if (this.running) return;
    this.certs = ensureCerts(this.certDir);

    const https = createHttps({ key: this.certs.key, cert: this.certs.cert }, (req, res) => this.onPhoneHttps(req, res));
    https.on('upgrade', (req, sock) => this.onUpgrade(req, sock));
    https.on('tlsClientError', (err, sock) => {
      const hint = /certificate|unknown ca|bad certificate/i.test(err.message)
        ? ' (the phone does not trust this laptop yet: scan the QR code again and follow the steps)' : '';
      this.log(`phone ${who(sock)} failed secure connection: ${err.code || err.message}${hint}`);
    });
    const setup = createHttp((req, res) => this.onSetupHttp(req, res));
    const local = createHttp((req, res) => this.onLocalHttp(req, res));
    local.on('upgrade', (req, sock) => this.onUpgrade(req, sock));

    // Track sockets so stop() can close keep-alive connections immediately.
    for (const s of [https, setup, local]) {
      s.sockets = new Set();
      s.on('connection', sock => { s.sockets.add(sock); sock.on('close', () => s.sockets.delete(sock)); });
    }

    try {
      await Promise.all([
        listen(local, this.localPort, '127.0.0.1', 'local API'),
        listen(https, this.httpsPort, '0.0.0.0', 'phone page'),
        listen(setup, this.setupPort, '0.0.0.0', 'QR landing page'),
      ]);
    } catch (e) {
      for (const s of [https, setup, local]) s.close();
      throw e;
    }
    this.servers = [https, setup, local];
    this.httpsServer = https;
    this.running = true;

    this.timers.push(setInterval(() => this.tick(), 2000));
    this.timers.push(setInterval(() => this.statsTick(), 1000));
    this.timers.push(setInterval(() => this.refreshCerts(), 5000));
    this.log('PhoneGPU is on');
    this.changed();
  }

  async stop() {
    if (!this.running) return;
    this.running = false;
    this.timers.forEach(clearInterval);
    this.timers = [];
    for (const w of [...this.workers.values()]) w.ws.close(1001, 'PhoneGPU turned off');
    for (const job of [...this.queue, ...this.inflight.values()]) job.reject(new Error('PhoneGPU was turned off'));
    this.queue = [];
    this.inflight.clear();
    await Promise.all(this.servers.map(s => new Promise(r => {
      s.close(() => r());
      for (const sock of s.sockets) sock.destroy();
    })));
    this.servers = [];
    this.log('PhoneGPU is off');
    this.changed();
  }

  refreshCerts() {
    try {
      const next = ensureCerts(this.certDir);
      if (next.ips.join() !== this.certs.ips.join()) {
        this.certs = next;
        this.httpsServer.setSecureContext({ key: next.key, cert: next.cert });
        const usb = next.ips.some(isUsbHotspot);
        this.log(usb ? 'iPhone cable connection detected' : 'network changed');
        this.changed();
      }
    } catch (e) { this.log('certificate refresh failed: ' + e.message); }
  }

  // ---------------------------------------------------------------- addresses

  /** Where a phone can reach this laptop, best first: USB cable, then Wi-Fi/Ethernet. */
  phoneUrls() {
    return localIPv4s()
      .filter(i => !i.address.startsWith('169.254.')) // self-assigned, unreachable
      .map(i => ({
        interface: i.name, address: i.address, usbHotspot: isUsbHotspot(i.address),
        worker: `https://${i.address}:${this.httpsPort}/`,
        qr: `http://${i.address}:${this.setupPort}/`,
      }))
      .sort((a, b) => b.usbHotspot - a.usbHotspot);
  }

  status() {
    return {
      running: this.running,
      queue: this.queue.length,
      urls: this.running ? this.phoneUrls() : [],
      workers: [...this.workers.values()].map(w => ({
        id: w.id, ready: w.ready, remote: w.remote, usbCable: isUsbHotspot(w.remote || ''),
        connectedSec: Math.round((Date.now() - w.connectedAt) / 1000),
        inflight: w.inflight, info: w.info, stats: w.stats, phoneStats: w.phoneStats || null,
        isIphone: isPhone(w), local: isLocal(w), ai: w.ai || null, native: !!w.native,
      })),
      aiEngine: this.aiEngine(),
      gameActive: Date.now() - (this.lastRenderAt || 0) < 4000,
      game: this.gameStats,
    };
  }

  /** Once a second: the game's frame rate (frames that actually came back from the phone and
   *  were shown), its resolution, and how busy the phone's GPU is. Shown in the overlay and sent
   *  to the iPhone app for its stats bar. */
  statsTick() {
    const now = Date.now();
    while (this.frameTimes.length && now - this.frameTimes[0] > 2000) this.frameTimes.shift();
    const active = now - (this.lastRenderAt || 0) < 4000;
    let gpuBusy = null, downMBps = 0, ping = null;
    for (const w of this.workers.values()) {
      if (!w.ready || w.native) continue;
      const prev = this.statsPrev.get(w.id);
      const cur = { t: now, gpuMs: w.stats.gpuMs, bytes: w.stats.bytesFromPhone + w.stats.bytesToPhone };
      this.statsPrev.set(w.id, cur);
      if (!prev) continue;
      const dt = cur.t - prev.t;
      const busy = Math.min(100, Math.max(0, (cur.gpuMs - prev.gpuMs) / dt * 100));
      gpuBusy = Math.max(gpuBusy ?? 0, busy);
      downMBps += (cur.bytes - prev.bytes) / dt / 1000;
      if (w.stats.rttMs != null) ping = ping == null ? w.stats.rttMs : Math.min(ping, w.stats.rttMs);
    }
    for (const id of this.statsPrev.keys()) if (!this.workers.has(id)) this.statsPrev.delete(id);
    // Frames per second over the last 2 seconds (or since the first frame, if sooner).
    const n = this.frameTimes.length;
    const span = n > 1 ? Math.max(now - this.frameTimes[0], 1000) : 2000;
    this.gameStats = {
      active,
      fps: active ? Math.round(n / (span / 1000) * 10) / 10 : 0,
      width: this.frameSize?.[0] ?? null, height: this.frameSize?.[1] ?? null,
      gpuBusy: gpuBusy == null ? null : Math.round(gpuBusy),
      linkMBps: Math.round(downMBps * 10) / 10,
      pingMs: ping,
    };
    const text = JSON.stringify({ type: 'gameStats', stats: this.gameStats });
    for (const w of this.workers.values()) if (w.ready && w.native) w.ws.sendText(text);
  }

  // ---------------------------------------------------------------- workers & jobs

  onUpgrade(req, socket) {
    if (new URL(req.url, 'http://x').pathname !== '/ws') { socket.end('HTTP/1.1 404 Not Found\r\n\r\n'); return; }
    acceptUpgrade(req, socket, (ws, r) => this.addWorker(ws, r));
  }

  addWorker(ws, req) {
    const w = {
      id: this.nextWorkerId++, ws, info: null, ready: false, remote: who(req.socket),
      connectedAt: Date.now(), inflight: 0, reasm: new Reassembler(),
      stats: { jobs: 0, errors: 0, bytesToPhone: 0, bytesFromPhone: 0, gpuMs: 0, lastGpuMs: null, rttMs: null },
    };
    this.workers.set(w.id, w);

    ws.on('text', txt => {
      let m; try { m = JSON.parse(txt); } catch { return; }
      if (m.type === 'hello') {
        w.info = m.info; w.ready = true;
        w.native = !!m.info?.native; // the PhoneGPU iPhone app: AI only, no rendering
        w.build = this.buildId;
        ws.sendText(JSON.stringify({ type: 'welcome', id: w.id, build: w.build }));
        const kind = w.native ? 'iPhone app' : isPhone(w) ? 'iPhone' : 'browser';
        this.log(`${kind} connected as GPU ${w.id} (${isUsbHotspot(w.remote) ? 'USB cable' : w.remote})`);
        this.changed();
        this.pump();
      } else if (m.type === 'pong') {
        w.stats.rttMs = Date.now() - m.t;
      } else if (m.type === 'stats') {
        w.phoneStats = m.stats;
      } else if (m.type === 'aiState') {
        w.ai = m.state;
        this.changed();
      } else if (m.type === 'ai') {
        const r = this.aiReqs.get(m.id);
        if (!r) return;
        if (m.kind === 'done') { this.aiReqs.delete(m.id); r.resolve(m); }
        else if (m.kind === 'error') { this.aiReqs.delete(m.id); r.reject(new Error(m.error || 'AI request failed')); }
        else r.onEvent?.(m);
      }
    });

    ws.on('error', err => this.log(`GPU ${w.id} connection error: ${err.code || err.message}`));

    ws.on('binary', piece => {
      w.stats.bytesFromPhone += piece.length;
      const buf = w.reasm.push(piece);
      if (!buf) return;
      let msg; try { msg = decodeMessage(buf); } catch (e) { this.log(`GPU ${w.id} sent a bad message: ${e.message}`); return; }
      const job = this.inflight.get(msg.header.id);
      if (!job) return;
      this.inflight.delete(job.id);
      clearTimeout(job.timer);
      w.inflight--;
      w.stats.jobs++;
      if (!msg.header.ok) w.stats.errors++;
      if (typeof msg.header.gpuMs === 'number') { w.stats.gpuMs += msg.header.gpuMs; w.stats.lastGpuMs = msg.header.gpuMs; }
      // A finished frame for the game's window: counted for the live frame rate.
      if (msg.header.presentWidth) {
        this.frameTimes.push(Date.now());
        this.frameSize = [msg.header.presentWidth, msg.header.presentHeight];
      }
      msg.header.timing = {
        queueMs: job.sentAt - job.createdAt, phoneRoundTripMs: Date.now() - job.sentAt,
        bytesToPhone: job.bytes, bytesFromPhone: buf.byteLength, worker: w.id,
      };
      job.resolve(msg);
      this.pump();
    });

    ws.on('close', () => {
      this.workers.delete(w.id);
      for (const [id, r] of this.aiReqs) {
        if (r.worker === w.id) { this.aiReqs.delete(id); r.reject(new Error('the phone disconnected')); }
      }
      if (w.ready) this.log(`GPU ${w.id} disconnected`);
      const gone = new Error(`phone (GPU ${w.id}) disconnected`);
      for (const job of [...this.inflight.values()]) {
        if (job.worker !== w.id) continue;
        this.inflight.delete(job.id); clearTimeout(job.timer);
        job.retries = (job.retries || 0) + 1;
        if (job.header.worker === w.id || job.retries > 1) job.reject(gone); else this.queue.unshift(job);
      }
      for (let i = this.queue.length - 1; i >= 0; i--) {
        if (this.queue[i].header.worker === w.id) this.queue.splice(i, 1)[0].reject(gone);
      }
      this.changed();
      this.pump();
    });
  }

  /** The phone to use for app features (speed test, video, AI): a real phone before a laptop tab. */
  bestWorker() {
    const ready = [...this.workers.values()].filter(w => w.ready && !w.native);
    return ready.find(w => isPhone(w)) || ready.find(w => !isLocal(w)) || ready[0] || null;
  }

  /** The phone for AI: the native iPhone app when it is open (more memory), else the Safari page. */
  aiWorker() {
    return [...this.workers.values()].find(w => w.ready && w.native) || this.bestWorker();
  }
  /** Which AI engine requests go to: 'native' (iPhone app, GGUF) or 'web' (Safari, WebLLM). */
  aiEngine() { return this.aiWorker()?.native ? 'native' : 'web'; }

  /** Run a job on one phone and fail on a phone-side error. */
  async jobOn(w, header, buffers = {}, waitMs = 15_000) {
    const r = await this.submit({ ...header, worker: w.id }, buffers, waitMs);
    if (!r.header.ok) throw new Error(r.header.error || `${header.type} failed on the phone`);
    return r;
  }

  /**
   * Speed test: ping, laptop -> phone and phone -> laptop throughput, and the phone GPU's
   * arithmetic speed. `onStep(text)` reports progress.
   */
  async speedTest(onStep = () => {}) {
    const w = this.bestWorker();
    if (!w) throw new Error('Connect your iPhone first.');
    const now = () => performance.now();
    onStep('Measuring ping…');
    const pings = [];
    for (let i = 0; i < 6; i++) { const t = now(); await this.jobOn(w, { type: 'ping' }); pings.push(now() - t); }
    pings.sort((a, b) => a - b);
    const ping = pings[Math.floor(pings.length / 2)];

    // Size each transfer to take about 1.5 s on this link (probe with 1 MB first).
    const timed = async (up, down) => {
      const t = now();
      await this.jobOn(w, { type: 'echo', returnBytes: down, noCompress: true }, up ? { data: randomBytes(up) } : {}, 60_000);
      return Math.max(1, now() - t - ping);
    };
    onStep('Measuring laptop → phone speed…');
    let rate = (1 << 20) / await timed(1 << 20, 0);            // bytes per ms
    const upBytes = Math.min(48 << 20, Math.max(1 << 20, Math.round(rate * 1500)));
    const upMBs = upBytes / 1e6 / (await timed(upBytes, 0) / 1000);
    onStep('Measuring phone → laptop speed…');
    rate = (1 << 20) / await timed(0, 1 << 20);
    const downBytes = Math.min(48 << 20, Math.max(1 << 20, Math.round(rate * 1500)));
    const downMBs = downBytes / 1e6 / (await timed(0, downBytes) / 1000);

    onStep('Measuring the iPhone GPU…');
    const gpu = await this.jobOn(w, GPU_BENCH.job(1), {}, 60_000); // compiles the shader
    let best = Infinity;
    for (let i = 0; i < 3; i++) {
      const r = await this.jobOn(w, GPU_BENCH.job(GPU_BENCH.repeat), {}, 60_000);
      best = Math.min(best, r.header.gpuMs);
    }
    void gpu;
    const gflops = GPU_BENCH.flops * GPU_BENCH.repeat / (best / 1000) / 1e9;
    return { worker: w.id, usbCable: isUsbHotspot(w.remote || ''), pingMs: ping, upMBs, downMBs, phoneGflops: gflops };
  }

  // ---------------------------------------------------------------- AI chat (runs in Safari on the phone)

  aiSend(w, msg, onEvent) {
    const id = this.nextAiId++;
    return new Promise((resolve, reject) => {
      this.aiReqs.set(id, { worker: w.id, onEvent, resolve, reject });
      w.ws.sendText(JSON.stringify({ ...msg, id }));
    });
  }

  /** Imported models (the app stores them and hands the list over at start and on every change). */
  setCustomModels(list) { this.customModels = Array.isArray(list) ? list : []; this.changed(); }
  allModels(engine = this.aiEngine()) {
    const gguf = engine === 'native';
    const own = this.customModels.filter(m => (m.engine === 'gguf') === gguf).map(m => ({ id: m.id, label: m.label || m.id, gb: m.gb || null,
      note: m.folder ? 'imported from this laptop' : 'imported', imported: true, folder: m.folder || null, url: m.record?.model || m.record?.url || null }));
    const base = gguf ? NATIVE_MODELS.map(({ id, label, note, gb }) => ({ id, label, note, gb })) : AI_MODELS;
    return [...base.filter(m => !own.some(o => o.id === m.id)), ...own];
  }
  /**
   * What the phone needs to fetch a model: for the Safari page, the WebLLM record of an imported
   * model (WebLLM knows its own); for the iPhone app, the GGUF file's link, name and size.
   */
  recordFor(model) {
    const m = this.customModels.find(x => x.id === model);
    if (m) return m.record;
    const n = NATIVE_MODELS.find(x => x.id === model);
    return n ? { url: n.url, file: n.url.split('/').pop(), bytes: n.bytes } : undefined;
  }
  aiRecords() { return this.customModels.filter(m => m.engine !== 'gguf').map(m => m.record).filter(Boolean); }

  /**
   * Send an AI request and ride out a dropped phone: Safari reloads the page when it runs low
   * on memory, and the phone comes back on its own. Downloads pick up where they stopped. If the
   * page died while putting this very model on the GPU, the model is too big for Safari.
   */
  async aiReliable(msg, onEvent, tries = 4) {
    for (let attempt = 1; ; attempt++) {
      const w = this.aiWorker() || (attempt > 1 ? await this.waitForPhone(AI_RECONNECT_MS) : null);
      if (!w) throw new Error(attempt > 1 ? 'the phone disconnected and did not come back' : 'Connect your iPhone first.');
      try {
        return await this.aiSend(w, { ...msg, record: this.recordFor(msg.model), records: this.aiRecords() }, onEvent);
      } catch (e) {
        if (!/phone disconnected/.test(e.message) || attempt >= tries) throw e;
        onEvent?.({ kind: 'progress', progress: 0, text: 'The phone dropped out; waiting for it to reconnect (finished parts are kept)…' });
        const back = await this.waitForPhone(AI_RECONNECT_MS);
        if (!back) throw new Error('the phone disconnected and did not come back');
        await new Promise(r => setTimeout(r, 1500)); // let it report its state
        if (msg.model && back.ai?.crashed === msg.model) {
          throw new Error(back.native ? `${msg.model} needed more memory than iOS gave the app (iOS closed it while loading). Pick a smaller model.`
            : `${msg.model} needs more memory than Safari gives a page on this phone (Safari closed the page while loading it). Pick a smaller model.`);
        }
      }
    }
  }
  waitForPhone(ms) {
    return new Promise(resolve => {
      const t0 = Date.now();
      const check = () => {
        const w = this.aiWorker();
        if (w || Date.now() - t0 > ms) { this.off('change', check); clearTimeout(timer); resolve(w || null); }
      };
      const timer = setTimeout(check, ms + 10);
      this.on('change', check);
      check();
    });
  }

  /** Download a model to the phone's storage (resumable) without loading it. */
  aiDownload(model, onEvent) { return this.aiReliable({ type: 'aiDownload', model }, onEvent, 8); }
  /** Download (if needed) and load a model on the phone. onEvent gets {kind:'progress', progress, text}. */
  aiLoad(model, onEvent) { return this.aiReliable({ type: 'aiLoad', model }, onEvent); }
  /** WebLLM's whole model list, and which of `check` are stored on the phone. */
  async aiCatalog(check = []) {
    const w = this.aiWorker();
    if (!w) throw new Error('Connect your iPhone first.');
    return this.aiSend(w, { type: 'aiCatalog', check, records: this.aiRecords() });
  }
  async aiDelete(model) {
    const w = this.aiWorker();
    if (!w) throw new Error('Connect your iPhone first.');
    return this.aiSend(w, { type: 'aiDelete', model, record: this.recordFor(model), records: this.aiRecords() });
  }
  aiStopDownload() {
    const w = this.aiWorker();
    if (w) w.ws.sendText(JSON.stringify({ type: 'aiStop', target: null }));
  }

  aiUnload() {
    const w = this.aiWorker();
    if (!w) return Promise.resolve();
    return this.aiSend(w, { type: 'aiUnload' });
  }

  /**
   * Chat with the model on the phone. onDelta(text) gets each new piece of the answer.
   * Returns { text, usage, model }. `handle.stop()` interrupts it.
   */
  chat({ messages, model, temperature, max_tokens, stop }, onDelta = () => {}, handle = {}) {
    const w = this.aiWorker();
    if (!w) return Promise.reject(new Error('Connect your iPhone first.'));
    const id = this.nextAiId;
    handle.stop = () => w.ws.sendText(JSON.stringify({ type: 'aiStop', target: id }));
    return this.aiSend(w, { type: 'chat', model, messages, temperature, max_tokens, stop, record: this.recordFor(model), records: this.aiRecords() },
      ev => { if (ev.kind === 'delta') onDelta(ev.text); else handle.onEvent?.(ev); });
  }

  /** The model requests should use: the one loaded on the phone, else the first offered. */
  currentModel(asked) {
    if (asked && this.allModels().some(m => m.id === asked)) return asked;
    return this.aiWorker()?.ai?.model || (this.aiEngine() === 'native' ? DEFAULT_NATIVE_MODEL : DEFAULT_AI_MODEL);
  }

  /**
   * Anthropic Messages API (POST /v1/messages), so Claude Code can talk to the phone's model:
   *   ANTHROPIC_BASE_URL=http://127.0.0.1:8765  ANTHROPIC_AUTH_TOKEN=phonegpu  claude
   * The phone's models are small (a few thousand tokens of context, no tool calling), so the
   * request is boiled down to text: the start of the system prompt and as much of the latest
   * conversation as fits. Tool calls are not made; the model answers in words.
   */
  async anthropicMessages(req, res) {
    const body = JSON.parse((await readBody(req, 32 << 20)).toString('utf8') || '{}');
    if (!Array.isArray(body.messages)) return json(res, 400, { type: 'error', error: { type: 'invalid_request_error', message: 'messages is required' } });
    const model = this.currentModel(null);
    const messages = fitForPhone(body.system, body.messages, body.tools);
    const inTokens = Math.ceil(messages.reduce((n, m) => n + m.content.length, 0) / 4);
    const maxTokens = Math.max(16, Math.min(body.max_tokens || 1024, 1024));
    const id = 'msg_phonegpu_' + Date.now().toString(36);
    const handle = {};
    res.on('close', () => { if (!res.writableEnded) handle.stop?.(); });
    const stop = Array.isArray(body.stop_sequences) && body.stop_sequences.length ? body.stop_sequences : undefined;
    const tools = Array.isArray(body.tools) && body.tools.length && body.tool_choice?.type !== 'none' ? body.tools : null;
    const reason = (f, calls) => calls ? 'tool_use' : f === 'length' ? 'max_tokens' : 'end_turn';
    const shown = body.model || model;
    // Errors that retrying won't fix are reported as such, so Claude Code shows them instead of
    // retrying for minutes.
    const failure = e => /disconnected|Connect your iPhone|busy|timed out/i.test(e.message)
      ? [529, 'overloaded_error'] : [400, 'invalid_request_error'];
    if (body.stream) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
      const ev = (type, data) => res.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...data })}\n\n`);
      ev('message_start', { message: { id, type: 'message', role: 'assistant', model: shown, content: [], stop_reason: null, stop_sequence: null,
        usage: { input_tokens: inTokens, output_tokens: 0 } } });
      ev('ping', {});
      let outTokens = 0, full = '', sent = 0, open = false, index = 0;
      const sendText = t => {
        if (!t) return;
        if (!open) { ev('content_block_start', { index, content_block: { type: 'text', text: '' } }); open = true; }
        ev('content_block_delta', { index, delta: { type: 'text_delta', text: t } });
      };
      // With tools, text is held back from where a tool call may be starting.
      const flush = () => {
        let upto = full.length;
        if (tools) {
          const tag = full.indexOf('<tool_call', sent);
          if (tag >= 0) upto = tag;
          else if (/^\s*[{`]/.test(full)) upto = sent; // may be a bare JSON call
          else upto = Math.max(sent, full.length - 10); // a tag may be half-written
        }
        if (upto > sent) { sendText(full.slice(sent, upto)); sent = upto; }
      };
      try {
        const out = await this.chat({ messages, model, max_tokens: maxTokens, temperature: body.temperature, stop },
          text => { outTokens++; full += text; flush(); }, handle);
        full = out.text ?? full;
        let calls = [];
        if (tools) {
          const parsed = parseToolCalls(full.slice(sent), tools);
          calls = parsed.calls;
          sendText(calls.length ? parsed.text : full.slice(sent));
        } else if (full.length > sent) sendText(full.slice(sent));
        if (!open && !calls.length) sendText(' ');
        if (open) { ev('content_block_stop', { index }); index++; }
        for (const c of calls) {
          ev('content_block_start', { index, content_block: { type: 'tool_use', id: c.id, name: c.name, input: {} } });
          ev('content_block_delta', { index, delta: { type: 'input_json_delta', partial_json: JSON.stringify(c.input) } });
          ev('content_block_stop', { index });
          index++;
        }
        ev('message_delta', { delta: { stop_reason: reason(out.finish, calls.length), stop_sequence: null },
          usage: { output_tokens: out.usage?.completion_tokens || outTokens } });
        ev('message_stop', {});
      } catch (e) {
        ev('error', { error: { type: failure(e)[1], message: `PhoneGPU: ${e.message}` } });
      }
      res.end();
      return;
    }
    try {
      const out = await this.chat({ messages, model, max_tokens: maxTokens, temperature: body.temperature, stop }, () => {}, handle);
      const { text, calls } = tools ? parseToolCalls(out.text || '', tools) : { text: out.text || '', calls: [] };
      const content = [...(text || !calls.length ? [{ type: 'text', text: text || '' }] : []), ...calls];
      json(res, 200, { id, type: 'message', role: 'assistant', model: shown, content,
        stop_reason: reason(out.finish, calls.length), stop_sequence: null,
        usage: { input_tokens: out.usage?.prompt_tokens || inTokens, output_tokens: out.usage?.completion_tokens || 0 } });
    } catch (e) {
      const [status, type] = failure(e);
      json(res, status, { type: 'error', error: { type, message: `PhoneGPU: ${e.message}` } });
    }
  }

  /** Files of a model imported from a folder on this laptop, for the phone to download. */
  serveModelFile(req, res, path) {
    const m = /^\/models\/([^/]+)\/(?:resolve\/main\/)?(.+)$/.exec(path);
    const entry = m && this.customModels.find(x => x.id === decodeURIComponent(m[1]) && x.folder);
    if (!entry) { res.writeHead(404).end(); return; }
    const root = resolvePath(entry.folder);
    const file = resolvePath(root, decodeURIComponent(m[2]));
    if (!file.startsWith(root + sep) || !existsSync(file) || !statSync(file).isFile()) { res.writeHead(404).end(); return; }
    const size = statSync(file).size;
    const type = file.endsWith('.json') ? 'application/json' : file.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream';
    const range = /^bytes=(\d*)-(\d*)$/.exec(req.headers.range || '');
    if (range) {
      const start = range[1] ? +range[1] : size - +range[2], end = range[1] && range[2] ? +range[2] : size - 1;
      res.writeHead(206, { 'Content-Type': type, 'Content-Range': `bytes ${start}-${end}/${size}`, 'Content-Length': end - start + 1, 'Accept-Ranges': 'bytes' });
      createReadStream(file, { start, end }).pipe(res);
      return;
    }
    res.writeHead(200, { 'Content-Type': type, 'Content-Length': size, 'Accept-Ranges': 'bytes', 'Cache-Control': 'no-store' });
    if (req.method === 'HEAD') { res.end(); return; }
    createReadStream(file).pipe(res);
  }

  /** OpenAI-compatible endpoint, so other programs on this laptop can use the phone's model. */
  async openAiChat(req, res) {
    const body = JSON.parse((await readBody(req, 8 << 20)).toString('utf8') || '{}');
    if (!Array.isArray(body.messages)) return json(res, 400, { error: { message: 'messages is required' } });
    const id = 'chatcmpl-' + Date.now().toString(36);
    const created = Math.floor(Date.now() / 1000);
    const model = this.currentModel(body.model);
    const handle = {};
    res.on('close', () => { if (!res.writableEnded) handle.stop?.(); }); // the caller went away
    if (body.stream) {
      res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Cache-Control': 'no-cache', Connection: 'keep-alive' });
      const send = o => res.write(`data: ${JSON.stringify(o)}\n\n`);
      try {
        const out = await this.chat({ ...body, model }, text => send({ id, object: 'chat.completion.chunk', created, model,
          choices: [{ index: 0, delta: { content: text }, finish_reason: null }] }), handle);
        send({ id, object: 'chat.completion.chunk', created, model, choices: [{ index: 0, delta: {}, finish_reason: out.finish || 'stop' }],
          usage: out.usage || undefined });
      } catch (e) {
        send({ error: { message: e.message } });
      }
      res.end('data: [DONE]\n\n');
      return;
    }
    try {
      const out = await this.chat({ ...body, model }, () => {}, handle);
      json(res, 200, { id, object: 'chat.completion', created, model,
        choices: [{ index: 0, message: { role: 'assistant', content: out.text }, finish_reason: out.finish || 'stop' }],
        usage: out.usage || undefined });
    } catch (e) {
      json(res, 503, { error: { message: e.message } });
    }
  }

  pickWorker(wanted) {
    let best = null;
    // The GPU this work was made for is gone (the phone's page restarted and came back as a new
    // GPU): send it to whichever phone is here now. Waiting for the old one would hang the game
    // forever; the driver notices the new GPU in the reply and sends everything again.
    if (wanted != null && (!this.workers.has(wanted) || this.workers.get(wanted).native)) wanted = null;
    // A browser on this laptop only stands in when no phone is connected: once a phone is here,
    // a leftover laptop tab must not take the game's work.
    const phoneHere = [...this.workers.values()].some(w => w.ready && !w.native && !isLocal(w));
    for (const w of this.workers.values()) {
      if (!w.ready || w.native || w.inflight >= PER_WORKER_INFLIGHT) continue;
      if (phoneHere && isLocal(w) && !wanted) continue;
      if (wanted && w.id !== wanted) continue;
      if (!best || w.inflight < best.inflight) best = w;
    }
    return best;
  }

  pump() {
    for (let i = 0; i < this.queue.length;) {
      const job = this.queue[i];
      if (!job.ready) break; // still compressing: later jobs must not overtake it
      const w = this.pickWorker(job.header.worker);
      if (!w) { i++; continue; }
      this.queue.splice(i, 1);
      job.worker = w.id;
      job.sentAt = Date.now();
      this.inflight.set(job.id, job);
      w.inflight++;
      const wire = job.zpayload && w.info?.inflate && !isLocal(w) ? job.zpayload : job.payload;
      job.bytes = wire.byteLength;
      w.stats.bytesToPhone += job.bytes;
      job.timer = setTimeout(() => {
        if (!this.inflight.has(job.id)) return;
        this.inflight.delete(job.id); w.inflight--;
        job.reject(new Error(`job timed out after ${JOB_TIMEOUT_MS / 1000}s on GPU ${w.id}`));
      }, JOB_TIMEOUT_MS);
      for (const part of chunkMessage(wire)) w.ws.sendBinary(part);
      job.payload = job.zpayload = null;
    }
  }

  /** Queue a job; resolves with the decoded result message. */
  submit(header, buffers, waitForWorkerMs = 30_000) {
    return new Promise((resolve, reject) => {
      if (!this.running) { reject(Object.assign(new Error('PhoneGPU is turned off'), { status: 503 })); return; }
      const id = this.nextJobId++;
      const payload = encodeMessage({ ...header, id }, buffers);
      if (header.type === 'render') this.lastRenderAt = Date.now();
      const job = { id, header, payload, bytes: payload.byteLength, createdAt: Date.now(), resolve, reject, ready: true };
      this.queue.push(job);
      // Over Wi-Fi the link, not the phone, is the bottleneck: big jobs travel compressed to
      // phones that can inflate them. Jobs keep their order (pump waits for this one).
      // (Over the USB cable too: it carries only ~20 MB/s, and game data packs 2-3x.)
      // (Jobs for a worker page on this laptop itself, as in dual-GPU mode, go uncompressed.)
      const target = header.worker != null ? this.workers.get(header.worker) : null;
      if (!header.noCompress && !(target && isLocal(target)) && payload.byteLength >= 16 * 1024
        && [...this.workers.values()].some(w => w.ready && w.info?.inflate && !isLocal(w))) {
        job.ready = false;
        deflateRaw(payload, { level: 1, strategy: zc.Z_DEFAULT_STRATEGY }, (err, z) => {
          if (!err && z.byteLength < payload.byteLength * 0.9) {
            const out = new Uint8Array(8 + z.byteLength);
            const dv = new DataView(out.buffer);
            dv.setUint32(0, DEFLATE_MAGIC, true);
            dv.setUint32(4, payload.byteLength, true);
            out.set(z, 8);
            job.zpayload = out;
          }
          job.ready = true;
          this.pump();
        });
      }
      this.pump();
      if (this.queue.includes(job)) {
        setTimeout(() => {
          const i = this.queue.indexOf(job);
          if (i >= 0 && ![...this.workers.values()].some(w => w.ready)) {
            this.queue.splice(i, 1);
            reject(Object.assign(new Error('no phone connected'), { status: 503 }));
          }
        }, waitForWorkerMs);
      }
    });
  }

  tick() {
    for (const w of this.workers.values()) w.ws.sendText(JSON.stringify({ type: 'ping', t: Date.now() }));
    // The phone page's code changed: tell connected pages (they reload themselves), but never in
    // the middle of a game.
    const build = this.buildId, idle = Date.now() - (this.lastRenderAt || 0) > 10000;
    for (const w of this.workers.values()) {
      // ... nor while the phone downloads or loads an AI model (a reload would cut it off).
      const aiBusy = w.ai?.loading || w.ai?.downloading || [...this.aiReqs.values()].some(r => r.worker === w.id);
      if (w.ready && w.build !== build && idle && !aiBusy) { w.build = build; w.ws.sendText(JSON.stringify({ type: 'welcome', id: w.id, build })); }
    }
    const now = Date.now();
    for (let i = this.queue.length - 1; i >= 0; i--) {
      if (now - this.queue[i].createdAt > JOB_TIMEOUT_MS) {
        this.queue.splice(i, 1)[0].reject(new Error('no phone was free to take this job in time'));
      }
    }
  }

  // ---------------------------------------------------------------- HTTP handlers

  onPhoneHttps(req, res) {
    const path = new URL(req.url, 'https://x').pathname;
    if (who(req.socket) !== '127.0.0.1' && path === '/') this.log(`phone ${who(req.socket)} opened the GPU page`);
    if (path === '/trust') {
      // Called from the QR landing page: if this request succeeds, the phone trusts our certificate.
      res.writeHead(200, { 'Access-Control-Allow-Origin': '*', 'Content-Type': 'application/json', 'Cache-Control': 'no-store' });
      res.end('{"trusted":true}');
      return;
    }
    if (path === '/' || path === '/index.html') return serveFile(res, 'index.html');
    if (path === '/ca.crt') return this.sendCa(res);
    if (path.startsWith('/models/')) return this.serveModelFile(req, res, path);
    return serveFile(res, path.slice(1));
  }

  onSetupHttp(req, res) {
    const path = new URL(req.url, 'http://x').pathname;
    if (path === '/') this.log(`phone ${who(req.socket)} scanned the QR code`);
    if (path === '/ca.crt') return this.sendCa(res);
    if (path === '/' || path === '/setup.html') return serveFile(res, 'setup.html');
    if (path === '/api/urls') return json(res, 200, { httpsPort: this.httpsPort });
    res.writeHead(404).end();
  }

  async onLocalHttp(req, res) {
    const url = new URL(req.url, 'http://x');
    try {
      if (req.method === 'GET' && url.pathname === '/') return serveFile(res, 'dashboard.html');
      if (req.method === 'GET' && url.pathname === '/worker') return serveFile(res, 'index.html');
      if (req.method === 'GET' && url.pathname === '/api/status') return json(res, 200, this.status());
      if (req.method === 'POST' && url.pathname === '/v1/chat/completions') return await this.openAiChat(req, res);
      if (req.method === 'POST' && url.pathname === '/v1/messages') return await this.anthropicMessages(req, res);
      if (req.method === 'POST' && url.pathname === '/v1/messages/count_tokens') {
        const body = JSON.parse((await readBody(req, 32 << 20)).toString('utf8') || '{}');
        const chars = JSON.stringify(body.system || '').length + JSON.stringify(body.messages || []).length + JSON.stringify(body.tools || []).length;
        return json(res, 200, { input_tokens: Math.ceil(chars / 4) });
      }
      if (req.method === 'GET' && url.pathname === '/v1/models') {
        return json(res, 200, { object: 'list', data: this.allModels().map(m => ({ id: m.id, object: 'model', owned_by: 'phonegpu', display_name: m.label, type: 'model' })) });
      }
      if (url.pathname.startsWith('/models/')) return this.serveModelFile(req, res, url.pathname);
      if (req.method === 'POST' && url.pathname === '/api/job') {
        const tReq = Date.now();
        const body = await readBody(req);
        const { header, buffers } = decodeMessage(body);
        const wait = Number(url.searchParams.get('wait') ?? 30) * 1000;
        // The driver may send several jobs at once; they must reach the phone in the order it
        // numbered them (seq), however their uploads happen to finish.
        const turn = header.stream != null ? this.waitTurn(String(header.stream), header.seq) : null;
        let promise;
        try {
          if (turn) await turn.ready;
          promise = this.submit(header, buffers, wait);
        } finally { if (turn) turn.done(); }
        const result = await promise;
        if (result.header.timing) result.header.timing.daemonMs = Date.now() - tReq;
        const out = encodeMessage(result.header, result.buffers);
        res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': out.byteLength });
        res.end(Buffer.from(out.buffer, out.byteOffset, out.byteLength));
        return;
      }
      if (req.method === 'GET') return serveFile(res, url.pathname.slice(1));
      res.writeHead(404).end();
    } catch (e) {
      json(res, e.status || 500, { error: e.message });
    }
  }

  /** Ordering gate for jobs numbered by one driver process: resolves when all lower numbers have been queued. */
  waitTurn(stream, seq) {
    this.turns ??= new Map();
    let st = this.turns.get(stream);
    if (!st) { st = { next: seq, waiting: new Map() }; this.turns.set(stream, st); }
    const advance = () => {
      let w;
      while ((w = st.waiting.get(st.next))) { st.waiting.delete(st.next); w(); }
    };
    let ready;
    if (seq === st.next) ready = Promise.resolve();
    else if (seq < st.next) ready = Promise.resolve();
    else {
      ready = new Promise(resolve => {
        st.waiting.set(seq, resolve);
        // a missing predecessor (its upload failed) must not stall everything after it
        setTimeout(() => { if (st.waiting.get(seq) === resolve) { st.waiting.delete(seq); st.next = seq; resolve(); } }, 5000).unref?.();
      });
    }
    return {
      ready,
      done: () => { if (seq >= st.next) st.next = seq + 1; advance(); },
    };
  }

  sendCa(res) {
    res.writeHead(200, {
      'Content-Type': 'application/x-x509-ca-cert',
      'Content-Disposition': 'attachment; filename="PhoneGPU-CA.crt"',
    });
    res.end(readFileSync(this.certs.caPath));
  }
}

// ---------------------------------------------------------------- helpers

function who(sock) { return (sock?.remoteAddress || '?').replace(/^::ffff:/, ''); }

function listen(server, port, host, name) {
  return new Promise((resolve, reject) => {
    const onErr = e => reject(new Error(e.code === 'EADDRINUSE'
      ? `port ${port} (${name}) is already in use; is PhoneGPU already running?` : `${name}: ${e.message}`));
    server.once('error', onErr);
    server.listen(port, host, () => { server.off('error', onErr); resolve(); });
  });
}

async function serveFile(res, rel) {
  const path = normalize(join(WEB, rel));
  if (!path.startsWith(WEB)) { res.writeHead(403).end(); return; }
  try {
    const body = await readFile(path);
    res.writeHead(200, { 'Content-Type': TYPES[extname(path)] || 'application/octet-stream', 'Cache-Control': 'no-store' });
    res.end(body);
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found');
  }
}

function readBody(req, limit = 1024 * 1024 * 1024) {
  return new Promise((resolve, reject) => {
    const parts = []; let size = 0;
    req.on('data', d => {
      size += d.length;
      if (size > limit) { reject(new Error('body too large')); req.destroy(); return; }
      parts.push(d);
    });
    req.on('end', () => resolve(Buffer.concat(parts)));
    req.on('error', reject);
  });
}

function json(res, status, obj) {
  res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(obj, null, 2));
}

// Safari on iPhone in "desktop website" mode says Macintosh; a touch screen gives it away.
function isPhone(w) {
  const ua = w.info?.ua || '';
  return /iPhone|iPad/.test(ua) || (/Macintosh/.test(ua) && (w.info?.touch || 0) > 1);
}
// A worker page opened on this laptop itself (stand-in), not the phone.
function isLocal(w) {
  return /^(127\.|::1$|localhost)/.test(w.remote || '');
}

/** Text of an Anthropic content value (string or blocks), with tool traffic as short notes. */
function blockText(content, room = 4000) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content.map(b => {
    if (b.type === 'text') return b.text;
    if (b.type === 'tool_use') return `<tool_call>${JSON.stringify({ name: b.name, input: b.input }).slice(0, 600)}</tool_call>`;
    if (b.type === 'tool_result') {
      const t = blockText(b.content, room);
      return `<tool_result${b.is_error ? ' error' : ''}>${t.length > 1500 ? t.slice(0, 1500) + ' …' : t}</tool_result>`;
    }
    if (b.type === 'image') return '[an image]';
    return '';
  }).filter(Boolean).join('\n');
}

/**
 * An Anthropic request boiled down to chat messages a small phone model can take: about 10,000
 * characters (≈2,500 tokens, inside a 4k context with room for the answer): the start of the
 * system prompt, then the newest turns that fit. Roles alternate as the chat templates expect.
 */
// ---- Tools for small models: Claude Code works by calling tools (read a file, run a command).
// The phone's model gets a short list of them and writes calls as
// <tool_call>{"name": "...", "input": {...}}</tool_call>, which become tool_use blocks.
const TOOL_ORDER = ['Bash', 'Read', 'Edit', 'Write', 'Glob', 'Grep', 'LS', 'TodoWrite', 'WebFetch'];
export function toolPrompt(tools, budget = 1600) {
  const sorted = [...tools].sort((a, b) => {
    const ia = TOOL_ORDER.indexOf(a.name), ib = TOOL_ORDER.indexOf(b.name);
    return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib);
  });
  const lines = [];
  let used = 0;
  for (const t of sorted) {
    const props = t.input_schema?.properties || {};
    const req = new Set(t.input_schema?.required || []);
    const args = Object.keys(props).filter(k => req.has(k)).map(k => `${k}: ${props[k].type || 'any'}`);
    const opt = Object.keys(props).filter(k => !req.has(k)).slice(0, 3).map(k => `${k}?`);
    const desc = (t.description || '').split(/(?<=\.)\s/)[0].slice(0, 90);
    const line = `- ${t.name}(${[...args, ...opt].join(', ')}): ${desc}`;
    if (used + line.length > budget) break;
    lines.push(line); used += line.length;
  }
  return '\nYou can use these tools. To use one, answer with exactly one line\n' +
    '<tool_call>{"name": "TOOL", "input": {...}}</tool_call>\nand nothing after it; the result comes back ' +
    'as <tool_result>. Use a tool when the task needs files or commands; otherwise answer in plain text.\n' + lines.join('\n');
}

/** Splits a model's answer into text and tool calls (tolerant of how small models write them). */
export function parseToolCalls(text, tools) {
  const names = new Set((tools || []).map(t => t.name));
  const calls = [];
  let rest = text.replace(/<tool_call>\s*([\s\S]*?)\s*(?:<\/tool_call>|$)/g, (all, body) => {
    const call = readCall(body, names);
    if (!call) return all;
    calls.push(call);
    return '';
  });
  // No tags, but the whole answer is one JSON call (some models drop the tags).
  if (!calls.length) {
    const call = readCall(text.trim().replace(/^```(?:json)?\s*|\s*```$/g, ''), names);
    if (call) { calls.push(call); rest = ''; }
  }
  return { text: rest.trim(), calls };
}
function readCall(body, names) {
  const start = body.indexOf('{'), end = body.lastIndexOf('}');
  if (start < 0 || end <= start) return null;
  let o; try { o = JSON.parse(body.slice(start, end + 1)); } catch { return null; }
  const name = o.name || o.tool || o.function?.name;
  let input = o.input ?? o.arguments ?? o.parameters ?? o.function?.arguments ?? {};
  if (typeof input === 'string') { try { input = JSON.parse(input); } catch { input = {}; } }
  if (!name || !names.has(name) || typeof input !== 'object') return null;
  return { type: 'tool_use', id: 'toolu_' + Math.random().toString(36).slice(2, 14) + Date.now().toString(36), name, input };
}

export function fitForPhone(system, messages, tools, budget = 10_000) {
  let sys = blockText(system);
  const toolNote = Array.isArray(tools) && tools.length ? toolPrompt(tools) : '';
  if (sys.length > 1800) sys = sys.slice(0, 1800) + ' …';
  sys = (sys ? sys + '\n' : '') + 'You are a small model running on an iPhone through PhoneGPU. Keep answers short.' + toolNote;
  let room = budget - sys.length;
  const out = [];
  for (let i = messages.length - 1; i >= 0 && room > 200; i--) {
    const m = messages[i];
    let text = blockText(m.content).trim();
    if (!text) continue;
    if (text.length > room) text = '… ' + text.slice(text.length - room + 2);
    room -= text.length;
    const role = m.role === 'assistant' ? 'assistant' : 'user';
    if (out.length && out[0].role === role) out[0].content = text + '\n\n' + out[0].content;
    else out.unshift({ role, content: text });
  }
  while (out.length && out[0].role !== 'user') out.shift();
  if (!out.length) out.push({ role: 'user', content: 'Hello' });
  return [{ role: 'system', content: sys }, ...out];
}
