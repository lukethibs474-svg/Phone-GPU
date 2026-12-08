// PhoneGPU worker: runs in Safari on the iPhone.
// Receives jobs from the laptop over a WebSocket and runs them with WebGPU / WebCodecs.

import { encodeMessage, decodeMessage, chunkMessage, Reassembler, isDeflated, unpackBuffers } from './protocol.js';

const $ = id => document.getElementById(id);
const ui = {
  dot: $('dot'), state: $('state'), start: $('start'), jobs: $('jobs'), gpu: $('gpu'),
  rx: $('rx'), tx: $('tx'), adapter: $('adapter'), note: $('note'), log: $('log'),
};

const stats = { jobs: 0, errors: 0, rx: 0, tx: 0, lastGpuMs: null, startedAt: Date.now() };
let device = null, adapter = null, adapterInfo = null;
let ws = null, wakeLock = null, running = false, backoff = 500;
let chain = Promise.resolve();

function setState(text, kind) {
  ui.state.textContent = text;
  ui.dot.className = 'dot ' + (kind || '');
}
function log(msg) {
  const line = `${new Date().toLocaleTimeString()}  ${msg}\n`;
  ui.log.textContent = (line + ui.log.textContent).slice(0, 6000);
  if (pendingLog.length < 50) pendingLog.push(msg); // goes to the laptop with the next render reply
}
const pendingLog = [];
function note(msg) { ui.note.hidden = !msg; ui.note.textContent = msg || ''; }
const mb = n => (n / 1048576).toFixed(n > 1048576 * 100 ? 0 : 1) + ' MB';
function renderStats() {
  ui.jobs.textContent = stats.jobs;
  ui.gpu.textContent = stats.lastGpuMs == null ? '–' : stats.lastGpuMs.toFixed(1) + ' ms';
  ui.rx.textContent = mb(stats.rx);
  ui.tx.textContent = mb(stats.tx);
}

// ------------------------------------------------------------------ WebGPU setup

async function initGPU() {
  if (!('gpu' in navigator)) {
    throw new Error(window.isSecureContext
      ? 'WebGPU is not available in this browser. On iPhone it needs iOS 26 or newer.'
      : 'This page is not secure (HTTPS), so WebGPU is blocked. Finish the certificate setup step first.');
  }
  adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Error('No WebGPU adapter was returned.');

  // Ask for everything the adapter offers: Vulkan apps expect the hardware's real limits, and
  // WebGPU's defaults are far smaller.
  const requiredLimits = {};
  for (const k in adapter.limits) if (typeof adapter.limits[k] === 'number') requiredLimits[k] = adapter.limits[k];
  const wantFeatures = ['shader-f16', 'timestamp-query', 'depth32float-stencil8', 'float32-filterable', 'float32-blendable',
    'texture-compression-bc', 'texture-compression-etc2', 'texture-compression-astc', 'indirect-first-instance',
    'dual-source-blending', 'clip-distances', 'depth-clip-control', 'rg11b10ufloat-renderable', 'bgra8unorm-storage',
    'texture-formats-tier1', 'texture-formats-tier2'];
  const requiredFeatures = wantFeatures.filter(f => adapter.features.has(f));

  device = await adapter.requestDevice({ requiredLimits, requiredFeatures });
  device.lost.then(info => {
    log(`GPU device lost: ${info.message}`);
    device = null;
    if (!running || info.reason === 'destroyed') return;
    // Everything the game had on the GPU went with it (textures, buffers, pipelines), so a new
    // device here would only answer "GPU not ready" or draw nothing. Start the page afresh: it
    // frees the memory (usually why iOS took the GPU away) and joins the laptop as a new GPU,
    // and the laptop's driver then sends the game's data to it again.
    setState('GPU was reset by iOS, restarting…', 'warn');
    try { ws?.close(); } catch {}
    const u = new URL(location.href); u.searchParams.set('autostart', '1');
    setTimeout(() => location.replace(u), 300);
  });
  device.addEventListener?.('uncapturederror', e => log(`GPU error: ${e.error.message}`));
  pipelines.clear();

  const info = adapter.info || {};
  adapterInfo = {
    vendor: info.vendor || '', architecture: info.architecture || '',
    device: info.device || '', description: info.description || '',
    features: [...adapter.features], limits: requiredLimits,
    deviceFeatures: requiredFeatures,
  };
  ui.adapter.innerHTML = `GPU: <b>${[info.vendor, info.architecture, info.description].filter(Boolean).join(' · ') || 'WebGPU adapter'}</b><br>` +
    `Max buffer: ${mb(requiredLimits.maxBufferSize || 0)} · f16: ${adapter.features.has('shader-f16') ? 'yes' : 'no'}`;
}

function codecSupport() {
  return { videoEncoder: 'VideoEncoder' in window, videoDecoder: 'VideoDecoder' in window };
}

// ------------------------------------------------------------------ job handlers

const pipelines = new Map(); // key -> {pipeline}

async function getPipeline(wgsl, entry) {
  const key = entry + '\u0000' + wgsl;
  const hit = pipelines.get(key);
  if (hit) { pipelines.delete(key); pipelines.set(key, hit); return hit; }

  device.pushErrorScope('validation');
  const module = device.createShaderModule({ code: wgsl });
  const info = await module.getCompilationInfo?.();
  const errs = (info?.messages || []).filter(m => m.type === 'error');
  if (errs.length) {
    await device.popErrorScope();
    throw new Error('Shader compile failed:\n' + errs.map(m => `  line ${m.lineNum}:${m.linePos} ${m.message}`).join('\n'));
  }
  const pipeline = await device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: entry } });
  const err = await device.popErrorScope();
  if (err) throw new Error('Pipeline creation failed: ' + err.message);

  pipelines.set(key, pipeline);
  if (pipelines.size > 64) pipelines.delete(pipelines.keys().next().value);
  return pipeline;
}

const align = (n, a) => Math.ceil(n / a) * a;

async function runCompute(h, bufs) {
  if (!device) throw new Error('GPU not ready');
  const t0 = performance.now();
  const pipeline = await getPipeline(h.wgsl, h.entry || 'main');
  const maxBinding = device.limits.maxStorageBufferBindingSize;

  const plan = h.bindings.map(b => {
    const data = bufs[b.name];
    const uniform = b.kind === 'uniform';
    const rawSize = data ? data.byteLength : b.size;
    if (rawSize == null) throw new Error(`binding ${b.name} has no data and no size`);
    const size = align(Math.max(rawSize, 4), uniform ? 16 : 4);
    if (!uniform && size > maxBinding) {
      throw new Error(`buffer ${b.name} is ${mb(size)}, over this GPU's ${mb(maxBinding)} binding limit; split the job`);
    }
    return { b, data, uniform, rawSize, size };
  });

  device.pushErrorScope('validation');
  device.pushErrorScope('out-of-memory');
  const created = [];
  const entries = [];
  const readbacks = [];
  for (const { b, data, uniform, rawSize, size } of plan) {
    const usage = (uniform ? GPUBufferUsage.UNIFORM : GPUBufferUsage.STORAGE) | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    const gb = device.createBuffer({ size, usage });
    created.push(gb);
    if (data) {
      if (data.byteLength % 4 === 0) device.queue.writeBuffer(gb, 0, data.buffer, data.byteOffset, data.byteLength);
      else { const pad = new Uint8Array(align(data.byteLength, 4)); pad.set(data); device.queue.writeBuffer(gb, 0, pad); }
    }
    entries.push({ binding: b.binding, resource: { buffer: gb } });
    if (b.kind === 'write' || b.kind === 'readwrite') readbacks.push({ name: b.name, gb, size: rawSize });
  }

  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
  const enc = device.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  const [x, y = 1, z = 1] = h.workgroups;
  const repeat = Math.max(1, h.repeat | 0);
  for (let i = 0; i < repeat; i++) pass.dispatchWorkgroups(x, y, z);
  pass.end();

  const staging = readbacks.map(r => {
    const s = device.createBuffer({ size: align(Math.max(r.size, 4), 4), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    enc.copyBufferToBuffer(r.gb, 0, s, 0, s.size);
    created.push(s);
    return s;
  });

  const tSubmit = performance.now();
  device.queue.submit([enc.finish()]);
  const oom = await device.popErrorScope();
  const verr = await device.popErrorScope();
  if (oom || verr) { created.forEach(b => b.destroy()); throw new Error((oom || verr).message); }
  await device.queue.onSubmittedWorkDone();
  const gpuMs = performance.now() - tSubmit;

  const out = {};
  await Promise.all(staging.map(s => s.mapAsync(GPUMapMode.READ)));
  readbacks.forEach((r, i) => { out[r.name] = new Uint8Array(staging[i].getMappedRange(0, staging[i].size).slice(0, r.size)); });
  staging.forEach(s => s.unmap());
  created.forEach(b => b.destroy());

  return { header: { gpuMs, phoneMs: performance.now() - t0 }, buffers: out };
}

const CODECS = {
  avc: ['avc1.640033', 'avc1.4D0033', 'avc1.640028', 'avc1.42E01F'],
  hevc: ['hvc1.1.6.L153.B0', 'hvc1.1.6.L123.B0', 'hev1.1.6.L123.B0'],
};

async function pickEncoderConfig(h) {
  if (!('VideoEncoder' in window)) throw new Error('WebCodecs VideoEncoder is not available in this browser');
  const kind = h.codec === 'hevc' ? 'hevc' : 'avc';
  for (const codec of CODECS[kind]) {
    const config = {
      codec, width: h.width, height: h.height,
      bitrate: h.bitrate || Math.round(h.width * h.height * (h.fps || 30) * 0.1),
      framerate: h.fps || 30,
      hardwareAcceleration: 'prefer-hardware',
      latencyMode: h.realtime ? 'realtime' : 'quality',
      ...(kind === 'avc' ? { avc: { format: 'annexb' } } : { hevc: { format: 'annexb' } }),
    };
    const s = await VideoEncoder.isConfigSupported(config).catch(() => null);
    if (s?.supported) return s.config;
  }
  throw new Error(`no supported ${kind.toUpperCase()} encoder configuration for ${h.width}x${h.height}`);
}

async function makeFrame(rgba, w, h, timestamp, format = 'RGBA') {
  if (format !== 'RGBA') return new VideoFrame(rgba, { format, codedWidth: w, codedHeight: h, timestamp });
  try {
    return new VideoFrame(rgba, { format: 'RGBA', codedWidth: w, codedHeight: h, timestamp });
  } catch {
    // Fallback for browsers that refuse raw RGBA buffers.
    const bmp = await createImageBitmap(new ImageData(new Uint8ClampedArray(rgba.buffer, rgba.byteOffset, rgba.byteLength), w, h));
    const f = new VideoFrame(bmp, { timestamp });
    bmp.close();
    return f;
  }
}

async function runEncode(h, bufs) {
  const t0 = performance.now();
  const config = await pickEncoderConfig(h);
  const format = h.format === 'I420' ? 'I420' : 'RGBA';
  const frameBytes = format === 'I420' ? h.width * h.height * 3 / 2 : h.width * h.height * 4;
  const startFrame = h.startFrame | 0;
  const frames = bufs.frames;
  const count = Math.floor(frames.byteLength / frameBytes);
  if (!count) throw new Error('no frames received');

  const chunks = [];
  let error = null;
  const encoder = new VideoEncoder({
    output: chunk => { const d = new Uint8Array(chunk.byteLength); chunk.copyTo(d); chunks.push({ d, key: chunk.type === 'key', ts: chunk.timestamp }); },
    error: e => { error = e; },
  });
  encoder.configure(config);
  const usPerFrame = 1e6 / (h.fps || 30);
  const keyEvery = h.keyframeInterval || (h.fps || 30) * 2;
  for (let i = 0; i < count; i++) {
    const n = startFrame + i;
    const f = await makeFrame(frames.subarray(i * frameBytes, (i + 1) * frameBytes), h.width, h.height, Math.round(n * usPerFrame), format);
    // Each job starts with a keyframe so batches can be concatenated into one stream.
    encoder.encode(f, { keyFrame: i === 0 || n % keyEvery === 0 });
    f.close();
    while (encoder.encodeQueueSize > 8) await new Promise(r => setTimeout(r, 1));
    if (error) break;
  }
  await encoder.flush().catch(e => { error ??= e; });
  encoder.close();
  if (error) throw new Error('encoder failed: ' + (error.message || error));

  const total = chunks.reduce((n, c) => n + c.d.byteLength, 0);
  const stream = new Uint8Array(total);
  let off = 0;
  for (const c of chunks) { stream.set(c.d, off); off += c.d.byteLength; }
  const ms = performance.now() - t0;
  return {
    header: { gpuMs: ms, phoneMs: ms, codec: config.codec, frames: count, fpsEncoded: count / (ms / 1000),
      chunks: chunks.map(c => ({ size: c.d.byteLength, key: c.key, ts: c.ts })) },
    buffers: { stream },
  };
}

// Render job: the laptop's Vulkan driver sends a frame's worth of work, already translated
// to WebGPU terms (WGSL shaders, pipeline descriptions, an op list). We run it on this GPU
// and send back the pixels any copy-to-buffer ops asked for.
// Images live across jobs (a game uploads a texture once, then samples it for thousands of frames).
const persistentImages = new Map();
// Definitions the laptop sends once and then only refers to by id (shaders, pipelines, layouts).
const defShaders = new Map(), defPipes = new Map(), defCPipes = new Map(), defLayouts = new Map();
const imageTextures = { get: id => persistentImages.get(id)?.texture, has: id => persistentImages.has(id), set() {} };
const persistBufs = new Map(); // buffers that stay on the phone between jobs: id -> {buf, size}   // id -> { texture, width, height, depth, mips, format, dimension, storage }
const samplerCache = new Map();       // JSON -> GPUSampler
// Bind groups kept across jobs: reused while they point at the very same buffers and textures
// (creating hundreds per frame was a large part of the phone's time per job).
const sharedGroups = new WeakMap(); // bgl -> Map(entriesKey -> { deps, group })
const layoutCache = new Map();        // JSON -> { bgls, pipelineLayout }
const moduleCache = new Map();        // WGSL -> GPUShaderModule
const renderPipelineCache = new Map(); // description -> GPURenderPipeline (games reuse pipelines every frame)
const computePipelineCache = new Map(); // description -> GPUComputePipeline

// Formats WebGPU lets shaders use as storage textures.
const STORAGE_FORMATS = new Set(['rgba8unorm', 'rgba8snorm', 'rgba8uint', 'rgba8sint', 'rgba16uint', 'rgba16sint', 'rgba16float',
  'r32uint', 'r32sint', 'r32float', 'rg32uint', 'rg32sint', 'rg32float', 'rgba32uint', 'rgba32sint', 'rgba32float', 'bgra8unorm']);

// 16-bit normalized textures are stored as 16-bit float: WebGPU's 16-bit norm formats can't be
// filtered, and games sample their render targets with filtering.
const realFormat = f => (f && /^(r|rg|rgba)16(u|s)norm$/.test(f) ? f.replace(/16(u|s)norm$/, '16float') : f);

function srgbTwin(f) {
  if (/^(rgba8unorm|bgra8unorm)$/.test(f)) return [f + '-srgb'];
  if (/^(rgba8unorm|bgra8unorm)-srgb$/.test(f)) return [f.slice(0, -5)];
  return [];
}
function getImage(im) {
  // 16-bit normalized formats need texture-formats-tier1; without it, store them as 16-bit float.
  if (realFormat(im.format) !== im.format) im = { ...im, format: realFormat(im.format) };
  const dimension = im.dimension || '2d';
  const depth = im.depth || 1, mips = im.mips || 1;
  const storage = !!im.storage && STORAGE_FORMATS.has(im.format);
  let e = persistentImages.get(im.id);
  if (e && (e.width !== im.width || e.height !== im.height || e.depth !== depth || e.mips !== mips || e.format !== im.format ||
      e.dimension !== dimension || e.storage !== storage)) { e.texture.destroy(); e = null; }
  if (!e) {
    // 1D textures can't be render targets in WebGPU.
    const usage = GPUTextureUsage.COPY_SRC | GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING |
      (dimension === '1d' ? 0 : GPUTextureUsage.RENDER_ATTACHMENT) | (storage ? GPUTextureUsage.STORAGE_BINDING : 0);
    const biggest = Math.max(im.width, dimension === '1d' ? 1 : im.height, dimension === '3d' ? depth : 1);
    const mipLevelCount = Math.max(1, Math.min(mips, Math.floor(Math.log2(biggest)) + 1));
    const size = dimension === '1d' ? [im.width] : [im.width, im.height, depth];
    e = { width: im.width, height: im.height, depth, mips, format: im.format, dimension, storage,
      // Vulkan views may reinterpret unorm <-> sRGB (DXVK renders sRGB views of plain RGBA backbuffers).
      texture: device.createTexture({ size, format: im.format, dimension, mipLevelCount, usage, viewFormats: srgbTwin(im.format) }) };
    persistentImages.set(im.id, e);
  }
  return e.texture;
}

// `types` (from the pipeline's shaders) gives each texture's view dimension and sample type,
// marks comparison samplers and says how storage buffers and storage images are used; Vulkan
// descriptor layouts don't carry that, WebGPU layouts need it.
// `gs` (geometry shader emulation, icd/src/gs.rs): adds the glue bind group at gs.group, for
// the compute steps (gs.compute, every binding visible to compute) or the pass-through draw.
function getLayout(l, types, gs) {
  const key = JSON.stringify([l.sets, types || null, gs || null]);
  let e = layoutCache.get(key);
  if (!e) {
    const T = types || {};
    const sets = l.sets.slice();
    if (gs) while (sets.length < gs.group) sets.push([]);
    const bgls = sets.map((entries, si) => device.createBindGroupLayout({ entries: entries.map(en => {
      const k = `${si}:${en.binding}`;
      const out = { binding: en.binding, visibility: gs && gs.compute ? GPUShaderStage.COMPUTE : en.visibility };
      if (en.kind === 'uniform') out.buffer = { type: 'uniform' };
      else if (en.kind === 'storage') {
        const rw = T.buffers && T.buffers[k] === 'storage';
        out.buffer = { type: rw ? 'storage' : 'read-only-storage' };
        if (rw) out.visibility &= ~GPUShaderStage.VERTEX; // writable storage isn't allowed in vertex shaders
      } else if (en.kind === 'texture') {
        const t = T.textures && T.textures[k];
        out.texture = { sampleType: t ? t[1] : 'float', viewDimension: t ? t[0] : '2d' };
      } else if (en.kind === 'storageTexture') {
        const s = (T.storage && T.storage[k]) || ['2d', 'rgba8unorm', 'write-only'];
        out.storageTexture = { access: s[2], format: s[1], viewDimension: s[0] };
        out.visibility &= ~GPUShaderStage.VERTEX;
      } else if (en.kind === 'sampler') out.sampler = { type: T.samplers && T.samplers[k] === 'comparison' ? 'comparison' : 'filtering' };
      return out;
    }) }));
    const empty = sets.map((entries, i) => entries.length ? null : device.createBindGroup({ layout: bgls[i], entries: [] }));
    let glue = null;
    if (gs) {
      const C = GPUShaderStage.COMPUTE, ro = { type: 'read-only-storage' };
      glue = device.createBindGroupLayout({ entries: gs.compute ? [
        { binding: 0, visibility: C, buffer: { type: 'uniform' } },
        { binding: 1, visibility: C, buffer: { type: 'storage' } },
        { binding: 2, visibility: C, buffer: { type: 'storage' } },
        { binding: 3, visibility: C, buffer: { type: 'storage' } },
        { binding: 4, visibility: C, buffer: ro },
        ...Array.from({ length: gs.nvb || 0 }, (_, k) => ({ binding: 5 + k, visibility: C, buffer: ro })),
      ] : [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: ro },
        ...(gs.layered ? [{ binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }] : [])] });
    }
    e = { bgls, empty, sets, glue, types: types || null, pipelineLayout: device.createPipelineLayout({ bindGroupLayouts: glue ? [...bgls, glue] : bgls }) };
    e.key = key;
    layoutCache.set(key, e);
  }
  return e;
}

// Geometry shader emulation scratch: vertex records (shared, each draw's steps run in order) and
// one {params, args, out} set per emulated draw of a job, reused by later jobs.
let gsRec = null;
const gsPool = [];
// Diagnostics: each reason a geometry shader draw is dropped is logged once, and the first few
// draws read back how many vertices they produced.
const gsNotes = new Set();
const gsNote = m => { if (!gsNotes.has(m) && gsNotes.size < 40) { gsNotes.add(m); log('geometry shader: ' + m); } };
let gsChecks = 0;
const layerUniforms = [];
function layerUniform(l) {
  if (!layerUniforms[l]) {
    layerUniforms[l] = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(layerUniforms[l], 0, new Uint32Array([l, 0, 0, 0]));
  }
  return layerUniforms[l];
}
const gsPipeCache = new Map(); // layout key + WGSL -> Promise<GPUComputePipeline | null>

let dummyUniformBuf = null;
function dummyUniform() {
  if (!dummyUniformBuf) dummyUniformBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM });
  return dummyUniformBuf;
}
let dummyStorageBuf = null;
function dummyStorage() {
  if (!dummyStorageBuf) dummyStorageBuf = device.createBuffer({ size: 256, usage: GPUBufferUsage.STORAGE });
  return dummyStorageBuf;
}
const dummyTextures = new Map();
function dummyTexture(dim, sample) {
  const key = dim + sample;
  let t = dummyTextures.get(key);
  if (!t) {
    const format = sample === 'depth' ? 'depth32float' : sample === 'sint' ? 'rgba8sint' : sample === 'uint' ? 'rgba8uint' : 'rgba8unorm';
    const cube = dim === 'cube' || dim === 'cube-array';
    const td = dim === '1d' ? '1d' : dim === '3d' ? '3d' : '2d';
    const size = dim === '1d' ? [1] : dim === '3d' ? [1, 1, 1] : cube ? [1, 1, 6] : [1, 1, 1];
    t = device.createTexture({ size, dimension: td, format, usage: GPUTextureUsage.TEXTURE_BINDING });
    dummyTextures.set(key, t);
  }
  return t;
}
function dummyStorageTexture(dim, format) {
  const key = 'storage' + dim + format;
  let t = dummyTextures.get(key);
  if (!t) {
    t = device.createTexture({ size: dim === '1d' ? [1] : [1, 1, 1], dimension: dim === '1d' ? '1d' : dim === '3d' ? '3d' : '2d',
      format, usage: GPUTextureUsage.STORAGE_BINDING });
    dummyTextures.set(key, t);
  }
  return t;
}

function getSampler(desc) {
  const key = JSON.stringify(desc);
  let s = samplerCache.get(key);
  if (!s) { s = device.createSampler(desc); samplerCache.set(key, s); }
  return s;
}

// Fast present: the finished frame is drawn (and scaled) straight onto a WebGPU canvas and the
// JPEG is made from that, so there is no read-back to JavaScript and no per-pixel loop.
// Several canvases, because the next frame starts while this one is still being encoded.
let gpuPresentOk = null; // null = not checked yet
const presentSlots = [];
const presentPipes = new Map(); // canvas format -> { pipeline, bgl, sampler }
const PRESENT_WGSL = `
@group(0) @binding(0) var t: texture_2d<f32>;
@group(0) @binding(1) var s: sampler;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  var o: V;
  o.pos = vec4f(p * 2.0 - 1.0, 0.0, 1.0);
  o.uv = vec2f(p.x, 1.0 - p.y);
  return o;
}
@fragment fn fs(v: V) -> @location(0) vec4f {
  return vec4f(textureSampleLevel(t, s, v.uv, 0.0).rgb, 1.0);
}`;
function presentPipe(fmt) {
  let p = presentPipes.get(fmt);
  if (p) return p;
  const module = device.createShaderModule({ code: PRESENT_WGSL });
  const bgl = device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } }] });
  p = { bgl, sampler: device.createSampler({ magFilter: 'linear', minFilter: 'linear' }),
    pipeline: device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
      vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }] },
      primitive: { topology: 'triangle-list' } }) };
  presentPipes.set(fmt, p);
  return p;
}
function presentSlot(w, h) {
  if (typeof OffscreenCanvas === 'undefined') return null;
  let slot = presentSlots.find(s => !s.busy && s.w === w && s.h === h);
  if (!slot) {
    if (presentSlots.filter(s => s.busy).length >= 4) return null;
    const free = presentSlots.findIndex(s => !s.busy);
    if (free >= 0) presentSlots.splice(free, 1);
    const canvas = new OffscreenCanvas(w, h);
    const ctx = canvas.getContext('webgpu');
    if (!ctx) return null;
    const format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device, format, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT });
    slot = { canvas, ctx, format, w, h, busy: false };
    presentSlots.push(slot);
  }
  return slot;
}
// Draw `src` scaled to w x h onto a free canvas, in `enc`. Returns the slot (busy) or null.
function encodeGpuPresent(enc, src, w, h) {
  if (!src || src.dimension !== '2d') return null;
  const slot = presentSlot(w, h);
  if (!slot) return null;
  const p = presentPipe(slot.format);
  // read the stored bytes as they are (an sRGB texture is viewed as its linear twin: no decode)
  const vf = src.format.endsWith('-srgb') ? src.format.slice(0, -5) : src.format;
  const view = src.createView({ dimension: '2d', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1,
    ...(vf !== src.format ? { format: vf } : {}) });
  const group = device.createBindGroup({ layout: p.bgl, entries: [{ binding: 0, resource: view }, { binding: 1, resource: p.sampler }] });
  const pass = enc.beginRenderPass({ colorAttachments: [{ view: slot.ctx.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store',
    clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
  pass.setPipeline(p.pipeline); pass.setBindGroup(0, group); pass.draw(3); pass.end();
  slot.busy = true;
  return slot;
}
async function finishGpuPresent(slot, quality) {
  try {
    const blob = await slot.canvas.convertToBlob({ type: 'image/jpeg', quality });
    if (!blob || blob.type !== 'image/jpeg') throw new Error('this Safari cannot make a JPEG from a WebGPU canvas');
    return new Uint8Array(await blob.arrayBuffer());
  } finally { slot.busy = false; }
}
// Checked once: can this browser draw to an OffscreenCanvas with WebGPU and make a JPEG of it?
async function checkGpuPresent() {
  if (gpuPresentOk !== null) return gpuPresentOk;
  gpuPresentOk = false;
  try {
    device.pushErrorScope('validation');
    const tex = device.createTexture({ size: [8, 8], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
    const enc = device.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 1, g: 0, b: 0, a: 1 } }] }).end();
    const slot = encodeGpuPresent(enc, tex, 8, 8);
    device.queue.submit([enc.finish()]);
    const err = await device.popErrorScope();
    if (!slot || err) { if (slot) slot.busy = false; throw new Error(err ? err.message : 'no WebGPU canvas'); }
    const jpg = await finishGpuPresent(slot, 0.8);
    tex.destroy();
    gpuPresentOk = jpg.byteLength > 100;
  } catch (e) {
    log('fast frame path unavailable, using the slower one: ' + (e.message || e));
  }
  if (gpuPresentOk) log('fast frame path on');
  return gpuPresentOk;
}

// Frames go back to the laptop as JPEG: ~10-20x smaller than raw pixels over the cable/Wi-Fi.
let jpegCanvas = null;
async function jpegEncode(px, w, h, bgra, quality) {
  // Opaque RGBA for ImageData (swap B/R if the swapchain is BGRA; force alpha to 255).
  const u32 = new Uint32Array(px.buffer, px.byteOffset, w * h);
  for (let i = 0; i < u32.length; i++) {
    const v = u32[i];
    u32[i] = bgra ? (((v & 0x0000ff00) | ((v >>> 16) & 0xff) | ((v & 0xff) << 16)) | 0xff000000) >>> 0 : (v | 0xff000000) >>> 0;
  }
  if (!jpegCanvas || jpegCanvas.width !== w || jpegCanvas.height !== h) {
    jpegCanvas = typeof OffscreenCanvas !== 'undefined' ? new OffscreenCanvas(w, h) : Object.assign(document.createElement('canvas'), { width: w, height: h });
  }
  const ctx = jpegCanvas.getContext('2d');
  ctx.putImageData(new ImageData(new Uint8ClampedArray(px.buffer, px.byteOffset, w * h * 4), w, h), 0, 0);
  const blob = jpegCanvas.convertToBlob
    ? await jpegCanvas.convertToBlob({ type: 'image/jpeg', quality })
    : await new Promise(r => jpegCanvas.toBlob(r, 'image/jpeg', quality));
  return new Uint8Array(await blob.arrayBuffer());
}

// Scaled / format-converting image blits (vkCmdBlitImage, mipmap generation) draw a textured triangle.
const BLIT_WGSL = `
struct P { rect: vec4f }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var smp: sampler;
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
  var o: V;
  let x = f32((i << 1u) & 2u);
  let y = f32(i & 2u);
  o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  o.uv = p.rect.xy + vec2f(x, y) * p.rect.zw;
  return o;
}
@fragment fn fs(v: V) -> @location(0) vec4f { return textureSampleLevel(tex, smp, v.uv, 0.0); }
`;
const blitCache = new Map(); // dst format -> { pipe, bgl } | null
async function getBlit(format) {
  let e = blitCache.get(format);
  if (e === undefined) {
    try {
      const module = device.createShaderModule({ code: BLIT_WGSL });
      const bgl = device.createBindGroupLayout({ entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ] });
      const pipe = await device.createRenderPipelineAsync({
        layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
        vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format }] },
        primitive: { topology: 'triangle-list' },
      });
      e = { pipe, bgl };
    } catch (err) { e = null; log(`image blits into ${format} are not supported here`); }
    blitCache.set(format, e);
  }
  return e;
}

const mipDim = (v, m) => Math.max(1, v >> m);

// Games (Unity's _CameraDepthTexture through DXVK, for depth of field, fog, soft particles...)
// read depth buffers as ordinary float textures. WebGPU can't bind a depth texture that way, so
// such a texture gets a float copy, refreshed right before each pass or dispatch that reads it.
const depthCopies = new Map(); // depth image id -> { src, tex, group }
const reportedSwaps = new Set(); // bindings swapped for placeholders, logged once each
// Why draws were skipped, each reason logged once (pipeline ids are the laptop driver's handles).
const skipNotes = new Set();
const noteSkip = why => { if (!skipNotes.has(why) && skipNotes.size < 30) { skipNotes.add(why); log('draws skipped: ' + why); } };
const depthAsFloat = new Set(); // depth image ids some shader reads as a plain float texture
let depthBlit = null;
function getDepthBlit() {
  if (depthBlit) return depthBlit;
  const fmt = device.features.has('float32-filterable') ? 'r32float' : 'r16float';
  const module = device.createShaderModule({ code: `
@group(0) @binding(0) var d: texture_depth_2d;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  return vec4f(textureLoad(d, vec2i(p.xy), 0), 0.0, 0.0, 1.0);
}` });
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'depth' } }] });
  const pipeline = device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }] },
    primitive: { topology: 'triangle-list' } });
  return (depthBlit = { bgl, pipeline, fmt });
}
// Every write to a texture bumps its generation; a copy is only redone when its source changed.
const texGen = new WeakMap();
let genCounter = 0;
const genOf = t => texGen.get(t) || 0;

// Texture views with a component swizzle (DXVK: D3D's A8 format for text, formats without alpha,
// ...). WebGPU views can't swizzle, so the phone keeps a swizzled copy of such a view.
const swizzleCopies = new Map(); // key -> { src, gen, tex, b, groups }
const swizzleBlits = new Map();
const swizzleKey = en => `${en.image}|${en.swizzle}|${en.baseMip || 0}|${en.mips || 1}|${en.baseLayer || 0}|${en.format || ''}`;
const viewFormatOf = (t, en) => en.format && en.format !== t.format && srgbTwin(t.format).includes(en.format) ? en.format : t.format;
const swizzleable = t => !!t && t.dimension === '2d' && !t.format.startsWith('depth') && !t.format.includes('stencil') && !/int$/.test(t.format);
// A texture viewed with a format of the other kind (D3D typeless formats): an integer texture read
// as float, or a 32-bit float texture (a typeless render target, see the ICD's create_image) read
// as integers of the same size.
const chans32 = f => { const m = /^(r|rg|rgba)32(uint|sint|float)$/.exec(f || ''); return m ? m[1].length : 0; };
const reinterpreted = (t, en) => !!t && t.dimension === '2d' && !!en.format && (
  (/int$/.test(t.format) && !/int$/.test(en.format)) ||
  (/32float$/.test(t.format) && /32(u|s)int$/.test(en.format) && chans32(t.format) === chans32(en.format)));
// Integer textures seen read as float without a view format, and the float twin they are read as.
const intAsFloat = new Set();
const floatTwin = f => /^(r|rg|rgba)32(uint|sint)$/.test(f || '') ? f.replace(/(u|s)int$/, 'float') : null;
// Gives such an entry its float view format (true if it changed).
function fixEn(en) {
  if (en.kind !== 'texture' || en.format || !intAsFloat.has(en.image)) return false;
  const f = floatTwin(imageTextures.get(en.image)?.format);
  if (!f) return false;
  en.format = f;
  return true;
}
const needsCopy = (t, en) => (!!en.swizzle && swizzleable(t)) || reinterpreted(t, en);
function swizzleTarget(f) {
  if (f.endsWith('-srgb')) return 'rgba8unorm-srgb';
  if (/^(r|rg|rgba|bgra)8unorm$/.test(f) || /^(bc[1-7]|etc2|astc)/.test(f)) return 'rgba8unorm';
  if (/32float$/.test(f) && device.features.has('float32-filterable')) return 'rgba32float';
  return 'rgba16float';
}
// Gives the vertex shader's output at `loc` the same @interpolate(...) as the fragment shader's
// input there (or none). Only outputs change: the @vertex function's own parameters are inputs.
function interpAt(src, loc, skip) {
  const re = new RegExp(String.raw`@location\(\s*${loc}\s*\)\s*(@interpolate\([^)]*\)\s*)?`, 'g');
  const hits = [];
  for (let m; (m = re.exec(src));) if (!skip || !skip(m.index)) hits.push(m);
  return hits;
}
function copyInterpolation(vs, fs, loc) {
  const fsHit = interpAt(fs, loc)[0];
  const want = fsHit && fsHit[1] ? fsHit[1].trim() : '';
  const v = vs.indexOf('@vertex'), sigEnd = v >= 0 ? vs.indexOf('{', v) : -1;
  const inSig = i => v >= 0 && i > v && i < sigEnd;
  let out = vs;
  for (const m of interpAt(vs, loc, inSig).reverse()) {
    const repl = `@location(${loc}) ` + (want ? want + ' ' : '');
    out = out.slice(0, m.index) + repl + out.slice(m.index + m[0].length);
  }
  return out;
}
let interpNoted = false;
function noteInterpFixed() {
  if (!interpNoted) { interpNoted = true; log('fixed a shader pair that disagreed on interpolation; its draws now show'); }
}

function getSwizzleBlit(sw, fmt, src = 'float', bits = false) {
  const key = sw + fmt + src + bits;
  let b = swizzleBlits.get(key);
  if (b) return b;
  // The copy's own type: float, or (a float texture read as integers) u32 / i32.
  const out = /uint$/.test(fmt) ? 'u' : /sint$/.test(fmt) ? 'i' : 'f';
  const one = out === 'f' ? '1.0' : out === 'u' ? '1u' : '1i', zero = out === 'f' ? '0.0' : out === 'u' ? '0u' : '0i';
  const pick = ch => ch === '0' ? zero : ch === '1' ? one : `c.${ch}`;
  const conv = src === 'float' && out === 'f' ? '' : bits ? `bitcast<vec4${out}>` : `vec4${out}`;
  const module = device.createShaderModule({ code: `
@group(0) @binding(0) var t: texture_2d<${src === 'uint' ? 'u32' : src === 'sint' ? 'i32' : 'f32'}>;
@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}
@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4${out} {
  let c = ${conv}(textureLoad(t, vec2i(p.xy), 0));
  return vec4${out}(${[...sw].map(pick).join(', ')});
}` });
  const bgl = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: src === 'float' ? 'unfilterable-float' : src } }] });
  const pipeline = device.createRenderPipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [bgl] }),
    vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: fmt }] },
    primitive: { topology: 'triangle-list' } });
  b = { bgl, pipeline };
  swizzleBlits.set(key, b);
  return b;
}
function refreshSwizzleCopy(enc, en, src) {
  const reint = reinterpreted(src, en);
  const sw = en.swizzle || 'rgba';
  if (!(reint || swizzleable(src)) || !/^[rgba01]{4}$/.test(sw)) return;
  const base = en.baseMip || 0, layer = en.baseLayer || 0;
  if (base >= src.mipLevelCount || layer >= src.depthOrArrayLayers) return;
  const n = Math.max(1, Math.min(en.mips || 1, src.mipLevelCount - base));
  const vf = reint ? src.format : viewFormatOf(src, en);
  const toInt = reint && /int$/.test(en.format);
  const fmt = toInt ? en.format : swizzleTarget(reint ? en.format : vf);
  const key = swizzleKey(en);
  let c = swizzleCopies.get(key);
  if (!c || c.src !== src || c.tex.mipLevelCount !== n || c.tex.format !== fmt) {
    if (c) c.tex.destroy();
    if (reint && !reportedSwaps.has('reint:' + src.format + en.format)) {
      reportedSwaps.add('reint:' + src.format + en.format);
      log(`a ${src.format} texture read as ${en.format} now uses a converted copy`);
    }
    const b = toInt ? getSwizzleBlit(sw, fmt, 'float', true)
      : reint ? getSwizzleBlit(sw, fmt, src.format.endsWith('sint') ? 'sint' : 'uint', /32float$/.test(en.format) && /32(u|s)int$/.test(src.format))
      : getSwizzleBlit(sw, fmt);
    c = { src, gen: -1, b, groups: [], tex: device.createTexture({ size: [mipDim(src.width, base), mipDim(src.height, base)], mipLevelCount: n,
      format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }) };
    for (let m = 0; m < n; m++) c.groups.push(device.createBindGroup({ layout: b.bgl, entries: [{ binding: 0, resource: src.createView({
      dimension: '2d', baseMipLevel: base + m, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1, format: vf }) }] }));
    swizzleCopies.set(key, c);
  }
  if (c.gen === genOf(src)) return; // unchanged since the last copy
  c.gen = genOf(src);
  for (let m = 0; m < n; m++) {
    const p = enc.beginRenderPass({ colorAttachments: [{ view: c.tex.createView({ baseMipLevel: m, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store',
      clearValue: { r: 0, g: 0, b: 0, a: 0 } }] });
    p.setPipeline(c.b.pipeline); p.setBindGroup(0, c.groups[m]); p.draw(3); p.end();
  }
}

function refreshDepthCopy(enc, id, src) {
  if (!src || !src.format.startsWith('depth') || src.dimension !== '2d' || src.sampleCount > 1) return;
  const b = getDepthBlit();
  let c = depthCopies.get(id);
  if (!c || c.src !== src) {
    if (c) c.tex.destroy();
    c = { src, tex: device.createTexture({ size: [src.width, src.height], format: b.fmt,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }) };
    c.group = device.createBindGroup({ layout: b.bgl, entries: [{ binding: 0, resource: src.createView({
      dimension: '2d', aspect: 'depth-only', baseMipLevel: 0, mipLevelCount: 1, baseArrayLayer: 0, arrayLayerCount: 1 }) }] });
    c.gen = -1;
    depthCopies.set(id, c);
  }
  if (c.gen === genOf(src)) return;
  c.gen = genOf(src);
  const p = enc.beginRenderPass({ colorAttachments: [{ view: c.tex.createView(), loadOp: 'clear', storeOp: 'store',
    clearValue: { r: 1, g: 0, b: 0, a: 1 } }] });
  p.setPipeline(b.pipeline); p.setBindGroup(0, c.group); p.draw(3); p.end();
}
const hasStencil = f => f.includes('stencil');

// Bytes per texel of the plain color formats a reinterpreting copy may involve (0: not one).
function texelBytes(f) {
  let m = /^(r|rg|rgba)(8|16|32)(unorm|snorm|uint|sint|float)$/.exec(f);
  if (m) return m[1].length * (+m[2] / 8);
  if (/^(rgba8unorm|bgra8unorm)-srgb$|^bgra8unorm$|^rgb10a2(unorm|uint)$|^rg11b10ufloat$/.test(f)) return 4;
  return 0;
}
// vkCmdCopyImage between images of different formats with the same texel size (D3D typeless
// copies: a float render target into an integer texture and back) copies the bits; WebGPU only
// copies within one format, so the bits go through a buffer.
let reportedCrossCopy = false;
function copyAcrossFormats(enc, s, d, regions, created) {
  const bpt = texelBytes(s.format);
  if (!bpt || bpt !== texelBytes(d.format) || s.dimension !== '2d' || d.dimension !== '2d') {
    if (!reportedCrossCopy) { reportedCrossCopy = true; log(`copy from ${s.format} to ${d.format} skipped`); }
    return;
  }
  for (const r of regions) {
    if (r.srcMip >= s.mipLevelCount || r.dstMip >= d.mipLevelCount) continue;
    const w = Math.min(r.width, mipDim(s.width, r.srcMip) - r.srcX, mipDim(d.width, r.dstMip) - r.dstX);
    const h = Math.min(r.height, mipDim(s.height, r.srcMip) - r.srcY, mipDim(d.height, r.dstMip) - r.dstY);
    const layers = Math.min(r.layers || 1, s.depthOrArrayLayers - r.srcLayer, d.depthOrArrayLayers - r.dstLayer);
    if (w <= 0 || h <= 0 || layers <= 0) continue;
    const bytesPerRow = Math.ceil(w * bpt / 256) * 256;
    const buf = device.createBuffer({ size: bytesPerRow * h * layers, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    created.push(buf);
    enc.copyTextureToBuffer({ texture: s, mipLevel: r.srcMip, origin: { x: r.srcX, y: r.srcY, z: r.srcLayer } },
      { buffer: buf, bytesPerRow, rowsPerImage: h }, [w, h, layers]);
    enc.copyBufferToTexture({ buffer: buf, bytesPerRow, rowsPerImage: h },
      { texture: d, mipLevel: r.dstMip, origin: { x: r.dstX, y: r.dstY, z: r.dstLayer } }, [w, h, layers]);
  }
}

async function runRender(h, bufs = {}, release = () => {}) {
  if (!device) throw new Error('GPU not ready');
  const t0 = performance.now();
  const modules = new Map(), pipes = new Map(), gpuBufs = new Map(), bufLens = new Map(), layouts = defLayouts, textures = imageTextures, pipeLayouts = new Map();
  const created = [];

  for (const id of h.release || []) {
    const e = persistentImages.get(id); if (e) { e.texture.destroy(); persistentImages.delete(id); }
    const c = depthCopies.get(id); if (c) { c.tex.destroy(); depthCopies.delete(id); depthAsFloat.delete(id); }
    for (const [k, sc] of swizzleCopies) if (k.startsWith(id + '|')) { sc.tex.destroy(); swizzleCopies.delete(k); }
  }

  device.pushErrorScope('validation');
  // Buffer data the app wrote (vertices, indices, uniforms, storage), uploaded fresh for this job.
  for (const id of h.releaseBuffers || []) { const e = persistBufs.get(id); if (e) { e.buf.destroy(); persistBufs.delete(id); } }
  for (const u of h.uploads || []) {
    const data = bufs[u.name];
    if (u.persist) {
      // A buffer that lives on the phone between jobs: only the changed pages arrive (patches).
      const size = align(Math.max(u.size, 4), 4);
      let e = persistBufs.get(u.id);
      if (!e || e.size !== size) {
        if (e) e.buf.destroy();
        e = { size, buf: device.createBuffer({ size, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.UNIFORM |
          GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) };
        persistBufs.set(u.id, e);
      }
      let pos = 0;
      for (const [off, len] of u.patches) {
        const whole = len - (len % 4);
        if (whole) device.queue.writeBuffer(e.buf, off, data, pos, whole);
        if (len % 4) { const tail = new Uint8Array(4); tail.set(data.subarray(pos + whole, pos + len)); device.queue.writeBuffer(e.buf, off + whole, tail); }
        pos += len;
      }
      gpuBufs.set(u.id, e.buf); bufLens.set(u.id, u.size);
      continue;
    }
    const size = align(Math.max(data.byteLength, 4), 4);
    const b = device.createBuffer({ size, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.INDEX | GPUBufferUsage.UNIFORM |
      GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
    const whole = data.byteLength - (data.byteLength % 4);
    if (whole) device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, whole);
    if (data.byteLength % 4) { // writeBuffer wants multiples of 4
      const tail = new Uint8Array(4); tail.set(data.subarray(whole));
      device.queue.writeBuffer(b, whole, tail);
    }
    gpuBufs.set(u.id, b); bufLens.set(u.id, data.byteLength); created.push(b);
  }
  for (const im of h.images || []) getImage(im);
  for (const l of h.layouts || []) defLayouts.set(l.id, l);
  // New definitions are kept; this job then uses whichever of all of them its ops refer to.
  for (const s of h.shaders || []) defShaders.set(s.id, s.wgsl);
  for (const p of h.pipelines || []) defPipes.set(p.id, p);
  for (const p of h.computePipelines || []) defCPipes.set(p.id, p);
  {
    const usedP = new Set(), usedC = new Set();
    for (const op of h.ops) if (op.op === 'setPipeline') usedP.add(op.pipeline); else if (op.op === 'setComputePipeline') usedC.add(op.pipeline);
    const pl = [...usedP].map(id => defPipes.get(id)).filter(Boolean), cpl = [...usedC].map(id => defCPipes.get(id)).filter(Boolean);
    const sh = new Set();
    for (const p of pl) { sh.add(p.vs.shader); if (p.fs) sh.add(p.fs.shader); if (p.gs) { sh.add(p.gs.vsc); sh.add(p.gs.gsc); } }
    for (const p of cpl) sh.add(p.shader);
    h.pipelines = pl; h.computePipelines = cpl;
    h.shaders = [...sh].filter(id => defShaders.has(id)).map(id => ({ id, wgsl: defShaders.get(id) }));
  }
  const wgslOf = new Map();
  const shaderErrors = [];
  for (const s of h.shaders) {
    wgslOf.set(s.id, s.wgsl);
    let m = moduleCache.get(s.wgsl);
    if (m === undefined) {
      // Check each new shader on its own: one the phone rejects should only skip the draws that
      // use it, not lose the whole frame.
      device.pushErrorScope('validation');
      const mod = device.createShaderModule({ code: s.wgsl });
      const bad = await device.popErrorScope();
      m = bad ? null : mod;
      if (bad) {
        const msg = String(bad.message);
        log(`a shader could not be compiled here, draws using it are skipped: ${msg.split('\n').find(l => l.includes('error')) || msg.split('\n')[0]}`);
        // Send the details to the laptop (it writes them to the game's log): the message, the
        // shader line it points at, and the shader itself.
        const src = s.wgsl.split('\n');
        const at = /:(\d+):(\d+)/.exec(msg);
        const line = at ? src[Number(at[1]) - 1] : '';
        shaderErrors.push({ id: s.id, message: msg.slice(0, 1500), line: line ? line.slice(0, 400) : '', wgsl: s.wgsl.slice(0, 300000) });
      }
      moduleCache.set(s.wgsl, m);
    }
    modules.set(s.id, m);
  }
  // Pipelines are compiled once and cached. A pipeline the phone rejects is remembered as bad
  // and its draws are skipped, instead of losing the whole frame.
  const pipeMeta = new Map();
  const pipeJobs = [], building = new Map();
  const gsIds = new Set(), gsOf = new Map(), gsJobs = [];
  for (const p of h.pipelines) {
    const ldef = p.layout != null ? layouts.get(p.layout) : null;
    const lay = ldef ? getLayout(ldef, p.bindings, p.gs ? { group: p.gs.group, layered: !!p.gs.layered } : undefined) : null;
    if (lay) pipeLayouts.set(p.id, lay);
    if (p.gs) {
      // Geometry shader: its vertex and geometry stages run as compute shaders (see gsRun).
      gsIds.add(p.id);
      if (!lay) { pipes.set(p.id, null); continue; }
      const clay = getLayout(ldef, p.bindings, { group: p.gs.group, compute: true, nvb: p.gs.vbSlots.length });
      const mk = sid => {
        const m = modules.get(sid);
        if (!m) return Promise.resolve(null);
        const ck = clay.key + '\u0000' + wgslOf.get(sid);
        let pr = gsPipeCache.get(ck);
        if (!pr) {
          pr = device.createComputePipelineAsync({ layout: clay.pipelineLayout, compute: { module: m, entryPoint: 'pgxmain' } }).catch(e => {
            log(`a geometry shader step could not be built here, its draws are skipped: ${String(e.message || e).split('\n')[0]}`);
            return null;
          });
          gsPipeCache.set(ck, pr);
        }
        return pr;
      };
      gsJobs.push(Promise.all([mk(p.gs.vsc), mk(p.gs.gsc)]).then(([a, b]) => { if (a && b) gsOf.set(p.id, { ...p.gs, clay, rlay: lay, vsPipe: a, gsPipe: b }); }));
    }
    const vbSlots = (p.vertexBuffers || []).map((b, i) => (b ? i : -1)).filter(i => i >= 0);
    // (pipeline definitions stay on the phone now, so their keys are worked out once)
    pipeMeta.set(p.id, { lay, vbSlots, tkey: p._tkey ??= JSON.stringify(p.targets.map(t => (t ? realFormat(t.format) : null))), depthFormat: p.depth ? p.depth.format : null });
    const cacheKey = p._ck ??= JSON.stringify([p.vs.entry, p.fs ? p.fs.entry : null, p.targets, p.topology, p.cull, p.frontFace, p.vertexBuffers, p.depth,
      lay ? lay.key : null]) + wgslOf.get(p.vs.shader) + '\u0000' + (p.fs ? wgslOf.get(p.fs.shader) : '');
    if (!modules.get(p.vs.shader) || (p.fs && !modules.get(p.fs.shader))) { pipes.set(p.id, null); continue; }
    let pipe = renderPipelineCache.get(cacheKey);
    if (pipe === undefined) {
      // Compile every new pipeline of this job at once: one after the other takes tens of seconds
      // on a phone when a game creates hundreds at start-up.
      let prom = building.get(cacheKey);
      if (!prom) {
        prom = (async () => {
          try {
          const st = p.depth && p.depth.stencil;
          return await device.createRenderPipelineAsync({
            layout: lay ? lay.pipelineLayout : 'auto',
            vertex: { module: modules.get(p.vs.shader), entryPoint: p.vs.entry, buffers: p.vertexBuffers || [] },
            ...(p.fs ? { fragment: { module: modules.get(p.fs.shader), entryPoint: p.fs.entry, targets: p.targets.map(t => (t ? {
              format: realFormat(t.format), writeMask: t.mask ?? 0xF, ...(t.blend ? { blend: t.blend } : {}),
            } : null)) } } : {}),
            ...(p.depth ? { depthStencil: { format: p.depth.format, depthWriteEnabled: p.depth.write, depthCompare: p.depth.compare,
              ...(st ? { stencilFront: st.front, stencilBack: st.back, stencilReadMask: st.readMask, stencilWriteMask: st.writeMask } : {}) } } : {}),
            primitive: { topology: p.topology, cullMode: p.cull, frontFace: p.frontFace },
          });
          } catch (e) {
            // The vertex and fragment stages disagree on how a value is interpolated (D3D and
            // Vulkan allow it, WebGPU doesn't): give the vertex output the fragment's attribute,
            // as WebGPU names them one location at a time, and try again.
            let err = e, vsSrc = wgslOf.get(p.vs.shader);
            const fsSrc = p.fs ? wgslOf.get(p.fs.shader) : null;
            for (let tries = 0; tries < 12 && vsSrc && fsSrc; tries++) {
              const m = /(?:interpolation|sampling)[^(]*\(\w+\) of the vertex output at location (\d+)/i.exec(String(err.message || err));
              if (!m) break;
              const fixed = copyInterpolation(vsSrc, fsSrc, Number(m[1]));
              if (fixed === vsSrc) break;
              vsSrc = fixed;
              try {
                const st = p.depth && p.depth.stencil;
                const pipe = await device.createRenderPipelineAsync({
                  layout: lay ? lay.pipelineLayout : 'auto',
                  vertex: { module: device.createShaderModule({ code: vsSrc }), entryPoint: p.vs.entry, buffers: p.vertexBuffers || [] },
                  fragment: { module: modules.get(p.fs.shader), entryPoint: p.fs.entry, targets: p.targets.map(t => (t ? {
                    format: realFormat(t.format), writeMask: t.mask ?? 0xF, ...(t.blend ? { blend: t.blend } : {}),
                  } : null)) },
                  ...(p.depth ? { depthStencil: { format: p.depth.format, depthWriteEnabled: p.depth.write, depthCompare: p.depth.compare,
                    ...(st ? { stencilFront: st.front, stencilBack: st.back, stencilReadMask: st.readMask, stencilWriteMask: st.writeMask } : {}) } } : {}),
                  primitive: { topology: p.topology, cullMode: p.cull, frontFace: p.frontFace },
                });
                noteInterpFixed();
                return pipe;
              } catch (e2) { err = e2; }
            }
            log(`a pipeline could not be built here, its draws are skipped: ${String(err.message || err).split('\n')[0]}`);
            return null;
          }
        })();
        building.set(cacheKey, prom);
        prom.then(r => renderPipelineCache.set(cacheKey, r));
      }
      pipeJobs.push([p.id, prom]);
    } else pipes.set(p.id, pipe);
  }
  const tPipes = performance.now();
  await Promise.all(pipeJobs.map(async ([id, prom]) => pipes.set(id, await prom)));
  await Promise.all(gsJobs);
  const pipeMs = performance.now() - tPipes;
  const cpipes = new Map(), cmeta = new Map();
  for (const p of h.computePipelines || []) {
    const lay = p.layout != null && layouts.get(p.layout) ? getLayout(layouts.get(p.layout), p.bindings) : null;
    cmeta.set(p.id, { lay });
    const cacheKey = JSON.stringify([p.entry, lay ? lay.key : null]) + wgslOf.get(p.shader);
    if (!modules.get(p.shader)) { cpipes.set(p.id, null); continue; }
    let pipe = computePipelineCache.get(cacheKey);
    if (pipe === undefined) {
      try {
        pipe = await device.createComputePipelineAsync({ layout: lay ? lay.pipelineLayout : 'auto',
          compute: { module: modules.get(p.shader), entryPoint: p.entry } });
      } catch (e) {
        pipe = null;
        log(`a compute pipeline could not be built here, its dispatches are skipped: ${String(e.message || e).split('\n')[0]}`);
      }
      computePipelineCache.set(cacheKey, pipe);
    }
    cpipes.set(p.id, pipe);
  }

  // Vulkan keeps bound state (pipeline, descriptor sets, vertex buffers, viewport) across render
  // passes; WebGPU forgets it at every pass. Track it here and re-apply it when a pass starts.
  const st = { pipeId: null, groups: [], vbs: [], ib: null, vp: null, sc: null, sref: null, blend: null };
  const cst = { pipeId: null, groups: [] };
  let pass = null, passW = 0, passH = 0, passKey = '[]', passDepthFmt = null;
  let skipped = 0;
  const readbacks = [];
  const enc = device.createCommandEncoder();

  const applyViewport = () => {
    if (!pass || !st.vp) return;
    const v = st.vp;
    const x = Math.max(0, Math.min(v.x, passW - 1)), y = Math.max(0, Math.min(v.y, passH - 1));
    const vw = Math.max(1, Math.min(v.w, passW - x)), vh = Math.max(1, Math.min(v.h, passH - y));
    pass.setViewport(x, y, vw, vh, Math.max(0, Math.min(v.minDepth, 1)), Math.max(0, Math.min(Math.max(v.maxDepth, v.minDepth), 1)));
  };
  const applyScissor = () => {
    if (!pass || !st.sc) return;
    const s = st.sc;
    const x = Math.max(0, Math.min(s.x, passW)), y = Math.max(0, Math.min(s.y, passH));
    pass.setScissorRect(x, y, Math.max(0, Math.min(s.w, passW - x)), Math.max(0, Math.min(s.h, passH - y)));
  };
  const applyPipeline = () => {
    const pipe = st.pipeId != null ? pipes.get(st.pipeId) : null;
    const meta = st.pipeId != null ? pipeMeta.get(st.pipeId) : null;
    if (!pass || !pipe || !meta || meta.tkey !== passKey || meta.depthFormat !== passDepthFmt) return;
    pass.setPipeline(pipe);
    const lay = pipeLayouts.get(st.pipeId);
    if (lay) lay.empty.forEach((bg, i) => { if (bg) pass.setBindGroup(i, bg); });
  };
  const applyAll = () => {
    applyPipeline();
    st.vbs.forEach((v, i) => { if (v) pass.setVertexBuffer(i, v.buf, v.offset); });
    if (st.ib) pass.setIndexBuffer(st.ib.buf, st.ib.format, st.ib.offset);
    if (st.sref != null) pass.setStencilReference(st.sref);
    if (st.blend) pass.setBlendConstant({ r: st.blend[0], g: st.blend[1], b: st.blend[2], a: st.blend[3] });
    applyViewport(); applyScissor();
  };
  // A bind group is only built when it is certain to be valid; an invalid one would poison the
  // whole frame. Built groups are cached per layout for the rest of this job.
  const sampleOk = (fmt, t) => {
    if (t === 'depth') return fmt.startsWith('depth');
    if (fmt.startsWith('depth') || fmt.includes('stencil')) return false;
    if (t === 'sint') return fmt.endsWith('sint');
    if (t === 'uint') return fmt.endsWith('uint');
    return !fmt.endsWith('int') && (device.features.has('float32-filterable') || !/^(r|rg|rgba)32float$/.test(fmt));
  };
  // The texture a binding really gets: a depth texture read as plain float uses its float copy.
  const texFor = (en, sty) => {
    const t = textures.get(en.image);
    if (t && t.format.startsWith('depth') && sty !== 'depth') {
      depthAsFloat.add(en.image);
      const c = depthCopies.get(en.image);
      return c && c.src === t ? c.tex : null;
    }
    if (needsCopy(t, en)) {
      const c = swizzleCopies.get(swizzleKey(en));
      return c && c.src === t ? c.tex : null;
    }
    return t;
  };
  // A copy holds exactly the view's mips of one layer.
  const flatEn = (en, c) => ({ ...en, baseMip: 0, baseLayer: 0, mips: c.mipLevelCount, layers: 1 });
  // Can this texture be viewed the way the shader wants (1d / 2d / 2d-array / cube / cube-array / 3d)?
  const viewOk = (t, en, vd) => {
    const mip = en.baseMip || 0, layer = en.baseLayer || 0, layers = en.layers || 1;
    if (mip >= t.mipLevelCount) return false;
    if (vd === '1d') return t.dimension === '1d';
    if (vd === '3d') return t.dimension === '3d';
    if (t.dimension !== '2d') return false;
    const avail = Math.min(layers, t.depthOrArrayLayers - layer);
    if (vd === '2d' || vd === '2d-array') return avail >= 1;
    return avail >= 6; // cube, cube-array
  };
  const makeView = (t, en, vd) => {
    const mip = en.baseMip || 0, layer = en.baseLayer || 0;
    const d = { dimension: vd, baseMipLevel: mip, mipLevelCount: Math.max(1, Math.min(en.mips || 1, t.mipLevelCount - mip)),
      aspect: hasStencil(t.format) ? 'depth-only' : 'all' };
    if (en.format && en.format !== t.format && srgbTwin(t.format).includes(en.format)) d.format = en.format;
    const layers = Math.min(en.layers || 1, t.depthOrArrayLayers - layer);
    if (vd === '2d') { d.baseArrayLayer = layer; d.arrayLayerCount = 1; }
    else if (vd === '2d-array') { d.baseArrayLayer = layer; d.arrayLayerCount = layers; }
    else if (vd === 'cube') { d.baseArrayLayer = layer; d.arrayLayerCount = 6; }
    else if (vd === 'cube-array') { d.baseArrayLayer = layer; d.arrayLayerCount = layers - (layers % 6); }
    return t.createView(d);
  };
  const groupCache = new Map(); // bgl -> Map(entriesKey -> group|null)
  // Vulkan allows descriptors the shader never reads to stay unwritten (DXVK does this, e.g. the
  // gamma table when gamma is off); WebGPU needs every binding filled, so they get placeholders.
  const placeholder = (kind, set, binding, lay) => {
    const T = lay.types || {}, k = `${set}:${binding}`;
    if (kind === 'uniform') return { buffer: dummyUniform() };
    if (kind === 'storage') return { buffer: dummyStorage() };
    if (kind === 'sampler') return getSampler(T.samplers && T.samplers[k] === 'comparison' ? { compare: 'less' } : {});
    if (kind === 'storageTexture') {
      const s = (T.storage && T.storage[k]) || ['2d', 'rgba8unorm', 'write-only'];
      return dummyStorageTexture(s[0], s[1]).createView({ dimension: s[0] });
    }
    const t = (T.textures && T.textures[k]) || ['2d', 'float'];
    return dummyTexture(t[0], t[1]).createView({ dimension: t[0] });
  };
  let groupWhy = ''; // why the last bind group couldn't be built (for noteSkip)
  const buildGroup = (lay, set, entries) => {
    const bgl = lay.bgls[set];
    let perBgl = groupCache.get(bgl);
    if (!perBgl) { perBgl = new Map(); groupCache.set(bgl, perBgl); }
    // A 32-bit integer texture that the shader reads as float, with no view format saying so
    // (D3D typeless data): read its bits as float through a converted copy, not a blank placeholder.
    for (const en of entries) {
      if (en.kind !== 'texture' || en.format) continue;
      const t = textures.get(en.image), want = lay.types?.textures?.[`${set}:${en.binding}`]?.[1] ?? 'float';
      if (t && floatTwin(t.format) && /float/.test(want)) intAsFloat.add(en.image);
      if (fixEn(en)) delete entries.key;
    }
    const key = entries.key || (entries.key = JSON.stringify(entries));
    if (perBgl.has(key)) return perBgl.get(key);
    const wanted = lay.sets[set] || [];
    const T = lay.types || {};
    const tk = en => `${set}:${en.binding}`;
    const texInfo = en => (T.textures && T.textures[tk(en)]) || ['2d', 'float'];
    const stoInfo = en => (T.storage && T.storage[tk(en)]) || ['2d', 'rgba8unorm', 'write-only'];
    const alignU = device.limits.minUniformBufferOffsetAlignment || 256, alignS = device.limits.minStorageBufferOffsetAlignment || 256;
    // A resource the shader can't take (wrong sample type / format / size) becomes a placeholder
    // for that one binding instead of dropping the whole draw: DXVK binds a uint gamma table that
    // its present shader declares as float, which used to black out every frame.
    const valid = en => {
      switch (en.kind) {
        case 'uniform': { const b = gpuBufs.get(en.buffer); return !!b && en.offset % alignU === 0 && en.size > 0 && en.offset + en.size <= b.size; }
        case 'storage': { const b = gpuBufs.get(en.buffer); const n = en.size & ~3; return !!b && en.offset % alignS === 0 && n > 0 && en.offset + n <= b.size; }
        case 'texture': {
          const [vd, sty] = texInfo(en); const t = texFor(en, sty);
          return !!t && viewOk(t, t === textures.get(en.image) ? en : flatEn(en, t), vd) && sampleOk(t.format, sty);
        }
        case 'storageTexture': {
          const t = textures.get(en.image); const [vd, fmt] = stoInfo(en);
          return !!t && t.format === fmt && (t.usage & GPUTextureUsage.STORAGE_BINDING) !== 0 && viewOk(t, en, vd);
        }
        case 'sampler': return true;
      }
      return false;
    };
    const ok = entries.length === wanted.length && entries.every(en => {
      const w = wanted.find(x => x.binding === en.binding);
      return !!w && (en.kind === 'missing' || en.kind === w.kind);
    });
    if (!ok) groupWhy = `set ${set} wants [${wanted.map(w => w.binding + ':' + w.kind).join(' ')}] but got [${entries.map(e => e.binding + ':' + e.kind).join(' ')}]`;
    const deps = entries.map(en => en.kind === 'uniform' || en.kind === 'storage' ? gpuBufs.get(en.buffer)
      : en.kind === 'texture' ? texFor(en, texInfo(en)[1]) : en.kind === 'storageTexture' ? textures.get(en.image) : null);
    let shared = sharedGroups.get(bgl);
    if (!shared) { shared = new Map(); sharedGroups.set(bgl, shared); }
    const hit = ok && shared.get(key);
    if (hit && hit.deps.length === deps.length && hit.deps.every((d, i) => d === deps[i])) { perBgl.set(key, hit.group); return hit.group; }
    let group = null;
    if (ok) {
      let swapped = 0;
      group = device.createBindGroup({ layout: bgl, entries: entries.map(en => {
        if (en.kind !== 'missing' && !valid(en)) {
          const t = en.image && textures.get(en.image);
          const why = en.kind === 'texture' ? `texture ${t ? t.format : 'missing'} read as ${texInfo(en)[1]}`
            : en.kind === 'storageTexture' ? `storage image ${t ? t.format : 'missing'} as ${stoInfo(en)[1]}` : `${en.kind} buffer`;
          const firstDepthUse = en.kind === 'texture' && t && (t.format.startsWith('depth') || needsCopy(t, en)); // its copy is ready from the next pass on
          if (!firstDepthUse && !reportedSwaps.has(why) && reportedSwaps.size < 12) { reportedSwaps.add(why); log(`placeholder used for a ${why}`); }
          en = { ...en, kind: 'missing' }; swapped++;
        }
        if (en.kind === 'missing') {
          const w = wanted.find(x => x.binding === en.binding) || { kind: 'texture' };
          return { binding: en.binding, resource: placeholder(w.kind, set, en.binding, lay) };
        }
        if (en.kind === 'uniform') return { binding: en.binding, resource: { buffer: gpuBufs.get(en.buffer), offset: en.offset,
          size: Math.min(en.size, device.limits.maxUniformBufferBindingSize) } };
        if (en.kind === 'storage') return { binding: en.binding, resource: { buffer: gpuBufs.get(en.buffer), offset: en.offset,
          size: Math.min(en.size & ~3, device.limits.maxStorageBufferBindingSize) } };
        if (en.kind === 'texture') {
          const [vd, sty] = texInfo(en); const t = texFor(en, sty);
          return { binding: en.binding, resource: makeView(t, t === textures.get(en.image) ? en : flatEn(en, t), vd) };
        }
        if (en.kind === 'storageTexture') return { binding: en.binding, resource: makeView(textures.get(en.image), { ...en, mips: 1 }, stoInfo(en)[0]) };
        // A comparison sampler in the layout needs a comparison sampler, and the other way round.
        const wantCmp = T.samplers && T.samplers[tk(en)] === 'comparison';
        const desc = { ...en.desc };
        if (wantCmp && !desc.compare) desc.compare = 'less';
        if (!wantCmp && desc.compare) delete desc.compare;
        return { binding: en.binding, resource: getSampler(desc) };
      }) });
    }
    perBgl.set(key, group);
    if (group) { if (shared.size > 4000) shared.clear(); shared.set(key, { deps, group }); }
    return group;
  };
  // The bind groups a layout needs from the given state, or null if one is missing or invalid.
  const resolveGroups = (lay, groups) => {
    const out = [];
    for (let i = 0; i < lay.bgls.length; i++) {
      if (lay.empty[i]) { out.push(null); continue; }
      const g = groups[i];
      if (!g) { groupWhy = `set ${i} was never bound`; return null; }
      const group = buildGroup(lay, i, g.entries);
      if (!group) return null;
      out.push(group);
    }
    return out;
  };
  // Can the current state draw without breaking the pass? Binds the pipeline's groups if so.
  const canDraw = indexed => {
    if (!pass || st.pipeId == null) return false;
    const pipe = pipes.get(st.pipeId), meta = pipeMeta.get(st.pipeId);
    const P = `pipeline ${st.pipeId}`;
    if (!pipe || !meta) { noteSkip(`${P} did not build`); return false; }
    if (meta.tkey !== passKey || meta.depthFormat !== passDepthFmt) {
      noteSkip(`${P} renders to ${meta.tkey} / ${meta.depthFormat}, the pass has ${passKey} / ${passDepthFmt}`); return false;
    }
    if (meta.vbSlots.some(i => !st.vbs[i])) { noteSkip(`${P} is missing vertex buffer slot(s) ${meta.vbSlots.filter(i => !st.vbs[i]).join(',')}`); return false; }
    if (indexed && !st.ib) { noteSkip(`${P} has no index buffer`); return false; }
    if (meta.lay) {
      groupWhy = '';
      const groups = resolveGroups(meta.lay, st.groups);
      if (!groups) { noteSkip(`${P}: ${groupWhy || 'a bind group could not be built'}`); return false; }
      groups.forEach((group, i) => {
        if (!group) return;
        const g = st.groups[i];
        if (g.boundPass !== pass || g.bound !== group) { pass.setBindGroup(i, group); g.boundPass = pass; g.bound = group; }
      });
    }
    return true;
  };
  // Geometry shader emulation (icd/src/gs.rs). Before a render pass starts, the vertex and
  // geometry stages of each of its geometry-shader draws run as two compute passes, with the
  // state that draw will have; the draw itself is then an indirect draw of what they produced.
  const gsResults = new Map(); // draw op -> { args, glue }
  const gsReadbacks = [];
  let gsUsed = 0;
  const opIndex = gsIds.size ? new Map(h.ops.map((o, i) => [o, i])) : null;
  const gsRun = (g, sh, o) => {
    const indexed = o.op === 'drawIndexed';
    const count = indexed ? o.indexCount : o.vertexCount, inst = o.instanceCount;
    if (!count || !inst) { gsNote('a draw with no vertices'); return; }
    if (g.vbSlots.some(sl => !sh.vbs[sl])) { gsNote(`a draw without its vertex buffers (needs slots ${g.vbSlots.join(',')})`); return; }
    if (indexed && !sh.ib) { gsNote('an indexed draw without an index buffer'); return; }
    const groups = resolveGroups(g.clay, sh.groups);
    if (!groups) { gsNote('a draw whose bind groups could not be built for the compute steps'); return; }
    const t = g.topo;
    const prims = t === 'point-list' ? count : t === 'line-list' ? count >> 1 : t === 'line-strip' ? count - 1
      : t === 'triangle-list' ? Math.floor(count / 3) : count - 2;
    if (prims <= 0) { gsNote(`a draw too small for one primitive (${count} vertices, ${t})`); return; }
    const maxB = Math.min(device.limits.maxStorageBufferBindingSize, device.limits.maxBufferSize, 256 * 1048576);
    const recBytes = count * inst * g.s * 16, threads = prims * inst * g.inv;
    const cap = Math.min(threads * g.outPer, Math.floor(maxB / (g.so * 16)));
    if (recBytes > maxB || cap <= 0) { gsNote(`a draw too big (${count} vertices x ${inst} instances)`); return; }
    if (!gsRec || gsRec.size < recBytes) {
      gsRec = device.createBuffer({ size: Math.min(maxB, Math.max(align(recBytes, 16), gsRec ? gsRec.size * 2 : 0, 65536)), usage: GPUBufferUsage.STORAGE });
    }
    let slot = gsPool[gsUsed];
    if (!slot) slot = gsPool[gsUsed] = {
      params: device.createBuffer({ size: 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      args: device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC }),
      out: null,
    };
    gsUsed++;
    const outBytes = cap * g.so * 16;
    if (!slot.out || slot.out.size < outBytes) {
      slot.out = device.createBuffer({ size: Math.min(maxB, Math.max(align(outBytes, 16), slot.out ? slot.out.size * 2 : 0)), usage: GPUBufferUsage.STORAGE });
    }
    const P = new Uint32Array(28);
    P[0] = count; P[1] = inst; P[2] = indexed ? o.firstIndex : o.firstVertex; P[3] = indexed ? (o.vertexOffset | 0) >>> 0 : 0;
    P[4] = o.firstInstance; P[5] = indexed ? (sh.ib.format === 'uint16' ? 2 : 4) : 0; P[6] = indexed ? sh.ib.offset : 0;
    P[7] = prims; P[8] = cap; P[9] = g.row;
    g.vbSlots.forEach((sl, k) => { if (k < 16) P[12 + k] = sh.vbs[sl].offset; });
    device.queue.writeBuffer(slot.params, 0, P);
    device.queue.writeBuffer(slot.args, 0, new Uint32Array([0, 1, 0, 0]));
    const glue = device.createBindGroup({ layout: g.clay.glue, entries: [
      { binding: 0, resource: { buffer: slot.params, size: 112 } },
      { binding: 1, resource: { buffer: gsRec } },
      { binding: 2, resource: { buffer: slot.out } },
      { binding: 3, resource: { buffer: slot.args } },
      { binding: 4, resource: { buffer: indexed ? sh.ib.buf : dummyStorage() } },
      ...g.vbSlots.map((sl, k) => ({ binding: 5 + k, resource: { buffer: sh.vbs[sl].buf } })),
    ] });
    const run = (pipe, n) => {
      const cp = enc.beginComputePass();
      cp.setPipeline(pipe);
      g.clay.bgls.forEach((_, i) => cp.setBindGroup(i, groups[i] || g.clay.empty[i]));
      cp.setBindGroup(g.group, glue);
      const wg = Math.ceil(n / 64);
      cp.dispatchWorkgroups(Math.min(wg, 65535), Math.ceil(wg / 65535));
      cp.end();
    };
    run(g.vsPipe, count * inst);
    run(g.gsPipe, threads);
    if (gsChecks < 0) {
      gsChecks++;
      const rb = device.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      enc.copyBufferToBuffer(slot.args, 0, rb, 0, 16);
      gsReadbacks.push({ rb, what: `${o.op} of ${count} vertices x ${inst} instances (${prims} ${t} primitives, ${g.inv} invocation(s), room for ${cap})` });
    }
    const glueFor = layer => device.createBindGroup({ layout: g.rlay.glue, entries: [{ binding: 0, resource: { buffer: slot.out } },
      ...(g.layered ? [{ binding: 1, resource: { buffer: layerUniform(layer) } }] : [])] });
    gsResults.set(o, { args: slot.args, glue: g.layered ? null : glueFor(0), glueFor });
  };
  // Walk the ops of the pass starting at h.ops[i] with a copy of the draw state.
  const gsPrepare = i => {
    const sh = { pipeId: st.pipeId, groups: st.groups.slice(), vbs: st.vbs.slice(), ib: st.ib };
    for (let k = i + 1; k < h.ops.length; k++) {
      const o = h.ops[k];
      if (o.op === 'endPass' || o.op === 'beginPass') break;
      switch (o.op) {
        case 'setPipeline': sh.pipeId = o.pipeline; break;
        case 'setBindGroup': if (!o.compute) sh.groups[o.set] = { entries: o.entries }; break;
        case 'setVertexBuffer': { const b = gpuBufs.get(o.buffer); sh.vbs[o.slot] = b && o.offset <= b.size ? { buf: b, offset: o.offset } : null; break; }
        case 'setIndexBuffer': { const b = gpuBufs.get(o.buffer); sh.ib = b && o.offset <= b.size ? { buf: b, offset: o.offset, format: o.format } : null; break; }
        case 'draw': case 'drawIndexed': {
          const g = gsOf.get(sh.pipeId);
          if (!g && gsIds.has(sh.pipeId)) gsNote('a draw whose compute steps are not ready (pipeline missing)');
          if (g) {
            try { gsRun(g, sh, o); } catch (e) {
              if (!reportedSwaps.has('gs:' + e.message)) { reportedSwaps.add('gs:' + e.message); log(`a geometry shader draw failed: ${e.message}`); }
            }
          }
          break;
        }
      }
    }
  };
  const gsDraw = op => {
    const r = gsResults.get(op);
    if (!r) { skipped++; return; }
    if (!canDraw(false)) {
      const pipe = pipes.get(st.pipeId), meta = pipeMeta.get(st.pipeId);
      gsNote(!pass ? 'a draw outside a pass' : !pipe ? 'a draw whose render pipeline failed to build' : !meta || meta.tkey !== passKey || meta.depthFormat !== passDepthFmt
        ? 'a draw whose targets do not match the pass' : 'a draw whose bind groups could not be built');
      skipped++; return;
    }
    const G = defPipes.get(st.pipeId).gs.group;
    if (!r.glue) {
      // The geometry shader picks the layer: draw once per layer of the targets, each time into
      // that layer alone, keeping only the primitives meant for it.
      const n = passLayers();
      for (let l = 0; l < n; l++) {
        if (l > 0 || passLayer !== 0) { pass.end(); openPass(curPassOp, l); if (!canDraw(false)) { skipped++; continue; } }
        pass.setBindGroup(G, r.glueFor(l));
        pass.drawIndirect(r.args, 0);
      }
      if (passLayer !== 0) { pass.end(); openPass(curPassOp, 0); }
      return;
    }
    pass.setBindGroup(G, r.glue);
    pass.drawIndirect(r.args, 0);
  };
  const colorView = (tex, mip, layer, format) => {
    const f = format && srgbTwin(tex.format).includes(format) ? { format } : {};
    return tex.dimension === '3d'
    ? { view: tex.createView({ dimension: '3d', baseMipLevel: mip, mipLevelCount: 1, ...f }), depthSlice: layer }
    : { view: tex.createView({ dimension: '2d', baseMipLevel: mip, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1, ...f }) };
  };

  const depthReadsOf = new Map(); // beginPass op -> depth image ids bound for its draws
  const swizzleReadsOf = new Map(); // beginPass op -> swizzled views bound for its draws (key -> entry)
  {
    let cur = null;
    for (const op of h.ops) {
      if (op.op === 'beginPass') cur = op;
      else if (op.op === 'endPass') cur = null;
      else if (cur && op.op === 'setBindGroup' && !op.compute) {
        for (const en of op.entries) if (en.kind === 'texture' && depthAsFloat.has(en.image)) {
          let s = depthReadsOf.get(cur); if (!s) depthReadsOf.set(cur, s = new Set()); s.add(en.image);
        }
        for (const en of op.entries) if (en.kind === 'texture' && (fixEn(en), needsCopy(textures.get(en.image), en))) {
          let s = swizzleReadsOf.get(cur); if (!s) swizzleReadsOf.set(cur, s = new Map()); s.set(swizzleKey(en), en);
        }
      }
    }
  }
  const refreshSwizzles = (groups, extra) => {
    const all = new Map(extra || []);
    for (const g of groups) if (g) for (const en of g.entries) if (en.kind === 'texture' && (fixEn(en), needsCopy(textures.get(en.image), en))) all.set(swizzleKey(en), en);
    for (const en of all.values()) refreshSwizzleCopy(enc, en, textures.get(en.image));
  };
  // Generations: what each op wrote (counted after the op ran).
  const touch = id => { const t = id != null && textures.get(id); if (t) texGen.set(t, ++genCounter); };
  const touchStorage = groups => { for (const g of groups) if (g) for (const en of g.entries) if (en.kind === 'storageTexture') touch(en.image); };
  const touchWrites = op => {
    switch (op.op) {
      case 'beginPass': for (const c of op.colors) if (c) touch(c.image); if (op.depth) touch(op.depth.image); break;
      case 'clearImage': case 'clearDepth': case 'copyBufferToImage': touch(op.image); break;
      case 'copyImage': case 'blit': touch(op.dst); break;
      case 'dispatch': case 'dispatchIndirect': touchStorage(cst.groups); break;
      case 'draw': case 'drawIndexed': case 'drawIndirect': case 'drawIndexedIndirect': touchStorage(st.groups); break;
    }
  };
  let prevOp = null;
  const depthIdsIn = (groups, into) => {
    for (const g of groups) if (g) for (const en of g.entries) if (en.kind === 'texture' && depthAsFloat.has(en.image)) into.add(en.image);
    return into;
  };

  // Begin the render pass of a beginPass op, every attachment at array layer +l (layered
  // geometry shader draws reopen the pass once per layer). Each layer is cleared once.
  let curPassOp = null, passCleared = new Set(), passLayer = 0;
  const passLayers = () => {
    let n = 1;
    if (curPassOp) for (const a of [...curPassOp.colors, curPassOp.depth]) if (a) n = Math.max(n, a.layers || 1);
    return Math.min(n, 2048);
  };
  const openPass = (op, l) => {
    const first = !passCleared.has(l);
    passCleared.add(l); passLayer = l;
    const colorAtts = [], fmts = [];
    let w = 0, hh = 0;
    for (const c of op.colors) {
      if (!c) { colorAtts.push(null); fmts.push(null); continue; }
      const tex = textures.get(c.image);
      if (!w) { w = mipDim(tex.width, c.mip); hh = mipDim(tex.height, c.mip); }
      const vf = c.format && srgbTwin(tex.format).includes(c.format) ? c.format : tex.format;
      colorAtts.push({ ...colorView(tex, c.mip, c.layer + Math.min(l, (c.layers || 1) - 1), vf), storeOp: 'store', loadOp: c.clear && first ? 'clear' : 'load',
        clearValue: c.clear ? { r: c.clear[0], g: c.clear[1], b: c.clear[2], a: c.clear[3] } : undefined });
      fmts.push(vf);
    }
    let depthAtt = null;
    if (op.depth) {
      const d = op.depth, tex = textures.get(d.image);
      if (!w) { w = mipDim(tex.width, d.mip); hh = mipDim(tex.height, d.mip); }
      depthAtt = { view: tex.createView({ dimension: '2d', baseMipLevel: d.mip, mipLevelCount: 1, baseArrayLayer: d.layer + Math.min(l, (d.layers || 1) - 1), arrayLayerCount: 1 }),
        depthStoreOp: 'store', depthLoadOp: d.clear != null && first ? 'clear' : 'load', depthClearValue: d.clear ?? 1 };
      if (hasStencil(tex.format)) Object.assign(depthAtt, { stencilStoreOp: 'store',
        stencilLoadOp: d.stencilClear != null && first ? 'clear' : 'load', stencilClearValue: d.stencilClear ?? 0 });
      passDepthFmt = tex.format;
    } else passDepthFmt = null;
    passW = w; passH = hh; passKey = JSON.stringify(fmts);
    pass = enc.beginRenderPass({ colorAttachments: colorAtts, ...(depthAtt ? { depthStencilAttachment: depthAtt } : {}) });
    applyAll();
  };
  for (const op of h.ops) {
    if (prevOp) touchWrites(prevOp);
    prevOp = op;
    try {
    switch (op.op) {
      case 'beginPass': {
        if (pass) { pass.end(); pass = null; }
        if (opIndex && gsOf.size) gsPrepare(opIndex.get(op));
        for (const id of depthIdsIn(st.groups, new Set(depthReadsOf.get(op) || []))) refreshDepthCopy(enc, id, textures.get(id));
        refreshSwizzles(st.groups, swizzleReadsOf.get(op));
        curPassOp = op; passCleared = new Set();
        openPass(op, 0);
        break;
      }
      case 'endPass': if (pass) pass.end(); pass = null; break;
      case 'setPipeline': st.pipeId = op.pipeline; applyPipeline(); break;
      case 'setComputePipeline': cst.pipeId = op.pipeline; break;
      case 'setViewport': st.vp = op; applyViewport(); break;
      case 'setScissor': st.sc = op; applyScissor(); break;
      case 'setStencilReference': st.sref = op.value; if (pass) pass.setStencilReference(op.value); break;
      case 'setBlendConstant': st.blend = op.color; if (pass) pass.setBlendConstant({ r: op.color[0], g: op.color[1], b: op.color[2], a: op.color[3] }); break;
      case 'setBindGroup':
        // Built at the next draw / dispatch, against that pipeline's layout (see canDraw).
        (op.compute ? cst : st).groups[op.set] = { entries: op.entries };
        break;
      case 'setVertexBuffer': {
        const buf = gpuBufs.get(op.buffer);
        st.vbs[op.slot] = buf && op.offset <= buf.size ? { buf, offset: op.offset } : null;
        if (pass && st.vbs[op.slot]) pass.setVertexBuffer(op.slot, buf, op.offset);
        break;
      }
      case 'setIndexBuffer': {
        const buf = gpuBufs.get(op.buffer);
        st.ib = buf && op.offset <= buf.size ? { buf, offset: op.offset, format: op.format } : null;
        if (pass && st.ib) pass.setIndexBuffer(buf, op.format, op.offset);
        break;
      }
      case 'drawIndexed':
        if (gsIds.has(st.pipeId)) { gsDraw(op); break; }
        if (canDraw(true)) pass.drawIndexed(op.indexCount, op.instanceCount, op.firstIndex, op.vertexOffset, op.firstInstance); else skipped++;
        break;
      case 'draw':
        if (gsIds.has(st.pipeId)) { gsDraw(op); break; }
        if (canDraw(false)) pass.draw(op.vertexCount, op.instanceCount, op.firstVertex, op.firstInstance); else skipped++;
        break;
      case 'drawIndirect': case 'drawIndexedIndirect': {
        if (gsIds.has(st.pipeId)) gsNote('an indirect draw (not supported yet)');
        const indexed = op.op === 'drawIndexedIndirect', buf = gpuBufs.get(op.buffer);
        if (!buf || gsIds.has(st.pipeId) || !canDraw(indexed)) { skipped++; break; }
        const size = indexed ? 20 : 16, stride = op.stride || size;
        for (let k = 0; k < Math.min(op.count, 65536); k++) {
          const off = op.offset + k * stride;
          if (off % 4 || off + size > buf.size) break;
          if (indexed) pass.drawIndexedIndirect(buf, off); else pass.drawIndirect(buf, off);
        }
        break;
      }
      case 'dispatch': case 'dispatchIndirect': {
        if (pass) { pass.end(); pass = null; }
        for (const id of depthIdsIn(cst.groups, new Set())) refreshDepthCopy(enc, id, textures.get(id));
        refreshSwizzles(cst.groups);
        const pipe = cpipes.get(cst.pipeId), meta = cmeta.get(cst.pipeId);
        if (!pipe || !meta) { skipped++; break; }
        const groups = meta.lay ? resolveGroups(meta.lay, cst.groups) : [];
        const buf = op.op === 'dispatchIndirect' ? gpuBufs.get(op.buffer) : null;
        const lim = device.limits.maxComputeWorkgroupsPerDimension;
        const bad = op.op === 'dispatch' ? (op.x > lim || op.y > lim || op.z > lim) : (!buf || op.offset % 4 || op.offset + 12 > buf.size);
        if (!groups || bad) { skipped++; break; }
        if (pass) { pass.end(); pass = null; }
        const cp = enc.beginComputePass();
        cp.setPipeline(pipe);
        if (meta.lay) meta.lay.bgls.forEach((_, i) => cp.setBindGroup(i, groups[i] || meta.lay.empty[i]));
        if (op.op === 'dispatch') cp.dispatchWorkgroups(op.x, op.y, op.z); else cp.dispatchWorkgroupsIndirect(buf, op.offset);
        cp.end();
        break;
      }
      case 'clearImage': {
        const tex = textures.get(op.image), c = op.color;
        if (tex.dimension === '1d') break;
        for (let m = op.baseMip; m < Math.min(op.baseMip + op.mips, tex.mipLevelCount); m++) {
          const n = tex.dimension === '3d' ? mipDim(tex.depthOrArrayLayers, m) : Math.min(op.layers, tex.depthOrArrayLayers - op.baseLayer);
          for (let l = 0; l < n; l++) {
            enc.beginRenderPass({ colorAttachments: [{ ...colorView(tex, m, tex.dimension === '3d' ? l : op.baseLayer + l),
              loadOp: 'clear', storeOp: 'store', clearValue: { r: c[0], g: c[1], b: c[2], a: c[3] } }] }).end();
          }
        }
        break;
      }
      case 'clearDepth': {
        const tex = textures.get(op.image);
        for (let m = op.baseMip; m < Math.min(op.baseMip + op.mips, tex.mipLevelCount); m++) {
          for (let l = op.baseLayer; l < Math.min(op.baseLayer + op.layers, tex.depthOrArrayLayers); l++) {
            enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: {
              view: tex.createView({ dimension: '2d', baseMipLevel: m, mipLevelCount: 1, baseArrayLayer: l, arrayLayerCount: 1 }),
              depthLoadOp: op.depth != null ? 'clear' : 'load', depthStoreOp: 'store', depthClearValue: op.depth ?? 1,
              ...(hasStencil(tex.format) ? { stencilLoadOp: op.stencil != null ? 'clear' : 'load', stencilStoreOp: 'store', stencilClearValue: op.stencil ?? 0 } : {}),
            } }).end();
          }
        }
        break;
      }
      case 'copyImage': {
        const s = textures.get(op.src), d = textures.get(op.dst);
        if (s && d && s.format !== d.format) { copyAcrossFormats(enc, s, d, op.regions, created); break; }
        if (!s || !d) break;
        const is3 = s.dimension === '3d';
        for (const r of op.regions) {
          if (r.srcMip >= s.mipLevelCount || r.dstMip >= d.mipLevelCount) continue;
          const sw = mipDim(s.width, r.srcMip), sh = mipDim(s.height, r.srcMip), dw = mipDim(d.width, r.dstMip), dh = mipDim(d.height, r.dstMip);
          const w = Math.min(r.width, sw - r.srcX, dw - r.dstX), hgt = Math.min(r.height, sh - r.srcY, dh - r.dstY);
          if (w <= 0 || hgt <= 0) continue;
          // Depth / stencil copies have to cover whole subresources.
          if (s.format.includes('depth') && (r.srcX || r.srcY || r.dstX || r.dstY || w !== sw || hgt !== sh || sw !== dw || sh !== dh)) continue;
          const depth = is3 ? Math.min(r.depth, s.depthOrArrayLayers - r.srcZ, d.depthOrArrayLayers - r.dstZ)
            : Math.min(r.layers, s.depthOrArrayLayers - r.srcLayer, d.depthOrArrayLayers - r.dstLayer);
          if (depth <= 0) continue;
          enc.copyTextureToTexture({ texture: s, mipLevel: r.srcMip, origin: { x: r.srcX, y: r.srcY, z: is3 ? r.srcZ : r.srcLayer } },
            { texture: d, mipLevel: r.dstMip, origin: { x: r.dstX, y: r.dstY, z: is3 ? r.dstZ : r.dstLayer } }, [w, hgt, depth]);
        }
        break;
      }
      case 'blit': {
        const s = textures.get(op.src), d = textures.get(op.dst);
        if (!s || !d) break;
        for (const r of op.regions) {
          const [[sx0, sy0], [sx1, sy1]] = r.src, [[dx0, dy0], [dx1, dy1]] = r.dst;
          const sw = mipDim(s.width, r.srcMip), sh = mipDim(s.height, r.srcMip), dw = mipDim(d.width, r.dstMip), dh = mipDim(d.height, r.dstMip);
          const layers = Math.max(1, Math.min(r.layers, s.depthOrArrayLayers - r.srcLayer, d.depthOrArrayLayers - r.dstLayer));
          if (sx1 === sx0 || sy1 === sy0 || dx1 === dx0 || dy1 === dy0) continue;
          // Same size, same format, not flipped: an exact copy.
          if (s.format === d.format && !s.format.includes('depth') && sx1 - sx0 === dx1 - dx0 && sy1 - sy0 === dy1 - dy0 && sx1 > sx0 && sy1 > sy0 &&
              sx1 <= sw && sy1 <= sh && dx1 <= dw && dy1 <= dh && r.srcMip < s.mipLevelCount && r.dstMip < d.mipLevelCount && s.dimension === '2d') {
            enc.copyTextureToTexture({ texture: s, mipLevel: r.srcMip, origin: { x: sx0, y: sy0, z: r.srcLayer } },
              { texture: d, mipLevel: r.dstMip, origin: { x: dx0, y: dy0, z: r.dstLayer } }, [sx1 - sx0, sy1 - sy0, layers]);
            continue;
          }
          if (s.dimension !== '2d' || d.dimension !== '2d' || r.srcMip >= s.mipLevelCount || r.dstMip >= d.mipLevelCount ||
              !sampleOk(s.format, 'float') || s.format.includes('depth') || !(d.usage & GPUTextureUsage.RENDER_ATTACHMENT)) { skipped++; continue; }
          const blit = await getBlit(d.format);
          if (!blit) { skipped++; continue; }
          // Source runs sx0 -> sx1 as the destination runs left to right (reversed offsets flip the image).
          const [u0, u1] = dx0 <= dx1 ? [sx0, sx1] : [sx1, sx0], [v0, v1] = dy0 <= dy1 ? [sy0, sy1] : [sy1, sy0];
          const vx = Math.max(0, Math.min(dx0, dx1)), vy = Math.max(0, Math.min(dy0, dy1));
          const vw = Math.min(Math.abs(dx1 - dx0), dw - vx), vh = Math.min(Math.abs(dy1 - dy0), dh - vy);
          if (vw <= 0 || vh <= 0) continue;
          const ub = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          created.push(ub);
          device.queue.writeBuffer(ub, 0, new Float32Array([u0 / sw, v0 / sh, (u1 - u0) / sw, (v1 - v0) / sh]));
          const smp = getSampler({ magFilter: op.linear ? 'linear' : 'nearest', minFilter: op.linear ? 'linear' : 'nearest' });
          for (let k = 0; k < layers; k++) {
            const sv = s.createView({ dimension: '2d', baseMipLevel: r.srcMip, mipLevelCount: 1, baseArrayLayer: r.srcLayer + k, arrayLayerCount: 1 });
            const bp = enc.beginRenderPass({ colorAttachments: [{ ...colorView(d, r.dstMip, r.dstLayer + k), loadOp: 'load', storeOp: 'store' }] });
            bp.setPipeline(blit.pipe);
            bp.setBindGroup(0, device.createBindGroup({ layout: blit.bgl, entries: [
              { binding: 0, resource: { buffer: ub } }, { binding: 1, resource: sv }, { binding: 2, resource: smp }] }));
            bp.setViewport(vx, vy, vw, vh, 0, 1);
            bp.setScissorRect(vx, vy, vw, vh);
            bp.draw(3);
            bp.end();
          }
        }
        break;
      }
      case 'copyBufferToImage': {
        // Rows must be padded to 256 bytes for a buffer-to-texture copy.
        const src = bufs[op.data], tex = textures.get(op.image);
        if (!src || !tex || op.mip >= tex.mipLevelCount) break;
        const is3 = tex.dimension === '3d';
        const mw = mipDim(tex.width, op.mip), mh = mipDim(tex.height, op.mip);
        const w = Math.min(op.width, mw - op.x), hgt = Math.min(op.height, mh - op.y);
        const slices = is3 ? Math.min(op.depth, mipDim(tex.depthOrArrayLayers, op.mip) - op.z) : Math.min(op.layers, tex.depthOrArrayLayers - op.layer);
        if (w <= 0 || hgt <= 0 || slices <= 0) break;
        const row = (op.rowLength || op.width) * op.bpp, slice = row * (op.imageHeight || op.height), bytesPerRow = align(w * op.bpp, 256);
        const stage = device.createBuffer({ size: Math.max(bytesPerRow * hgt * slices, 4), usage: GPUBufferUsage.COPY_SRC, mappedAtCreation: true });
        const dst = new Uint8Array(stage.getMappedRange());
        for (let s = 0; s < slices; s++) for (let y = 0; y < hgt; y++) {
          const from = op.offset + s * slice + y * row;
          dst.set(src.subarray(from, from + w * op.bpp), (s * hgt + y) * bytesPerRow);
        }
        stage.unmap(); created.push(stage);
        enc.copyBufferToTexture({ buffer: stage, bytesPerRow, rowsPerImage: hgt },
          { texture: tex, mipLevel: op.mip, origin: { x: op.x, y: op.y, z: is3 ? op.z : op.layer } }, [w, hgt, slices]);
        break;
      }
      case 'copyImageToBuffer': {
        const tex = textures.get(op.image);
        if (!tex || op.mip >= tex.mipLevelCount) break;
        const is3 = tex.dimension === '3d';
        const w = op.width, hgt = op.height, slices = is3 ? op.depth : op.layers;
        const bytesPerRow = align(w * op.bpp, 256);
        const buf = device.createBuffer({ size: Math.max(bytesPerRow * hgt * slices, 4), usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        created.push(buf);
        enc.copyTextureToBuffer({ texture: tex, mipLevel: op.mip, origin: { x: op.x, y: op.y, z: is3 ? op.z : op.layer } },
          { buffer: buf, bytesPerRow, rowsPerImage: hgt }, [w, hgt, slices]);
        readbacks.push({ name: op.target, buf, bytesPerRow, width: w, height: hgt, slices, bpp: op.bpp });
        break;
      }
      case 'copyBuffer': {
        const s = gpuBufs.get(op.src), d = gpuBufs.get(op.dst);
        if (!s || !d) break;
        for (const [so, dof, n] of op.regions) {
          if (so % 4 || dof % 4 || n % 4 || !n || so + n > s.size || dof + n > d.size) { skipped++; continue; }
          enc.copyBufferToBuffer(s, so, d, dof, n);
        }
        break;
      }
      case 'fillBuffer': {
        const b = gpuBufs.get(op.buffer);
        if (!b || op.offset % 4 || op.size % 4 || !op.size || op.offset + op.size > b.size) break;
        if (op.value === 0) { enc.clearBuffer(b, op.offset, op.size); break; }
        const pat = new Uint32Array(op.size / 4).fill(op.value);
        const stage = device.createBuffer({ size: op.size, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(stage, 0, pat);
        created.push(stage);
        enc.copyBufferToBuffer(stage, 0, b, op.offset, op.size);
        break;
      }
      case 'updateBuffer': {
        const b = gpuBufs.get(op.buffer), data = bufs[op.data];
        if (!b || !data || op.offset % 4 || data.byteLength % 4 || !data.byteLength || op.offset + data.byteLength > b.size) break;
        const stage = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(stage, 0, data.buffer, data.byteOffset, data.byteLength);
        created.push(stage);
        enc.copyBufferToBuffer(stage, 0, b, op.offset, data.byteLength);
        break;
      }
      default: throw new Error(`unknown render op ${op.op}`);
    }
    } catch (e) {
      // One broken step (an image that is gone, say) skips just that step, not the whole frame.
      skipped++;
      const why = `${op.op}: ${e.message || e}`;
      if (!reportedSwaps.has(why) && reportedSwaps.size < 24) { reportedSwaps.add(why); log(`skipped a step it could not do (${why})`); }
    }
  }
  if (prevOp) touchWrites(prevOp);
  if (pass) pass.end();
  if (skipped) stats.skippedDraws = (stats.skippedDraws || 0) + skipped;

  // Buffers the phone changed (storage writes, copies) go back so the laptop's copy stays the truth.
  const writebacks = [];
  for (const wb of h.writebacks || []) {
    const src = gpuBufs.get(wb.buffer);
    if (!src) continue;
    const stage = device.createBuffer({ size: src.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    created.push(stage);
    enc.copyBufferToBuffer(src, 0, stage, 0, src.size);
    writebacks.push({ name: wb.name, stage, len: bufLens.get(wb.buffer) });
  }

  let presentRb = null, presentGpu = null;
  if (h.present && h.present.codec === 'jpeg' && await checkGpuPresent()) {
    const pr = h.present;
    presentGpu = encodeGpuPresent(enc, textures.get(pr.image), pr.outWidth || pr.width, pr.outHeight || pr.height);
  }
  if (h.present && !presentGpu) {
    const pr = h.present, bytesPerRow = align(pr.width * 4, 256);
    const buf = device.createBuffer({ size: bytesPerRow * pr.height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    created.push(buf);
    enc.copyTextureToBuffer({ texture: textures.get(pr.image) }, { buffer: buf, bytesPerRow, rowsPerImage: pr.height }, [pr.width, pr.height]);
    presentRb = { buf, bytesPerRow };
  }

  const tSubmit = performance.now();
  device.queue.submit([enc.finish()]);
  for (const { rb, what } of gsReadbacks) {
    rb.mapAsync(GPUMapMode.READ).then(() => {
      const a = new Uint32Array(rb.getMappedRange().slice(0));
      log(`geometry shader: ${what} produced ${a[0]} vertices`);
      rb.destroy();
    }).catch(() => {});
  }
  // Popping takes this job's scope off the stack right away; the answer comes later. So the next
  // job may start now (everything touching shared state is done) instead of after a GPU round trip.
  const errP = device.popErrorScope();
  release();
  const err = await errP;
  if (err) { if (presentGpu) presentGpu.busy = false; created.forEach(o => o.destroy()); throw new Error('render failed: ' + err.message); }
  // Nothing comes back from this job, so don't wait for the GPU: WebGPU runs submissions in order.
  if (readbacks.length || writebacks.length || presentRb) await device.queue.onSubmittedWorkDone();
  const gpuMs = performance.now() - tSubmit;

  // Return tightly packed rows, the layout Vulkan apps expect by default.
  const out = {};
  for (const r of readbacks) {
    await r.buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(r.buf.getMappedRange());
    const row = r.width * r.bpp;
    const dst = new Uint8Array(row * r.height * r.slices);
    for (let s = 0; s < r.slices; s++) for (let y = 0; y < r.height; y++) {
      const from = (s * r.height + y) * r.bytesPerRow;
      dst.set(src.subarray(from, from + row), (s * r.height + y) * row);
    }
    r.buf.unmap();
    out[r.name] = dst;
  }
  for (const wb of writebacks) {
    await wb.stage.mapAsync(GPUMapMode.READ);
    out[wb.name] = new Uint8Array(wb.stage.getMappedRange().slice(0, wb.len));
    wb.stage.unmap();
  }
  const header = { gpuMs, skippedDraws: skipped, pipeMs, newPipelines: pipeJobs.length, queuedOnPhoneMs: h._recvAt ? t0 - h._recvAt : 0, ...(shaderErrors.length ? { shaderErrors } : {}),
    ...(pendingLog.length ? { phoneLog: pendingLog.splice(0) } : {}) };
  if (presentGpu) {
    const pr = h.present, t1 = performance.now();
    out.present = await finishGpuPresent(presentGpu, pr.quality);
    header.presentCodec = 'jpeg';
    header.encodeMs = performance.now() - t1;
    header.presentWidth = presentGpu.w; header.presentHeight = presentGpu.h;
    stats.frames = (stats.frames || 0) + 1;
  } else if (presentRb) {
    const pr = h.present;
    await presentRb.buf.mapAsync(GPUMapMode.READ);
    const src = new Uint8Array(presentRb.buf.getMappedRange());
    const row = pr.width * 4, tight = new Uint8Array(row * pr.height);
    for (let y = 0; y < pr.height; y++) tight.set(src.subarray(y * presentRb.bytesPerRow, y * presentRb.bytesPerRow + row), y * row);
    presentRb.buf.unmap();
    const t1 = performance.now();
    if (pr.codec === 'jpeg') {
      out.present = await jpegEncode(tight, pr.width, pr.height, pr.bgra, pr.quality);
      header.presentCodec = 'jpeg';
    } else {
      out.present = tight;
      header.presentCodec = pr.bgra ? 'bgra' : 'rgba';
    }
    header.encodeMs = performance.now() - t1;
    header.presentWidth = pr.width; header.presentHeight = pr.height;
    stats.frames = (stats.frames || 0) + 1;
  }
  created.forEach(o => o.destroy());
  header.phoneMs = performance.now() - t0;
  return { header, buffers: out };
}

async function handleJob(msg, release = () => {}) {
  const h = msg.header;
  try {
    let result;
    switch (h.type) {
      case 'ping': result = { header: {}, buffers: {} }; break;
      case 'echo': // bandwidth test: ignore the upload, send back h.returnBytes
        result = { header: { received: Object.values(msg.buffers).reduce((n, b) => n + b.byteLength, 0) },
          buffers: h.returnBytes ? { data: new Uint8Array(h.returnBytes) } : {} };
        break;
      case 'info': result = { header: { adapter: adapterInfo, codecs: codecSupport(), ua: navigator.userAgent, touch: navigator.maxTouchPoints || 0 }, buffers: {} }; break;
      case 'compute': result = await runCompute(h, msg.buffers); break;
      case 'encode': result = await runEncode(h, msg.buffers); break;
      case 'render': result = await runRender(h, msg.buffers, release); break;
      case 'transcode': result = await runTranscode(h, msg.buffers); break;
      default: throw new Error(`unknown job type "${h.type}"`);
    }
    stats.jobs++;
    if (typeof result.header.gpuMs === 'number') stats.lastGpuMs = result.header.gpuMs;
    return encodeMessage({ ...result.header, id: h.id, ok: true }, result.buffers);
  } catch (e) {
    stats.errors++;
    log(`job ${h.id} (${h.type}) failed: ${e.message}`);
    return encodeMessage({ id: h.id, ok: false, error: String(e.message || e) });
  }
}

// ------------------------------------------------------------------ video transcoding
//
// The laptop sends a video's compressed samples (H.264 / HEVC) in batches; this phone decodes them
// with its hardware decoder, resizes if asked, and re-encodes with its hardware encoder. One
// session lives across the batches of one video.

const transcodes = new Map(); // session id -> state
const sleep = ms => new Promise(r => setTimeout(r, ms));
const toU8 = x => x instanceof ArrayBuffer ? new Uint8Array(x.slice(0))
  : new Uint8Array(x.buffer.slice(x.byteOffset, x.byteOffset + x.byteLength));
const TRANSCODE_CODECS = {
  avc: ['avc1.640034', 'avc1.640033', 'avc1.640028', 'avc1.4D0028', 'avc1.42E01F'],
  hevc: ['hvc1.1.6.L153.B0', 'hvc1.1.6.L150.B0', 'hvc1.1.6.L123.B0', 'hev1.1.6.L153.B0'],
};

async function pickTranscodeEncoder(o) {
  const kind = o.codec === 'hevc' ? 'hevc' : 'avc';
  // Length-prefixed output (what MP4 files hold); raw Annex B as a fallback for H.264.
  const formats = kind === 'avc' ? ['avc', 'annexb'] : ['hevc'];
  for (const format of formats) {
    for (const codec of TRANSCODE_CODECS[kind]) {
      const config = { codec, width: o.width, height: o.height, bitrate: o.bitrate, framerate: o.fps,
        hardwareAcceleration: 'prefer-hardware', latencyMode: 'quality', [kind]: { format } };
      const r = await VideoEncoder.isConfigSupported(config).catch(() => null);
      if (r?.supported) return { config: r.config, annexb: format === 'annexb' };
    }
  }
  throw new Error(`this iPhone can't encode ${kind.toUpperCase()} at ${o.width}x${o.height}`);
}

// Annex B (start codes) -> length-prefixed NAL units; SPS/PPS are kept aside for the avcC box.
function annexbToAvc(d, s) {
  const nals = [];
  let i = 0, start = -1;
  while (i + 2 < d.length) {
    if (d[i] === 0 && d[i + 1] === 0 && (d[i + 2] === 1 || (d[i + 2] === 0 && d[i + 3] === 1))) {
      if (start >= 0) nals.push(d.subarray(start, i));
      i += d[i + 2] === 1 ? 3 : 4;
      start = i;
    } else i++;
  }
  if (start >= 0) nals.push(d.subarray(start));
  const parts = [];
  for (let n of nals) {
    while (n.length && n[n.length - 1] === 0) n = n.subarray(0, n.length - 1);
    if (!n.length) continue;
    const type = n[0] & 0x1f;
    if (type === 7) { s.sps ??= n.slice(); continue; }
    if (type === 8) { s.pps ??= n.slice(); continue; }
    if (type === 9) continue; // access unit delimiter
    parts.push(n);
  }
  if (!s.desc && s.sps && s.pps) {
    const c = new Uint8Array(11 + s.sps.length + s.pps.length);
    c.set([1, s.sps[1], s.sps[2], s.sps[3], 0xff, 0xe1, s.sps.length >> 8, s.sps.length & 255]);
    c.set(s.sps, 8);
    c.set([1, s.pps.length >> 8, s.pps.length & 255], 8 + s.sps.length);
    c.set(s.pps, 11 + s.sps.length);
    s.desc = c;
  }
  const out = new Uint8Array(parts.reduce((n, p) => n + 4 + p.length, 0));
  let o = 0;
  for (const p of parts) { new DataView(out.buffer).setUint32(o, p.length); out.set(p, o + 4); o += 4 + p.length; }
  return out;
}

async function startTranscode(h, desc) {
  if (!('VideoDecoder' in window) || !('VideoEncoder' in window)) throw new Error("this Safari has no WebCodecs video support");
  const dconf = { codec: h.in.codec, codedWidth: h.in.width, codedHeight: h.in.height, hardwareAcceleration: 'prefer-hardware',
    ...(desc ? { description: desc } : {}) };
  const ds = await VideoDecoder.isConfigSupported(dconf).catch(() => null);
  if (!ds?.supported) throw new Error(`this iPhone can't decode ${h.in.codec} at ${h.in.width}x${h.in.height}`);
  const enc = await pickTranscodeEncoder(h.out);
  const s = { out: [], desc: null, descSent: false, error: null, n: 0, annexb: enc.annexb, codec: enc.config.codec,
    keyEvery: Math.max(1, h.out.keyEvery | 0 || 60), w: h.out.width, h: h.out.height, canvas: null, ctx: null,
    lastUse: Date.now(), sps: null, pps: null };
  s.encoder = new VideoEncoder({
    output: (chunk, meta) => {
      let d = new Uint8Array(chunk.byteLength);
      chunk.copyTo(d);
      if (s.annexb) d = annexbToAvc(d, s);
      else if (meta?.decoderConfig?.description && !s.desc) s.desc = toU8(meta.decoderConfig.description);
      s.out.push({ d, key: chunk.type === 'key', ts: chunk.timestamp });
    },
    error: e => { s.error ??= e; },
  });
  s.decoder = new VideoDecoder({
    output: frame => {
      let f = frame;
      try {
        if (frame.displayWidth !== s.w || frame.displayHeight !== s.h) {
          if (!s.canvas) { s.canvas = new OffscreenCanvas(s.w, s.h); s.ctx = s.canvas.getContext('2d'); }
          s.ctx.drawImage(frame, 0, 0, s.w, s.h);
          f = new VideoFrame(s.canvas, { timestamp: frame.timestamp, ...(frame.duration ? { duration: frame.duration } : {}) });
          frame.close();
        }
        s.encoder.encode(f, { keyFrame: s.n % s.keyEvery === 0 });
        s.n++;
      } catch (e) { s.error ??= e; }
      try { f.close(); } catch {}
      try { if (f !== frame) frame.close(); } catch {}
    },
    error: e => { s.error ??= e; },
  });
  s.decoder.configure(dconf);
  s.encoder.configure(enc.config);
  log(`video: ${h.in.codec} ${h.in.width}x${h.in.height} -> ${enc.config.codec} ${s.w}x${s.h}`);
  return s;
}

function closeTranscode(s) {
  try { if (s.decoder.state !== 'closed') s.decoder.close(); } catch {}
  try { if (s.encoder.state !== 'closed') s.encoder.close(); } catch {}
}

async function runTranscode(h, bufs) {
  const t0 = performance.now();
  for (const [id, old] of transcodes) {
    if (Date.now() - old.lastUse > 300000) { closeTranscode(old); transcodes.delete(id); } // abandoned by the laptop
  }
  let s = transcodes.get(h.session);
  if (h.cancel) {
    if (s) { closeTranscode(s); transcodes.delete(h.session); }
    return { header: {}, buffers: {} };
  }
  if (!s) {
    if (!h.start) throw new Error('this video was interrupted on the phone (the page reloaded); start it again');
    s = await startTranscode(h, bufs.desc?.byteLength ? bufs.desc.slice() : null);
    transcodes.set(h.session, s);
  }
  s.lastUse = Date.now();
  const data = bufs.samples || new Uint8Array(0);
  let off = 0;
  try {
    for (const m of h.samples || []) {
      if (s.error) break;
      s.decoder.decode(new EncodedVideoChunk({ type: m.key ? 'key' : 'delta', timestamp: m.ts, duration: m.dur,
        data: data.subarray(off, off + m.size) }));
      off += m.size;
      while (!s.error && (s.decoder.decodeQueueSize > 6 || s.encoder.encodeQueueSize > 6)) await sleep(1);
    }
    if (h.final) {
      if (!s.error) await s.decoder.flush();
      if (!s.error) await s.encoder.flush();
    } else {
      // Send back everything encoded so far; frames the decoder still holds come out next batch.
      while (!s.error && s.decoder.decodeQueueSize > 0) await sleep(1);
      await sleep(0);
      if (!s.error) await s.encoder.flush();
    }
  } catch (e) { s.error ??= e; }
  if (s.error) {
    const e = s.error;
    closeTranscode(s); transcodes.delete(h.session);
    throw new Error('video: ' + (e.message || e));
  }
  const chunks = s.out.splice(0);
  const stream = new Uint8Array(chunks.reduce((n, c) => n + c.d.byteLength, 0));
  let p = 0;
  for (const c of chunks) { stream.set(c.d, p); p += c.d.byteLength; }
  const ms = performance.now() - t0;
  const header = { gpuMs: ms, phoneMs: ms, frames: s.n, codec: s.codec,
    chunks: chunks.map(c => ({ size: c.d.byteLength, key: c.key, ts: c.ts })) };
  const buffers = { stream };
  if (s.desc && !s.descSent) { buffers.desc = s.desc; s.descSent = true; }
  if (h.final) { closeTranscode(s); transcodes.delete(h.session); }
  return { header, buffers };
}

// ------------------------------------------------------------------ AI chat (WebLLM on this phone's GPU)
//
// Two steps, so a big model never has to start over:
//  1. download: the weights go into Safari's storage one shard at a time (the same Cache API
//     entries WebLLM reads), and a shard already there is skipped. A disconnect, a reload or a
//     crash keeps every finished shard.
//  2. load: WebLLM puts the stored weights on the GPU. If Safari kills the page while doing that
//     (the model needs more memory than Safari allows a tab), the next start of this page notices
//     the unfinished load and reports the model as too big instead of trying again forever.
// Models: WebLLM's own list, plus imported ones the laptop sends as a ModelRecord (a link to a
// Hugging Face MLC model, or a folder on the laptop served at /models/<id>/).

const WEBLLM_URLS = ['https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.89/+esm', 'https://esm.sh/@mlc-ai/web-llm@0.2.89'];
const DEFAULT_AI_MODEL = 'Llama-3.2-1B-Instruct-q4f16_1-MLC';
const LOADING_KEY = 'phonegpu-ai-loading';
let webllm = null, engine = null, engineModel = null, aiQueue = Promise.resolve(), aiCurrent = null, aiAbort = null;
let aiState = { model: null, loading: false, downloading: false, progress: 0, text: '', error: null, crashed: null };
const customRecords = new Map(); // model id -> record (imported models the laptop told us about)

// A load that never finished: Safari killed this page while it put that model on the GPU.
try {
  const died = localStorage.getItem(LOADING_KEY);
  if (died) { localStorage.removeItem(LOADING_KEY); aiState.crashed = died; }
} catch {}
// Ask Safari not to clear downloaded models when storage gets tight.
try { navigator.storage?.persist?.(); } catch {}

function sendAiState(patch) {
  aiState = { ...aiState, ...patch };
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: 'aiState', state: aiState }));
}

async function aiEngineModule() {
  for (const url of WEBLLM_URLS) {
    if (webllm) break;
    try { webllm = await import(url); } catch (e) { log(`could not load the AI engine from ${new URL(url).host}: ${e.message}`); }
  }
  if (!webllm) throw new Error('could not download the AI engine; does the phone have internet?');
  return webllm;
}

// Imported records may point at this page's own server (/models/...): make their links absolute.
function absRecord(r) {
  if (!r) return null;
  const abs = u => (u && u.startsWith('/') ? location.origin + u : u);
  return { ...r, model: abs(r.model), model_lib: abs(r.model_lib) };
}
function remember(m) { if (m.record) customRecords.set(m.record.model_id, absRecord(m.record)); }
function appConfig() {
  const prebuilt = webllm.prebuiltAppConfig;
  const own = [...customRecords.values()];
  const ids = new Set(own.map(r => r.model_id));
  return { ...prebuilt, model_list: [...prebuilt.model_list.filter(r => !ids.has(r.model_id)), ...own] };
}
function recordOf(model) {
  const r = appConfig().model_list.find(x => x.model_id === model);
  if (!r) throw new Error(`the model ${model} is not in WebLLM's list; import it with its link first`);
  return r;
}

// Where WebLLM fetches a model's files from: a Hugging Face repo means its main branch.
function weightsBase(rec) {
  let u = rec.model;
  if (/^https:\/\/huggingface\.co\/[^/]+\/[^/]+\/?$/.test(u)) u = u.replace(/\/?$/, '/resolve/main/');
  return u.endsWith('/') ? u : u + '/';
}
const aiMb = b => b >= 1e9 ? (b / 1e9).toFixed(2) + ' GB' : Math.round(b / 1e6) + ' MB';

// Step 1: every weight shard into Safari's storage, resuming where an earlier attempt stopped.
async function aiDownload(model, onProgress) {
  await aiEngineModule();
  const rec = recordOf(model);
  if (await webllm.hasModelInCache(model, appConfig()).catch(() => false)) return;
  const base = weightsBase(rec);
  sendAiState({ downloading: true, loading: false, progress: 0, text: 'Checking what is already on the phone…', error: null });
  let index = null, indexUrl = null;
  for (const name of ['ndarray-cache.json', 'tensor-cache.json']) {
    const u = new URL(name, base).href;
    const r = await fetch(u).catch(() => null);
    if (r && r.ok) { index = await r.json(); indexUrl = u; break; }
  }
  if (!index) throw new Error(`could not read the model's file list at ${base} (is the link right, and does the phone have internet?)`);
  const cache = await caches.open('webllm/model');
  if (!(await cache.match(indexUrl))) await cache.put(indexUrl, new Response(JSON.stringify(index), { headers: { 'Content-Type': 'application/json' } }));
  const shards = index.records || [];
  const total = shards.reduce((s, x) => s + (x.nbytes || 0), 0) || 1;
  let done = 0;
  const have = [];
  for (const s of shards) { const u = new URL(s.dataPath, base).href; have.push(!!(await cache.match(u))); }
  const missing = shards.reduce((n, s, i) => n + (have[i] ? 0 : s.nbytes || 0), 0);
  try {
    const est = await navigator.storage?.estimate?.();
    if (est && est.quota && est.quota - est.usage < missing * 1.05)
      throw new Error(`not enough space on the phone for this model: it needs ${aiMb(missing)} more, Safari allows ${aiMb(est.quota - est.usage)}`);
  } catch (e) { if (/not enough space/.test(e.message)) throw e; }
  const report = (text) => { const p = done / total; onProgress({ progress: p, text }); sendAiState({ progress: p, text }); };
  aiAbort = new AbortController();
  for (let i = 0; i < shards.length; i++) {
    const s = shards[i], url = new URL(s.dataPath, base).href;
    if (have[i]) { done += s.nbytes || 0; continue; }
    for (let attempt = 1; ; attempt++) {
      try {
        const r = await fetch(url, { signal: aiAbort.signal });
        if (!r.ok) throw new Error(`HTTP ${r.status}`);
        const reader = r.body.getReader(), parts = [];
        let got = 0;
        for (;;) {
          const { done: end, value } = await reader.read();
          if (end) break;
          parts.push(value); got += value.byteLength;
          report(`Downloading to the phone: ${aiMb(done + got)} of ${aiMb(total)} (part ${i + 1} of ${shards.length})`);
        }
        await cache.put(url, new Response(new Blob(parts), { headers: { 'Content-Type': r.headers.get('Content-Type') || 'application/octet-stream' } }));
        done += s.nbytes || got;
        break;
      } catch (e) {
        if (aiAbort.signal.aborted) throw new Error('download stopped');
        if (attempt >= 4) throw new Error(`download failed at part ${i + 1} of ${shards.length}: ${e.message}`);
        report(`Connection hiccup, retrying part ${i + 1}…`);
        await new Promise(r => setTimeout(r, 1500 * attempt));
      }
    }
  }
  aiAbort = null;
  const ok = await webllm.hasModelInCache(model, appConfig()).catch(() => null);
  log(`AI: ${model} downloaded (${aiMb(total)})${ok === false ? '; WebLLM will fetch a few small files itself' : ''}`);
  sendAiState({ downloading: false, progress: 1, text: 'Downloaded' });
}

// Step 2: put the model on the GPU.
async function aiEnsure(model, onProgress) {
  if (engine && engineModel === model) return;
  sendAiState({ loading: true, progress: 0, text: 'Getting the AI engine…', error: null });
  await aiEngineModule();
  await aiDownload(model, onProgress);
  if (engine) {
    await engine.unload().catch(() => {});
    engine = null; engineModel = null;
    sendAiState({ model: null });
  }
  sendAiState({ loading: true, downloading: false, progress: 0, text: 'Putting the model on the GPU…', crashed: null });
  try { localStorage.setItem(LOADING_KEY, model); } catch {}
  try {
    engine = await webllm.CreateMLCEngine(model, {
      appConfig: appConfig(),
      initProgressCallback: r => { onProgress(r); sendAiState({ progress: r.progress, text: r.text }); },
    });
  } finally {
    try { localStorage.removeItem(LOADING_KEY); } catch {}
  }
  engineModel = model;
  sendAiState({ model, loading: false, progress: 1, text: 'Ready' });
  log(`AI model ready: ${model}`);
}

async function aiCatalog(check) {
  await aiEngineModule();
  const cfg = appConfig();
  const cached = {};
  for (const id of check || []) cached[id] = await webllm.hasModelInCache(id, cfg).catch(() => false);
  const models = cfg.model_list
    .filter(r => !/embed|snowflake|-vision/i.test(r.model_id) && (r.model_type == null || r.model_type === 0))
    .map(r => ({ id: r.model_id, vramMB: r.vram_required_MB || null, lowResource: !!r.low_resource_required, needs: r.required_features || [], lib: r.model_lib }));
  return { models, cached };
}

function onAi(sock, m) {
  const reply = o => { if (sock.readyState === WebSocket.OPEN) sock.send(JSON.stringify({ type: 'ai', id: m.id, ...o })); };
  if (m.type === 'aiStop') {
    if (aiCurrent === m.target) engine?.interruptGenerate();
    if (aiAbort && (m.target == null || aiCurrent === m.target)) aiAbort.abort();
    return;
  }
  remember(m);
  for (const r of m.records || []) customRecords.set(r.model_id, absRecord(r));
  aiQueue = aiQueue.then(async () => {
    const progress = r => reply({ kind: 'progress', progress: r.progress, text: r.text });
    aiCurrent = m.id;
    try {
      if (m.type === 'aiUnload') {
        if (engine) await engine.unload();
        engine = null; engineModel = null;
        sendAiState({ model: null, loading: false, downloading: false, progress: 0, text: '' });
        reply({ kind: 'done' });
        return;
      }
      if (m.type === 'aiCatalog') { reply({ kind: 'done', ...(await aiCatalog(m.check)) }); return; }
      if (m.type === 'aiDelete') {
        await aiEngineModule();
        if (engineModel === m.model) { await engine.unload().catch(() => {}); engine = null; engineModel = null; sendAiState({ model: null }); }
        await webllm.deleteModelAllInfoInCache(m.model, appConfig());
        log(`AI: removed ${m.model} from the phone`);
        reply({ kind: 'done' });
        return;
      }
      if (m.type === 'aiDownload') {
        await aiEngineModule();
        await aiDownload(m.model, progress);
        reply({ kind: 'done', model: m.model });
        return;
      }
      await aiEnsure(m.model || engineModel || DEFAULT_AI_MODEL, progress);
      if (m.type === 'aiLoad') { reply({ kind: 'done', model: engineModel }); return; }
      const t0 = performance.now();
      const stream = await engine.chat.completions.create({
        messages: m.messages, stream: true, stream_options: { include_usage: true },
        temperature: m.temperature ?? 0.7, max_tokens: m.max_tokens ?? 1024,
        ...(m.stop ? { stop: m.stop } : {}),
      });
      let text = '', usage = null, finish = 'stop';
      for await (const chunk of stream) {
        const c = chunk.choices?.[0];
        if (c?.delta?.content) { text += c.delta.content; reply({ kind: 'delta', text: c.delta.content }); }
        if (c?.finish_reason) finish = c.finish_reason;
        if (chunk.usage) usage = chunk.usage;
      }
      stats.lastGpuMs = performance.now() - t0;
      reply({ kind: 'done', text, usage, finish, model: engineModel });
    } catch (e) {
      const msg = String(e?.message || e);
      sendAiState({ loading: false, downloading: false, error: msg });
      log('AI: ' + msg);
      reply({ kind: 'error', error: msg });
    } finally {
      aiCurrent = null; aiAbort = null;
    }
  });
}

// ------------------------------------------------------------------ connection

function canInflate() {
  try { new DecompressionStream('deflate-raw'); return true; } catch { return false; }
}
async function inflate(u8) {
  const size = new DataView(u8.buffer, u8.byteOffset, u8.byteLength).getUint32(4, true);
  const stream = new Blob([u8.subarray(8)]).stream().pipeThrough(new DecompressionStream('deflate-raw'));
  const out = new Uint8Array(size);
  let off = 0;
  const reader = stream.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    out.set(value, off); off += value.byteLength;
  }
  if (off !== size) throw new Error(`unpacked ${off} of ${size} bytes`);
  return out;
}

function wsUrl() {
  return (location.protocol === 'https:' ? 'wss://' : 'ws://') + location.host + '/ws';
}

function connect() {
  if (!running) return;
  setState('Connecting to laptop…', 'warn');
  const sock = new WebSocket(wsUrl());
  sock.binaryType = 'arraybuffer';
  ws = sock;
  const reasm = new Reassembler();

  sock.onopen = () => {
    backoff = 500;
    sock.send(JSON.stringify({ type: 'hello', info: { adapter: adapterInfo, codecs: codecSupport(), ua: navigator.userAgent, touch: navigator.maxTouchPoints || 0, inflate: canInflate() } }));
  };
  sock.onmessage = ev => {
    if (typeof ev.data === 'string') {
      const m = JSON.parse(ev.data);
      if (m.type === 'ping') sock.send(JSON.stringify({ type: 'pong', t: m.t }));
      else if (/^(aiLoad|aiDownload|aiCatalog|aiDelete|chat|aiStop|aiUnload)$/.test(m.type)) onAi(sock, m);
      else if (m.type === 'welcome') {
        // The laptop has newer page code than this tab is running: reload and carry on.
        const seen = sessionStorage.getItem('phonegpu-build');
        if (m.build && seen && seen !== m.build) {
          sessionStorage.setItem('phonegpu-build', m.build);
          setState('Laptop was updated, reloading…', 'warn');
          const u = new URL(location.href); u.searchParams.set('autostart', '1');
          location.replace(u);
          return;
        }
        if (m.build) sessionStorage.setItem('phonegpu-build', m.build);
        setState(`Connected · worker ${m.id}`, 'ok'); log(`connected as worker ${m.id} (page ${m.build || '?'})`);
        sendAiState({});
      }
      return;
    }
    stats.rx += ev.data.byteLength;
    const whole = reasm.push(ev.data);
    if (!whole) return; // more pieces to come
    // Unpacking starts right away; jobs still start strictly in arrival order (the chain moves on
    // when a job calls release(), right after its GPU submit), and their read-back and encoding
    // then overlap with the next job.
    const recvAt = performance.now();
    const msgP = (isDeflated(whole) ? inflate(whole) : Promise.resolve(whole)).then(decodeMessage).then(unpackBuffers)
      .then(m => { if (m.header) m.header._recvAt = recvAt; return m; });
    msgP.catch(e => log('bad message: ' + e.message));
    chain = chain.then(() => msgP).then(msg => new Promise(release => {
      handleJob(msg, release).then(reply => {
        if (sock.readyState === WebSocket.OPEN) {
          for (const part of chunkMessage(reply)) sock.send(part);
          stats.tx += reply.byteLength;
        }
        renderStats();
      }).finally(release);
    }), () => {});
  };
  sock.onclose = () => {
    if (ws !== sock) return;
    ws = null;
    if (!running) return;
    setState(`Disconnected, retrying in ${(backoff / 1000).toFixed(1)}s`, 'bad');
    setTimeout(connect, backoff);
    backoff = Math.min(backoff * 2, 8000);
  };
  sock.onerror = () => {};
}

async function keepAwake() {
  try {
    if ('wakeLock' in navigator && document.visibilityState === 'visible') {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => { wakeLock = null; });
    }
  } catch (e) { log('could not keep the screen on: ' + e.message); }
}

document.addEventListener('visibilitychange', () => {
  if (!running) return;
  if (document.visibilityState === 'visible') {
    note('');
    keepAwake();
    if (!ws) connect();
  } else {
    note('Safari was in the background, so the laptop could not use the GPU. Keep this page open.');
  }
});

function fail(e) {
  setState('Error', 'bad');
  note(e.message || String(e));
  log(e.message || String(e));
  ui.start.disabled = false;
  running = false;
}

ui.start.addEventListener('click', async () => {
  ui.start.disabled = true;
  setState('Starting GPU…', 'warn');
  try {
    await initGPU();
    running = true;
    ui.start.textContent = 'Running';
    await keepAwake();
    connect();
  } catch (e) { fail(e); }
});

setInterval(() => {
  renderStats();
  if (ws?.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: 'stats', stats: { ...stats, uptimeSec: Math.round((Date.now() - stats.startedAt) / 1000), wakeLock: !!wakeLock } }));
  }
}, 2000);

// Auto-start when opened with ?autostart (handy for desktop testing).
if (new URLSearchParams(location.search).has('autostart')) ui.start.click();
