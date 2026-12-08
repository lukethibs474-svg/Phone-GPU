// Video re-encoding on the iPhone.
//
// The laptop reads an MP4/MOV file and sends its still-compressed video samples (H.264 / HEVC)
// to the phone in batches. The phone decodes them with its hardware decoder, resizes if asked,
// and re-encodes them with its hardware encoder (web/worker.js, runTranscode). The laptop writes
// the returned samples into a new MP4 and copies the audio track over unchanged.
//
// Only compressed video crosses the link in both directions, so this works even on Wi-Fi.

import { open, unlink } from 'node:fs/promises';
import { resolve as resolvePath } from 'node:path';

// ================================================================ reading MP4 / MOV

function* boxes(buf, start = 0, end = buf.length) {
  let p = start;
  while (p + 8 <= end) {
    let size = buf.readUInt32BE(p);
    const type = buf.toString('latin1', p + 4, p + 8);
    let head = 8;
    if (size === 1) { size = Number(buf.readBigUInt64BE(p + 8)); head = 16; }
    else if (size === 0) size = end - p;
    if (size < head || p + size > end) break;
    yield { type, start: p, body: p + head, end: p + size };
    p += size;
  }
}
function child(buf, b, type) {
  if (!b) return null;
  for (const c of boxes(buf, b.body, b.end)) if (c.type === type) return c;
  return null;
}

/** Top-level boxes of a file of any size (only their headers are read). */
async function topLevel(fh, size) {
  const found = {};
  const h = Buffer.alloc(16);
  let p = 0;
  while (p + 8 <= size) {
    await fh.read(h, 0, 16, p);
    let len = h.readUInt32BE(0);
    const type = h.toString('latin1', 4, 8);
    if (len === 1) len = Number(h.readBigUInt64BE(8));
    else if (len === 0) len = size - p;
    if (len < 8) break;
    (found[type] ??= []).push({ start: p, len });
    p += len;
  }
  return found;
}

const hex2 = n => n.toString(16).padStart(2, '0');

function hevcCodecString(prefix, d) {
  const space = d[1] >> 6, tier = (d[1] >> 5) & 1, profile = d[1] & 31;
  let compat = d.readUInt32BE(2), rev = 0;
  for (let i = 0; i < 32; i++) { rev = (rev << 1) | (compat & 1); compat >>>= 1; }
  const cons = [...d.subarray(6, 12)];
  while (cons.length && cons[cons.length - 1] === 0) cons.pop();
  return `${prefix}.${['', 'A', 'B', 'C'][space]}${profile}.${(rev >>> 0).toString(16)}.${tier ? 'H' : 'L'}${d[12]}` +
    cons.map(b => '.' + b.toString(16)).join('');
}

function pairs(buf, box, signed = false) {
  if (!box) return null;
  const n = buf.readUInt32BE(box.body + 4), out = new Array(n);
  for (let i = 0; i < n; i++) {
    const o = box.body + 8 + i * 8;
    out[i] = [buf.readUInt32BE(o), signed ? buf.readInt32BE(o + 4) : buf.readUInt32BE(o + 4)];
  }
  return out;
}

function sampleSizes(buf, stsz, stz2) {
  if (stsz) {
    const fixed = buf.readUInt32BE(stsz.body + 4), n = buf.readUInt32BE(stsz.body + 8);
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = fixed || buf.readUInt32BE(stsz.body + 12 + i * 4);
    return out;
  }
  if (stz2) {
    const bits = buf[stz2.body + 7], n = buf.readUInt32BE(stz2.body + 8), at = stz2.body + 12;
    const out = new Array(n);
    for (let i = 0; i < n; i++) {
      out[i] = bits === 16 ? buf.readUInt16BE(at + i * 2) : bits === 8 ? buf[at + i] : (buf[at + (i >> 1)] >> (i & 1 ? 0 : 4)) & 15;
    }
    return out;
  }
  throw new Error('the file has no sample size table');
}

function chunkOffsets(buf, stco, co64) {
  const b = stco || co64;
  if (!b) throw new Error('the file has no chunk offset table');
  const n = buf.readUInt32BE(b.body + 4), out = new Array(n);
  for (let i = 0; i < n; i++) out[i] = stco ? buf.readUInt32BE(b.body + 8 + i * 4) : Number(buf.readBigUInt64BE(b.body + 8 + i * 8));
  return out;
}

function parseTrack(buf, trak, kind) {
  const tkhd = child(buf, trak, 'tkhd');
  const tb = tkhd.body + 4 + (buf[tkhd.body] === 1 ? 32 : 20) + 16; // -> matrix
  const matrix = Buffer.from(buf.subarray(tb, tb + 36));
  const mdia = child(buf, trak, 'mdia');
  const mdhd = child(buf, mdia, 'mdhd');
  const v1 = buf[mdhd.body] === 1;
  const timescale = buf.readUInt32BE(mdhd.body + (v1 ? 20 : 12));
  const language = buf.readUInt16BE(mdhd.body + (v1 ? 32 : 20));
  const stbl = child(buf, child(buf, mdia, 'minf'), 'stbl');
  if (!stbl) throw new Error('a track has no sample table');
  const get = t => child(buf, stbl, t);

  const sizes = sampleSizes(buf, get('stsz'), get('stz2'));
  const offsets = chunkOffsets(buf, get('stco'), get('co64'));
  const stsc = (() => {
    const b = get('stsc'), n = buf.readUInt32BE(b.body + 4), out = [];
    for (let i = 0; i < n; i++) out.push([buf.readUInt32BE(b.body + 8 + i * 12), buf.readUInt32BE(b.body + 12 + i * 12)]);
    return out;
  })();
  const n = sizes.length;
  const samples = new Array(n);
  let s = 0;
  for (let i = 0; i < stsc.length && s < n; i++) {
    const [first, per] = stsc[i];
    const lastChunk = i + 1 < stsc.length ? stsc[i + 1][0] - 1 : offsets.length;
    for (let c = first - 1; c < lastChunk && s < n; c++) {
      let off = offsets[c];
      for (let k = 0; k < per && s < n; k++) { samples[s] = { offset: off, size: sizes[s] }; off += sizes[s]; s++; }
    }
  }
  if (s < n) throw new Error('the sample table is damaged');

  const stts = pairs(buf, get('stts')) || [];
  let t = 0, i = 0;
  for (const [count, delta] of stts) for (let k = 0; k < count && i < n; k++, i++) { samples[i].dts = t; samples[i].dur = delta; t += delta; }
  for (; i < n; i++) { samples[i].dts = t; samples[i].dur = 0; }
  const cttsBox = get('ctts');
  const ctts = pairs(buf, cttsBox, cttsBox && buf[cttsBox.body] === 1);
  i = 0;
  if (ctts) for (const [count, off] of ctts) for (let k = 0; k < count && i < n; k++, i++) samples[i].cts = samples[i].dts + off;
  for (; i < n; i++) samples[i].cts = samples[i].dts;
  const stssBox = get('stss');
  if (stssBox) {
    for (const x of samples) x.key = false;
    const m = buf.readUInt32BE(stssBox.body + 4);
    for (let k = 0; k < m; k++) { const idx = buf.readUInt32BE(stssBox.body + 8 + k * 4) - 1; if (samples[idx]) samples[idx].key = true; }
  } else for (const x of samples) x.key = true;

  const stsd = get('stsd');
  const track = { kind, timescale, language, matrix, samples, duration: t, stts,
    stsdRaw: Buffer.from(buf.subarray(stsd.start, stsd.end)) };
  const edts = child(buf, trak, 'edts');
  track.edtsRaw = edts ? Buffer.from(buf.subarray(edts.start, edts.end)) : null;

  if (kind === 'vide') {
    const entry = [...boxes(buf, stsd.body + 8, stsd.end)][0];
    if (!entry) throw new Error('the video track has no codec description');
    track.width = buf.readUInt16BE(entry.body + 24);
    track.height = buf.readUInt16BE(entry.body + 26);
    const kids = [...boxes(buf, entry.body + 78, entry.end)];
    const avcC = kids.find(k => k.type === 'avcC'), hvcC = kids.find(k => k.type === 'hvcC');
    if ((entry.type === 'avc1' || entry.type === 'avc3') && avcC) {
      const d = buf.subarray(avcC.body, avcC.end);
      track.family = 'avc';
      track.codec = `avc1.${hex2(d[1])}${hex2(d[2])}${hex2(d[3])}`;
      track.description = Buffer.from(d);
    } else if ((entry.type === 'hvc1' || entry.type === 'hev1') && hvcC) {
      const d = buf.subarray(hvcC.body, hvcC.end);
      track.family = 'hevc';
      track.codec = hevcCodecString(entry.type, d);
      track.description = Buffer.from(d);
    } else {
      throw new Error(`the video is "${entry.type.trim()}"; only H.264 and HEVC videos can be converted`);
    }
  }
  return track;
}

/** Read an MP4/MOV file's tracks. Returns { movieTimescale, video, audio|null, summary }. */
export async function probeVideo(file) {
  const fh = await open(file, 'r');
  try {
    const { size } = await fh.stat();
    const top = await topLevel(fh, size);
    if (top.moof) throw new Error('this MP4 was recorded as a stream (fragmented); remux it to a normal MP4 first');
    if (!top.moov) throw new Error('this is not an MP4/MOV video (no movie header found)');
    const m = top.moov[0];
    const buf = Buffer.alloc(m.len);
    await fh.read(buf, 0, m.len, m.start);
    const moov = [...boxes(buf)][0];
    const mvhd = child(buf, moov, 'mvhd');
    const movieTimescale = buf.readUInt32BE(mvhd.body + (buf[mvhd.body] === 1 ? 20 : 12));
    let video = null, audio = null;
    for (const trak of boxes(buf, moov.body, moov.end)) {
      if (trak.type !== 'trak') continue;
      const hdlr = child(buf, child(buf, trak, 'mdia'), 'hdlr');
      const handler = hdlr ? buf.toString('latin1', hdlr.body + 8, hdlr.body + 12) : '';
      if (handler === 'vide' && !video) video = parseTrack(buf, trak, 'vide');
      else if (handler === 'soun' && !audio) audio = parseTrack(buf, trak, 'soun');
    }
    if (!video || !video.samples.length) throw new Error('this file has no video track');
    const seconds = video.duration / video.timescale;
    return {
      movieTimescale, video, audio, size,
      summary: { codec: video.family === 'hevc' ? 'HEVC' : 'H.264', width: video.width, height: video.height, seconds,
        fps: seconds ? video.samples.length / seconds : 0, frames: video.samples.length, audio: !!audio, bytes: size },
    };
  } finally {
    await fh.close();
  }
}

// ================================================================ writing MP4

const u16 = n => { const b = Buffer.alloc(2); b.writeUInt16BE(n & 0xffff); return b; };
const u32 = n => { const b = Buffer.alloc(4); b.writeUInt32BE(n >>> 0); return b; };
const u64 = n => { const b = Buffer.alloc(8); b.writeBigUInt64BE(BigInt(Math.max(0, Math.round(n)))); return b; };
const str = s => Buffer.from(s, 'latin1');
function box(type, ...parts) {
  const body = Buffer.concat(parts.flat().filter(Boolean));
  return Buffer.concat([u32(8 + body.length), str(type), body]);
}
const full = (type, version, flags, ...parts) =>
  box(type, Buffer.from([version, (flags >> 16) & 255, (flags >> 8) & 255, flags & 255]), ...parts);
const IDENTITY = Buffer.concat([0x00010000, 0, 0, 0, 0x00010000, 0, 0, 0, 0x40000000].map(u32));

function sttsBox(durations) {
  const runs = [];
  for (const d of durations) { const last = runs[runs.length - 1]; if (last && last[1] === d) last[0]++; else runs.push([1, d]); }
  return sttsRuns(runs);
}
function sttsRuns(runs) {
  const b = Buffer.alloc(4 + runs.length * 8);
  b.writeUInt32BE(runs.length, 0);
  runs.forEach(([c, d], i) => { b.writeUInt32BE(c >>> 0, 4 + i * 8); b.writeUInt32BE(d >>> 0, 8 + i * 8); });
  return full('stts', 0, 0, b);
}
function cttsBox(offsets) {
  const runs = [];
  for (const o of offsets) { const last = runs[runs.length - 1]; if (last && last[1] === o) last[0]++; else runs.push([1, o]); }
  const b = Buffer.alloc(4 + runs.length * 8);
  b.writeUInt32BE(runs.length, 0);
  runs.forEach(([c, o], i) => { b.writeUInt32BE(c, 4 + i * 8); b.writeInt32BE(o, 8 + i * 8); });
  return full('ctts', 1, 0, b);
}
function stszBox(sizes) {
  const b = Buffer.alloc(8 + sizes.length * 4);
  b.writeUInt32BE(sizes.length, 4);
  sizes.forEach((s, i) => b.writeUInt32BE(s, 8 + i * 4));
  return full('stsz', 0, 0, b);
}
function co64Box(offsets) {
  const b = Buffer.alloc(4 + offsets.length * 8);
  b.writeUInt32BE(offsets.length, 0);
  offsets.forEach((o, i) => b.writeBigUInt64BE(BigInt(o), 4 + i * 8));
  return full('co64', 0, 0, b);
}
function stssBox(keys) {
  const list = [];
  keys.forEach((k, i) => { if (k) list.push(i + 1); });
  if (list.length === keys.length) return null; // every sample is a keyframe
  const b = Buffer.alloc(4 + list.length * 4);
  b.writeUInt32BE(list.length, 0);
  list.forEach((n, i) => b.writeUInt32BE(n, 4 + i * 4));
  return full('stss', 0, 0, b);
}
const stsc1 = () => full('stsc', 0, 0, u32(1), u32(1), u32(1), u32(1)); // one sample per chunk
const dinf = () => box('dinf', full('dref', 0, 0, u32(1), full('url ', 0, 1)));
const tkhd = (id, dur, matrix, w, h, audio) => full('tkhd', 1, 3, u64(0), u64(0), u32(id), u32(0), u64(dur), u32(0), u32(0),
  u16(0), u16(audio ? 1 : 0), u16(audio ? 0x0100 : 0), u16(0), matrix, u32(Math.round(w * 65536)), u32(Math.round(h * 65536)));
const mdhd = (ts, dur, lang) => full('mdhd', 1, 0, u64(0), u64(0), u32(ts), u64(dur), u16(lang), u16(0));
const hdlr = (type, name) => full('hdlr', 0, 0, u32(0), str(type), u32(0), u32(0), u32(0), str(name + '\0'));

function visualEntry(type, w, h, configType, config) {
  const name = Buffer.alloc(32);
  name[0] = 8; name.write('PhoneGPU', 1, 'latin1');
  return box(type, Buffer.alloc(6), u16(1), Buffer.alloc(16), u16(w), u16(h), u32(0x00480000), u32(0x00480000), u32(0),
    u16(1), name, u16(0x18), u16(0xffff), box(configType, config));
}

/**
 * Video track from samples in decode order: { size, offset, pts, key } (pts in `timescale`,
 * starting at 0). Handles encoders that reorder frames (B-frames) with ctts + an edit list.
 */
function videoTrak({ id, timescale, movieTimescale, samples, lastDur, matrix, width, height, codec, description }) {
  const n = samples.length;
  const pts = samples.map(s => s.pts);
  const sorted = [...pts].sort((a, b) => a - b);
  let shift = 0;
  for (let i = 0; i < n; i++) shift = Math.max(shift, sorted[i] - pts[i]);
  const dts = sorted.map(p => p - shift);
  const durations = dts.map((d, i) => (i + 1 < n ? dts[i + 1] - d : lastDur));
  const mediaDur = durations.reduce((a, b) => a + b, 0);
  const movieDur = Math.round(mediaDur * movieTimescale / timescale);
  const ctts = pts.map((p, i) => p - dts[i]);
  const entryType = codec.slice(0, 4);
  const stbl = box('stbl',
    full('stsd', 0, 0, u32(1), visualEntry(entryType, width, height, entryType.startsWith('avc') ? 'avcC' : 'hvcC', description)),
    sttsBox(durations),
    ctts.some(o => o !== 0) ? cttsBox(ctts) : null,
    stssBox(samples.map(s => s.key)),
    stsc1(), stszBox(samples.map(s => s.size)), co64Box(samples.map(s => s.offset)));
  const edts = shift
    ? box('edts', full('elst', 1, 0, u32(1), u64(movieDur), u64(shift), u32(0x00010000)))
    : null;
  const trak = box('trak', tkhd(id, movieDur, matrix, width, height, false), edts,
    box('mdia', mdhd(timescale, mediaDur, 0x55c4), hdlr('vide', 'VideoHandler'),
      box('minf', full('vmhd', 0, 1, Buffer.alloc(8)), dinf(), stbl)));
  return { trak, movieDur };
}

function audioTrak({ id, a, offsets, movieTimescale }) {
  const movieDur = Math.round(a.duration * movieTimescale / a.timescale);
  const stbl = box('stbl', a.stsdRaw, sttsRuns(a.stts), stsc1(), stszBox(a.samples.map(s => s.size)), co64Box(offsets));
  const trak = box('trak', tkhd(id, movieDur, IDENTITY, 0, 0, true), a.edtsRaw,
    box('mdia', mdhd(a.timescale, a.duration, a.language), hdlr('soun', 'SoundHandler'),
      box('minf', full('smhd', 0, 0, u16(0), u16(0)), dinf(), stbl)));
  return { trak, movieDur };
}

class Mp4Out {
  static async create(path) {
    const o = new Mp4Out();
    o.path = path;
    o.fh = await open(path, 'w');
    o.pos = 0;
    await o.write(box('ftyp', str('isom'), u32(0x200), str('isom'), str('iso2'), str('avc1'), str('mp41')));
    o.mdatStart = o.pos;
    await o.write(Buffer.concat([u32(1), str('mdat'), u64(0)])); // 64-bit size, filled in at the end
    return o;
  }
  async write(buf) {
    const at = this.pos;
    await this.fh.write(buf, 0, buf.length, at);
    this.pos += buf.length;
    return at;
  }
  async finish(moov) {
    const size = Buffer.alloc(8);
    size.writeBigUInt64BE(BigInt(this.pos - this.mdatStart));
    await this.fh.write(size, 0, 8, this.mdatStart + 8);
    await this.write(moov);
    await this.fh.close();
  }
  async abort() {
    await this.fh.close().catch(() => {});
    await unlink(this.path).catch(() => {});
  }
}

/** Build a whole MP4 movie header (exported for the self-check in tools/). */
export function buildMoov({ movieTimescale, video, audio }) {
  const v = videoTrak({ id: 1, movieTimescale, ...video });
  const a = audio ? audioTrak({ id: 2, movieTimescale, ...audio }) : null;
  const dur = Math.max(v.movieDur, a?.movieDur || 0);
  const mvhd = full('mvhd', 1, 0, u64(0), u64(0), u32(movieTimescale), u64(dur), u32(0x00010000), u16(0x0100), u16(0),
    u32(0), u32(0), IDENTITY, Buffer.alloc(24), u32(a ? 3 : 2));
  return box('moov', mvhd, v.trak, a?.trak);
}
export { Mp4Out };

// ================================================================ converting on the phone

const QUALITY_BITS = { high: 0.12, balanced: 0.07, small: 0.035 }; // bits per pixel per frame

/**
 * Re-encode `opts.input` into `opts.output` on the phone.
 * opts: { input, output, codec: 'avc'|'hevc', size: short side in pixels (0 = keep), quality }
 * onProgress({ stage, done, total, fps, etaSec, outBytes }); `signal` cancels.
 */
export async function transcodeVideo(daemon, opts, onProgress = () => {}, signal) {
  if (resolvePath(opts.input).toLowerCase() === resolvePath(opts.output).toLowerCase()) {
    throw new Error('choose a different file name for the result');
  }
  const worker = daemon.bestWorker();
  if (!worker) throw new Error('Connect your iPhone first.');
  const src = await probeVideo(opts.input);
  const v = src.video;
  const n = v.samples.length;

  const short = Math.min(v.width, v.height);
  const scale = opts.size && short > opts.size ? opts.size / short : 1;
  const even = x => Math.max(2, Math.round(x / 2) * 2);
  const outW = even(v.width * scale), outH = even(v.height * scale);
  const fps = src.summary.fps || 30;
  const bitrate = Math.round(outW * outH * Math.min(fps, 60) * (QUALITY_BITS[opts.quality] ?? QUALITY_BITS.balanced) *
    (opts.codec === 'hevc' ? 0.65 : 1));

  // Presentation times in microseconds (what WebCodecs uses), starting at 0.
  let minCts = Infinity;
  for (const s of v.samples) minCts = Math.min(minCts, s.cts);
  const us = s => Math.round((s.cts - minCts) * 1e6 / v.timescale);
  const ptsOfUs = new Map();
  for (const s of v.samples) ptsOfUs.set(us(s), s.cts - minCts);

  const session = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
  const fh = await open(opts.input, 'r');
  const out = await Mp4Out.create(opts.output);
  const outSamples = [];
  let desc = null, codecOut = null, started = false;
  const t0 = Date.now();
  const inflight = [];
  try {
    let next = 0;
    while (next < n || inflight.length) {
      // Keep two batches on the way so the link and the phone both stay busy.
      while (next < n && inflight.length < 2) {
        let end = next, bytes = 0;
        while (end < n && end - next < 60 && bytes < 8 << 20) bytes += v.samples[end++].size;
        const data = Buffer.alloc(bytes);
        let p = 0;
        for (let i = next; i < end; i++) {
          const s = v.samples[i];
          await fh.read(data, p, s.size, s.offset);
          p += s.size;
        }
        const first = next === 0;
        const header = {
          type: 'transcode', session, start: first, final: end === n, noCompress: true,
          samples: v.samples.slice(next, end).map(s => ({ ts: us(s), dur: Math.round(s.dur * 1e6 / v.timescale), key: s.key, size: s.size })),
          ...(first ? {
            in: { codec: v.codec, width: v.width, height: v.height },
            out: { codec: opts.codec === 'hevc' ? 'hevc' : 'avc', width: outW, height: outH, bitrate, fps, keyEvery: Math.round(fps * 2) },
          } : {}),
        };
        const job = daemon.jobOn(worker, header, first ? { samples: data, desc: v.description } : { samples: data }, 30_000);
        job.catch(() => {}); // awaited below; this only keeps a later failure from going unhandled
        inflight.push(job);
        started = true;
        next = end;
      }
      const r = await inflight.shift();
      if (signal?.aborted) throw new Error('cancelled');
      if (r.buffers.desc?.byteLength) desc = Buffer.from(r.buffers.desc);
      if (r.header.codec) codecOut = r.header.codec;
      const stream = r.buffers.stream;
      if (stream?.byteLength) {
        const at = await out.write(Buffer.from(stream.buffer, stream.byteOffset, stream.byteLength));
        let off = at;
        for (const c of r.header.chunks || []) {
          const pts = ptsOfUs.get(c.ts) ?? Math.round(c.ts * v.timescale / 1e6);
          outSamples.push({ size: c.size, offset: off, pts, key: c.key });
          off += c.size;
        }
      }
      const secs = (Date.now() - t0) / 1000;
      const rate = outSamples.length / Math.max(secs, 0.001);
      onProgress({ stage: 'video', done: outSamples.length, total: n, fps: rate,
        etaSec: rate > 0 ? (n - outSamples.length) / rate : null, outBytes: out.pos });
    }
    if (!outSamples.length) throw new Error('the phone returned no video');
    if (!desc || !codecOut) throw new Error('the phone did not send the video codec setup');

    // Audio: copied as it is, after the video.
    let audio = null;
    if (src.audio?.samples.length) {
      const a = src.audio;
      onProgress({ stage: 'audio', done: 0, total: a.samples.length });
      const offsets = new Array(a.samples.length);
      for (let i = 0; i < a.samples.length;) {
        // read runs of samples that sit next to each other in the source in one go
        let j = i, bytes = 0;
        while (j < a.samples.length && bytes < 4 << 20 && (j === i || a.samples[j].offset === a.samples[j - 1].offset + a.samples[j - 1].size)) {
          bytes += a.samples[j++].size;
        }
        const buf = Buffer.alloc(bytes);
        await fh.read(buf, 0, bytes, a.samples[i].offset);
        let at = await out.write(buf);
        for (let k = i; k < j; k++) { offsets[k] = at; at += a.samples[k].size; }
        i = j;
        if (signal?.aborted) throw new Error('cancelled');
      }
      audio = { a, offsets };
    }

    onProgress({ stage: 'finishing' });
    const lastDur = v.samples[n - 1].dur || Math.round(v.timescale / fps);
    const moov = buildMoov({
      movieTimescale: src.movieTimescale,
      video: { timescale: v.timescale, samples: outSamples, lastDur, matrix: v.matrix, width: outW, height: outH,
        codec: codecOut, description: desc },
      audio,
    });
    await out.finish(moov);
    const seconds = (Date.now() - t0) / 1000;
    return { output: opts.output, frames: outSamples.length, seconds, bytes: out.pos, inBytes: src.size,
      width: outW, height: outH, codec: codecOut.startsWith('avc') ? 'H.264' : 'HEVC' };
  } catch (e) {
    await out.abort();
    if (started) daemon.jobOn(worker, { type: 'transcode', session, cancel: true }).catch(() => {});
    throw e;
  } finally {
    await fh.close().catch(() => {});
  }
}
