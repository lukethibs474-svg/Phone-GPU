// Wire format shared by the daemon, the phone page and the Python client.
//
//   [u32 little-endian header length][header JSON, UTF-8][buffer bytes, back to back]
//
// header.buffers lists {name, size} in the order the bytes follow.

const enc = new TextEncoder();
const dec = new TextDecoder();

/**
 * @param {object} header  any JSON-able object (its `buffers` field is overwritten)
 * @param {Record<string, ArrayBufferView|ArrayBuffer>} buffers
 * @returns {Uint8Array}
 */
export function encodeMessage(header, buffers = {}) {
  const list = [];
  for (const [name, data] of Object.entries(buffers)) {
    const u8 = data instanceof Uint8Array
      ? data
      : ArrayBuffer.isView(data)
        ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
        : new Uint8Array(data);
    list.push({ name, u8 });
  }
  const head = enc.encode(JSON.stringify({ ...header, buffers: list.map(b => ({ name: b.name, size: b.u8.byteLength })) }));
  const total = 4 + head.byteLength + list.reduce((n, b) => n + b.u8.byteLength, 0);
  const out = new Uint8Array(total);
  new DataView(out.buffer).setUint32(0, head.byteLength, true);
  out.set(head, 4);
  let off = 4 + head.byteLength;
  for (const b of list) { out.set(b.u8, off); off += b.u8.byteLength; }
  return out;
}

// ---------------------------------------------------------------- chunking
//
// Safari on iOS drops WebSocket connections that carry very large single messages, so
// anything over CHUNK_SIZE travels as several WebSocket messages:
//
//   [u32 CHUNK_MAGIC][u32 transfer id][u32 index][u32 count][piece bytes]
//
// A normal message starts with its header length, which is never CHUNK_MAGIC.

export const CHUNK_MAGIC = 0xFFFFFFFE;
// A deflate-compressed message: [u32 DEFLATE_MAGIC][u32 original length][raw deflate bytes].
export const DEFLATE_MAGIC = 0xFFFFFFFD;
export function isDeflated(u8) {
  return u8.byteLength >= 8 && new DataView(u8.buffer, u8.byteOffset, u8.byteLength).getUint32(0, true) === DEFLATE_MAGIC;
}
export const CHUNK_SIZE = 512 * 1024;
let nextTransfer = 1;

/** Split an encoded message into WebSocket-sized pieces (returns [msg] if it is small). */
export function chunkMessage(msg, chunkSize = CHUNK_SIZE) {
  if (msg.byteLength <= chunkSize) return [msg];
  const id = nextTransfer++ >>> 0;
  const count = Math.ceil(msg.byteLength / chunkSize);
  const parts = [];
  for (let i = 0; i < count; i++) {
    const piece = msg.subarray(i * chunkSize, Math.min((i + 1) * chunkSize, msg.byteLength));
    const out = new Uint8Array(16 + piece.byteLength);
    const dv = new DataView(out.buffer);
    dv.setUint32(0, CHUNK_MAGIC, true);
    dv.setUint32(4, id, true);
    dv.setUint32(8, i, true);
    dv.setUint32(12, count, true);
    out.set(piece, 16);
    parts.push(out);
  }
  return parts;
}

/** Collects chunked pieces; push() returns the whole message once complete, else null. */
export class Reassembler {
  constructor() { this.pending = new Map(); }

  push(data) {
    const u8 = data instanceof Uint8Array ? data : new Uint8Array(data);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (u8.byteLength < 16 || dv.getUint32(0, true) !== CHUNK_MAGIC) return u8; // not chunked
    const id = dv.getUint32(4, true), index = dv.getUint32(8, true), count = dv.getUint32(12, true);
    let t = this.pending.get(id);
    if (!t) { t = { parts: new Array(count), got: 0, size: 0 }; this.pending.set(id, t); }
    if (!t.parts[index]) {
      t.parts[index] = u8.slice(16);
      t.got++;
      t.size += u8.byteLength - 16;
    }
    if (t.got < count) return null;
    this.pending.delete(id);
    const whole = new Uint8Array(t.size);
    let off = 0;
    for (const p of t.parts) { whole.set(p, off); off += p.byteLength; }
    return whole;
  }
}

/**
 * @param {Uint8Array|ArrayBuffer} data
 * @returns {{header: any, buffers: Record<string, Uint8Array>}}
 */
// LZ4 block format (the driver packs big buffers with it; see icd/src/lz4.rs).
export function lz4Unpack(src, rawLen) {
  const out = new Uint8Array(rawLen);
  const n = src.length;
  let i = 0, o = 0;
  while (i < n) {
    const t = src[i++];
    let lit = t >> 4;
    if (lit === 15) { let b; do { b = src[i++]; lit += b; } while (b === 255); }
    if (lit) {
      if (lit < 16) for (let k = 0; k < lit; k++) out[o + k] = src[i + k];
      else out.set(src.subarray(i, i + lit), o);
      i += lit; o += lit;
    }
    if (i >= n) break;
    const off = src[i] | (src[i + 1] << 8);
    i += 2;
    let ml = t & 15;
    if (ml === 15) { let b; do { b = src[i++]; ml += b; } while (b === 255); }
    ml += 4;
    let m = o - off;
    if (m < 0 || o + ml > rawLen) throw new Error('lz4: bad data');
    if (ml <= 32) { const end = o + ml; while (o < end) out[o++] = out[m++]; }
    else if (off >= ml) { out.copyWithin(o, m, m + ml); o += ml; }
    else {
      // overlapping (a repeating pattern, e.g. a run of zeros): copy it in doubling blocks
      const end = o + ml;
      for (let len = off; o < end; len *= 2) { const c = Math.min(len, end - o); out.copyWithin(o, o - len, o - len + c); o += c; }
    }
  }
  if (o !== rawLen) throw new Error(`lz4: unpacked ${o} of ${rawLen} bytes`);
  return out;
}
// A job the driver packed whole ("packed" = its unpacked size) holds the real message in buffer
// "job"; buffers listed under "lz4" (name -> original size) are packed one by one.
export function unpackBuffers(msg) {
  if (msg.header && msg.header.packed && msg.buffers.job) {
    const inner = decodeMessage(lz4Unpack(msg.buffers.job, msg.header.packed));
    inner.header.id = msg.header.id;
    msg = inner;
  }
  const z = msg.header && msg.header.lz4;
  if (z) for (const [name, len] of Object.entries(z)) if (msg.buffers[name]) msg.buffers[name] = lz4Unpack(msg.buffers[name], len);
  return msg;
}

export function decodeMessage(data) {
  const u8 = data instanceof Uint8Array ? data : new Uint8Array(data);
  if (u8.byteLength < 4) throw new Error('message too short');
  const headLen = new DataView(u8.buffer, u8.byteOffset, u8.byteLength).getUint32(0, true);
  if (4 + headLen > u8.byteLength) throw new Error('bad header length');
  const header = JSON.parse(dec.decode(u8.subarray(4, 4 + headLen)));
  const buffers = {};
  let off = 4 + headLen;
  for (const { name, size } of header.buffers || []) {
    if (off + size > u8.byteLength) throw new Error(`buffer ${name} runs past end of message`);
    buffers[name] = u8.subarray(off, off + size);
    off += size;
  }
  return { header, buffers };
}
