// Minimal RFC 6455 WebSocket server side, no dependencies.
// Handles fragmentation, masking, 64-bit lengths, ping/pong and close.

import { createHash } from 'node:crypto';
import { EventEmitter } from 'node:events';

const GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11';
const MAX_MESSAGE = 1024 * 1024 * 1024; // 1 GiB

/** XOR the client mask over the payload, 4 bytes at a time when aligned. */
function unmask(payload, mask) {
  const n = payload.length;
  let i = 0;
  if ((payload.byteOffset & 3) === 0 && n >= 4) {
    const words = n >>> 2;
    const u32 = new Uint32Array(payload.buffer, payload.byteOffset, words);
    const m = mask.readUInt32LE(0);
    for (let w = 0; w < words; w++) u32[w] ^= m;
    i = words << 2;
  }
  for (; i < n; i++) payload[i] ^= mask[i & 3];
}

export class WebSocketConnection extends EventEmitter {
  constructor(socket) {
    super();
    this.socket = socket;
    this.open = true;
    this.chunks = [];
    this.buffered = 0;
    this.fragments = null; // {opcode, parts[], size}
    socket.setNoDelay(true);
    socket.on('data', d => this._onData(d));
    socket.on('close', () => this._closed());
    // A phone vanishing mid-transfer is normal; never let it take the daemon down.
    socket.on('error', err => {
      if (this.listenerCount('error')) this.emit('error', err);
      this._closed();
    });
  }

  _closed() {
    if (!this.open) return;
    this.open = false;
    this.emit('close');
  }

  _take(n, payloadAt = 0) {
    // Remove exactly n bytes from the front of the chunk list. The copy is placed so
    // that byte `payloadAt` lands on a 4-byte boundary, which lets unmask() work in words.
    const pad = (4 - (payloadAt & 3)) & 3;
    const out = Buffer.from(new ArrayBuffer(n + pad), pad, n);
    let filled = 0;
    while (filled < n) {
      const c = this.chunks[0];
      const want = n - filled;
      if (c.length <= want) {
        c.copy(out, filled);
        filled += c.length;
        this.chunks.shift();
      } else {
        c.copy(out, filled, 0, want);
        this.chunks[0] = c.subarray(want);
        filled += want;
      }
    }
    this.buffered -= n;
    return out;
  }

  _peek(n) {
    if (this.chunks[0].length >= n) return this.chunks[0];
    const head = Buffer.concat(this.chunks);
    this.chunks = [head];
    return head;
  }

  _onData(d) {
    this.chunks.push(d);
    this.buffered += d.length;
    while (this.buffered >= 2) {
      const h = this._peek(Math.min(this.buffered, 14));
      const fin = (h[0] & 0x80) !== 0;
      const opcode = h[0] & 0x0f;
      const masked = (h[1] & 0x80) !== 0;
      let len = h[1] & 0x7f;
      let pos = 2;
      if (len === 126) {
        if (this.buffered < 4) return;
        len = h.readUInt16BE(2); pos = 4;
      } else if (len === 127) {
        if (this.buffered < 10) return;
        len = Number(h.readBigUInt64BE(2)); pos = 10;
      }
      if (len > MAX_MESSAGE) { this.close(1009, 'message too big'); return; }
      const total = pos + (masked ? 4 : 0) + len;
      if (this.buffered < total) return;
      const frame = this._take(total, pos + (masked ? 4 : 0));
      const payload = frame.subarray(pos + (masked ? 4 : 0));
      if (masked) unmask(payload, frame.subarray(pos, pos + 4));
      this._onFrame(fin, opcode, payload);
      if (!this.open) return;
    }
  }

  _onFrame(fin, opcode, payload) {
    if (opcode === 0x8) { this.close(); return; }
    if (opcode === 0x9) { this._send(0xA, payload); return; }
    if (opcode === 0xA) return;
    if (opcode === 0x0) {
      if (!this.fragments) return;
      this.fragments.parts.push(Buffer.from(payload));
      this.fragments.size += payload.length;
      if (this.fragments.size > MAX_MESSAGE) { this.close(1009, 'message too big'); return; }
      if (fin) {
        const { opcode: op, parts } = this.fragments;
        this.fragments = null;
        this._deliver(op, Buffer.concat(parts));
      }
      return;
    }
    if (!fin) { this.fragments = { opcode, parts: [Buffer.from(payload)], size: payload.length }; return; }
    this._deliver(opcode, payload);
  }

  _deliver(opcode, payload) {
    if (opcode === 0x1) this.emit('text', payload.toString('utf8'));
    else if (opcode === 0x2) this.emit('binary', payload);
  }

  _send(opcode, payload) {
    if (!this.open || this.socket.destroyed) return;
    const len = payload.length;
    let head;
    if (len < 126) { head = Buffer.alloc(2); head[1] = len; }
    else if (len < 65536) { head = Buffer.alloc(4); head[1] = 126; head.writeUInt16BE(len, 2); }
    else { head = Buffer.alloc(10); head[1] = 127; head.writeBigUInt64BE(BigInt(len), 2); }
    head[0] = 0x80 | opcode;
    this.socket.write(head);
    if (len) this.socket.write(payload);
  }

  sendBinary(data) { this._send(0x2, Buffer.from(data.buffer, data.byteOffset, data.byteLength)); }
  sendText(str) { this._send(0x1, Buffer.from(str, 'utf8')); }

  close(code = 1000, reason = '') {
    if (!this.open) return;
    const p = Buffer.alloc(2 + Buffer.byteLength(reason));
    p.writeUInt16BE(code, 0); p.write(reason, 2);
    this._send(0x8, p);
    this.socket.end();
    this._closed();
  }
}

/** Attach to an http(s) server's 'upgrade' event. */
export function acceptUpgrade(req, socket, onConnection) {
  const key = req.headers['sec-websocket-key'];
  if (!key || (req.headers.upgrade || '').toLowerCase() !== 'websocket') {
    socket.end('HTTP/1.1 400 Bad Request\r\n\r\n');
    return;
  }
  const accept = createHash('sha1').update(key + GUID).digest('base64');
  socket.write(
    'HTTP/1.1 101 Switching Protocols\r\n' +
    'Upgrade: websocket\r\nConnection: Upgrade\r\n' +
    `Sec-WebSocket-Accept: ${accept}\r\n\r\n`);
  onConnection(new WebSocketConnection(socket), req);
}
