// Local certificate authority + server certificate.
//
// Safari only allows WebGPU on secure pages, so the phone page must be HTTPS.
// We make a private CA once; the user installs and trusts ca.crt on the iPhone.
// The server cert is re-issued whenever the laptop's IP addresses change
// (the USB hotspot gives the laptop a new 172.20.10.x address).

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { networkInterfaces } from 'node:os';
import { join } from 'node:path';

export function localIPv4s() {
  const ips = [];
  for (const [name, addrs] of Object.entries(networkInterfaces())) {
    for (const a of addrs || []) {
      if (a.family === 'IPv4' && !a.internal) ips.push({ name, address: a.address });
    }
  }
  return ips;
}

function findOpenSSL() {
  const candidates = [
    process.env.OPENSSL,
    'openssl',
    'C:\\Program Files\\Git\\usr\\bin\\openssl.exe',
    'C:\\Program Files\\Git\\mingw64\\bin\\openssl.exe',
  ].filter(Boolean);
  for (const c of candidates) {
    try { execFileSync(c, ['version'], { stdio: 'ignore' }); return c; } catch { /* try next */ }
  }
  throw new Error('OpenSSL not found. Install Git for Windows or set the OPENSSL environment variable.');
}

export function ensureCerts(dir) {
  mkdirSync(dir, { recursive: true });
  const p = f => join(dir, f);
  let openssl;
  const run = args => {
    openssl ??= findOpenSSL();
    execFileSync(openssl, args, { stdio: 'pipe' });
  };

  if (!existsSync(p('ca.crt')) || !existsSync(p('ca.key'))) {
    run(['req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-sha256', '-days', '3650',
      '-keyout', p('ca.key'), '-out', p('ca.crt'),
      '-subj', '/CN=PhoneGPU Local CA/O=PhoneGPU',
      '-addext', 'basicConstraints=critical,CA:TRUE',
      '-addext', 'keyUsage=critical,keyCertSign,cRLSign']);
  }

  const ips = [...new Set(['127.0.0.1', ...localIPv4s().map(i => i.address)])].sort();
  const stamp = ips.join(',');
  const stampFile = p('server.ips');
  const current = existsSync(stampFile) ? readFileSync(stampFile, 'utf8') : '';
  if (current !== stamp || !existsSync(p('server.crt'))) {
    const san = ['DNS:localhost', 'DNS:phonegpu.local', ...ips.map(ip => `IP:${ip}`)].join(',');
    writeFileSync(p('server.ext'),
      `basicConstraints=CA:FALSE\nkeyUsage=critical,digitalSignature,keyEncipherment\n` +
      `extendedKeyUsage=serverAuth\nsubjectAltName=${san}\n`);
    run(['req', '-newkey', 'rsa:2048', '-nodes', '-sha256',
      '-keyout', p('server.key'), '-out', p('server.csr'), '-subj', '/CN=phonegpu']);
    // 397 days: Apple rejects TLS server certs valid for longer.
    run(['x509', '-req', '-sha256', '-days', '397', '-in', p('server.csr'),
      '-CA', p('ca.crt'), '-CAkey', p('ca.key'), '-CAcreateserial',
      '-extfile', p('server.ext'), '-out', p('server.crt')]);
    writeFileSync(stampFile, stamp);
  }

  return {
    key: readFileSync(p('server.key')),
    cert: readFileSync(p('server.crt')),
    caPath: p('ca.crt'),
    ips,
  };
}
