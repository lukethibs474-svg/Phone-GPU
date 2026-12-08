// Command-line way to run PhoneGPU without the desktop app:  node phonegpud/server.js

import { PhoneGpuDaemon } from './daemon.js';

const daemon = new PhoneGpuDaemon({
  localPort: Number(process.env.PHONEGPU_PORT || 8765),
  httpsPort: Number(process.env.PHONEGPU_HTTPS_PORT || 8443),
  setupPort: Number(process.env.PHONEGPU_SETUP_PORT || 8080),
});
daemon.on('log', line => console.log(line));

try {
  await daemon.start();
} catch (e) {
  console.error(e.message);
  process.exit(1);
}

const urls = daemon.phoneUrls();
console.log(`\n  Job API / dashboard: http://127.0.0.1:${daemon.localPort}/`);
if (!urls.length) console.log('  No network yet. Plug in the iPhone and turn on Personal Hotspot.');
for (const u of urls) console.log(`  On the phone open:   ${u.qr}   (${u.usbHotspot ? 'USB cable' : u.interface})`);
console.log('');

for (const sig of ['SIGINT', 'SIGTERM']) process.on(sig, async () => { await daemon.stop(); process.exit(0); });
