// In-game overlay: a small click-through, always-on-top panel showing the game in front,
// how hard the laptop GPU is working for it, and the phone GPU's live status.
//
// It is a separate window (nothing is injected into the game), so it works with anti-cheat
// games but only shows over windowed / borderless-fullscreen games, not exclusive fullscreen.

import { BrowserWindow, screen, app } from 'electron';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { join } from 'node:path';
import { writeFileSync } from 'node:fs';
import { FpsMeter } from './fps.js';

const WIDTH = 300;
const HEIGHT = 190;
const MARGIN = 18;

export class GameOverlay {
  constructor(here, daemon) {
    this.here = here;
    this.daemon = daemon;
    this.win = null;
    this.watcher = null;
    this.game = null;        // last foreground app that isn't PhoneGPU itself
    this.prevGpuMs = new Map();
    this.timer = null;
    this.onChange = () => {};
    this.fpsMeter = new FpsMeter(join(here, '..'));
  }

  get on() { return !!this.win; }

  toggle(on = !this.on) {
    if (on && !this.win) this.open();
    else if (!on && this.win) this.close();
    this.onChange(this.on);
  }

  open() {
    const area = screen.getDisplayNearestPoint(screen.getCursorScreenPoint()).workArea;
    this.win = new BrowserWindow({
      width: WIDTH, height: HEIGHT,
      x: area.x + area.width - WIDTH - MARGIN, y: area.y + MARGIN,
      frame: false, transparent: true, resizable: false, movable: false,
      focusable: false, skipTaskbar: true, hasShadow: false, show: false,
      alwaysOnTop: true, backgroundColor: '#00000000',
      webPreferences: { preload: join(this.here, 'overlay', 'preload.cjs'), contextIsolation: true, sandbox: true },
    });
    this.win.setAlwaysOnTop(true, 'screen-saver'); // above borderless-fullscreen games
    this.win.setIgnoreMouseEvents(true);           // clicks go straight through to the game
    this.win.setVisibleOnAllWorkspaces(true);
    this.win.loadFile(join(this.here, 'overlay', 'overlay.html'));
    this.win.once('ready-to-show', () => this.win?.showInactive()); // never take focus from the game
    this.win.on('closed', () => { this.win = null; });
    this.startWatcher();
    this.timer = setInterval(() => this.push(), 1000);

    // Test aid: PHONEGPU_OVERLAY_SNAPSHOT=<file.png> saves what the overlay shows after a few seconds.
    const snap = process.env.PHONEGPU_OVERLAY_SNAPSHOT;
    if (snap) {
      setTimeout(async () => {
        const img = await this.win?.webContents.capturePage();
        if (img) writeFileSync(snap, img.toPNG());
      }, 6000);
    }
  }

  close() {
    clearInterval(this.timer);
    this.timer = null;
    this.watcher?.kill();
    this.watcher = null;
    this.fpsMeter.stop();
    this.win?.destroy();
    this.win = null;
  }

  startWatcher() {
    const script = join(this.here, 'winwatch.ps1');
    this.watcher = spawn('powershell.exe', ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script], {
      windowsHide: true, stdio: ['ignore', 'pipe', 'ignore'],
    });
    createInterface({ input: this.watcher.stdout }).on('line', line => {
      let fg; try { fg = JSON.parse(line); } catch { return; }
      const ownPids = new Set(app.getAppMetrics().map(m => m.pid));
      // Ignore PhoneGPU's own windows, the desktop and the taskbar; keep the last real app.
      if (!fg.pid || ownPids.has(fg.pid) || ['explorer', 'ShellExperienceHost', 'SearchHost', 'StartMenuExperienceHost'].includes(fg.name)) {
        if (this.game) this.game.gpuTotal = fg.gpuTotal;
        if (this.game) this.game.gpu = fg.top?.find(t => t.pid === this.game.pid)?.gpu ?? this.game.gpu;
        return;
      }
      this.game = fg;
      this.fpsMeter.track(fg.pid);
    });
    this.watcher.on('exit', () => { this.watcher = null; });
  }

  phoneSummary() {
    const s = this.daemon.status();
    const phones = s.workers.filter(w => w.ready && !w.native).map(w => {
      const prev = this.prevGpuMs.get(w.id);
      const now = { t: Date.now(), gpuMs: w.stats.gpuMs };
      this.prevGpuMs.set(w.id, now);
      const busy = prev ? Math.min(100, Math.max(0, (now.gpuMs - prev.gpuMs) / (now.t - prev.t) * 100)) : 0;
      return { id: w.id, iphone: w.isIphone, cable: w.usbCable, ping: w.stats.rttMs, busy: Math.round(busy) };
    });
    return { running: s.running, phones };
  }

  push() {
    if (!this.win || this.win.isDestroyed()) return;
    this.win.webContents.send('overlay', {
      game: this.game && { name: this.game.name, title: this.game.title, gpu: this.game.gpu, gpuTotal: this.game.gpuTotal },
      ...this.phoneSummary(),
      // Frames that came back from the phone (exact, needs no permission); PresentMon otherwise.
      ...(this.daemon.gameStats?.active
        ? { fps: Math.round(this.daemon.gameStats.fps), fpsState: 'ok' }
        : { fps: this.fpsMeter.fps(), fpsState: this.fpsMeter.state }),
    });
  }
}
