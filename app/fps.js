// Real frame rate of one process, measured by Intel PresentMon (tools/presentmon/PresentMon.exe).
//
// PresentMon reads Windows' graphics event tracing, which needs either an administrator
// app or membership in the "Performance Log Users" group. Without it, state is 'needs-permission'.

import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createInterface } from 'node:readline';
import { join } from 'node:path';

export class FpsMeter {
  constructor(root) {
    this.exe = join(root, 'tools', 'presentmon', 'PresentMon.exe');
    this.proc = null;
    this.pid = null;
    this.frames = []; // timestamps (ms) of recent frames
    this.state = existsSync(this.exe) ? 'idle' : 'missing';
  }

  /** Start measuring `pid` (restarts if it changed). */
  track(pid) {
    if (this.state === 'missing' || this.state === 'needs-permission') return;
    if (pid === this.pid && this.proc) return;
    this.stop();
    this.pid = pid;
    this.frames = [];
    this.state = 'starting';
    this.proc = spawn(this.exe, [
      '--process_id', String(pid), '--output_stdout', '--v1_metrics', '--no_console_stats',
      '--stop_existing_session', '--session_name', 'PhoneGPU_FPS', '--terminate_on_proc_exit',
    ], { windowsHide: true, stdio: ['ignore', 'pipe', 'pipe'] });

    let col = -1;
    createInterface({ input: this.proc.stdout }).on('line', line => {
      const cells = line.split(',');
      if (col < 0) { col = cells.indexOf('MsBetweenPresents'); return; } // header row
      const ms = parseFloat(cells[col]);
      if (ms > 0) { this.frames.push(performance.now()); this.state = 'ok'; }
    });
    let err = '';
    this.proc.stderr.on('data', d => {
      err += d;
      if (/access denied/i.test(err)) this.state = 'needs-permission';
    });
    const me = this.proc;
    me.on('exit', () => { if (this.proc === me) { this.proc = null; if (this.state !== 'needs-permission') this.state = 'idle'; } });
  }

  /** Frames presented in the last second, or null if unknown. */
  fps() {
    const now = performance.now();
    this.frames = this.frames.filter(t => now - t <= 1000);
    return this.state === 'ok' ? this.frames.length : null;
  }

  stop() {
    this.proc?.kill();
    this.proc = null;
    this.pid = null;
  }
}
