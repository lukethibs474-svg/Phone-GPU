const $ = id => document.getElementById(id);

window.overlay.onState(s => {
  if (s.game) {
    $('game').textContent = s.game.title || s.game.name;
    $('lgpu').textContent = `${Math.round(s.game.gpu)}%  (all apps ${Math.round(s.game.gpuTotal)}%)`;
    $('lbar').style.width = `${Math.min(100, s.game.gpu)}%`;
  }

  const p = s.phones[0];
  if (!s.running) {
    $('pname').textContent = 'Phone GPU';
    $('pstate').textContent = 'PhoneGPU is off';
    $('pstate').className = 'dim';
    $('pbar').style.width = '0';
  } else if (!p) {
    $('pname').textContent = 'Phone GPU';
    $('pstate').textContent = 'waiting for phone';
    $('pstate').className = 'warn';
    $('pbar').style.width = '0';
  } else {
    $('pname').textContent = `${p.iphone ? 'iPhone' : 'Phone'} GPU · ${p.cable ? 'cable' : 'Wi-Fi'} · ${p.ping ?? '–'} ms`;
    $('pstate').textContent = `${p.busy}% busy`;
    $('pstate').className = 'ok';
    $('pbar').style.width = `${p.busy}%`;
  }

  const fpsText = {
    ok: null, starting: 'measuring…', idle: 'measuring…',
    'needs-permission': 'needs permission', missing: 'PresentMon missing',
  };
  if (s.fpsState === 'ok' && s.fps != null) {
    $('fps').textContent = s.fps;
    $('fps').className = s.fps >= 50 ? 'ok' : s.fps >= 30 ? 'warn' : '';
  } else {
    $('fps').textContent = fpsText[s.fpsState] || '–';
    $('fps').className = s.fpsState === 'needs-permission' ? 'warn' : 'dim';
  }
});
