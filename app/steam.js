// Installed Steam games: where Steam is (registry), its library folders (libraryfolders.vdf),
// each game's manifest (appmanifest_<id>.acf) and the game's own .exe inside its folder.

import { execFile } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';

/** Valve's KeyValues text format ("key" "value" / "key" { ... }) as plain objects. */
export function parseVdf(text) {
  const tokens = [];
  const re = /"((?:[^"\\]|\\.)*)"|([{}])/g;
  let m;
  while ((m = re.exec(text))) tokens.push(m[2] ?? m[1].replace(/\\\\/g, '\\').replace(/\\"/g, '"'));
  let i = 0;
  const block = () => {
    const o = {};
    while (i < tokens.length) {
      const k = tokens[i++];
      if (k === '}') break;
      const v = tokens[i++];
      o[k] = v === '{' ? block() : v;
    }
    return o;
  };
  return block();
}

function steamPath() {
  return new Promise(resolve => {
    execFile('reg', ['query', 'HKCU\\Software\\Valve\\Steam', '/v', 'SteamPath'], { windowsHide: true }, (err, out) => {
      const p = !err && /SteamPath\s+REG_SZ\s+(.+)/.exec(out)?.[1]?.trim();
      if (p && existsSync(p)) return resolve(p.replace(/\//g, '\\'));
      for (const d of ['C:\\Program Files (x86)\\Steam', 'C:\\Program Files\\Steam']) if (existsSync(d)) return resolve(d);
      resolve(null);
    });
  });
}

// Programs in a game folder that are not the game.
const NOT_GAME = /unins|uninstall|crash|redist|vc_?redist|vcredist|dxsetup|directx|dotnet|setup|install|helper|report|easyanticheat|battleye|beservice|eac|launcherhelper|ue4prereq|prereq|cefprocess|webhelper|unitycrashhandler|notification|updater|benchmark|config|settings|editor|server/i;
// Steam "apps" that are tools, not games.
const NOT_A_GAME_APP = /redistributable|steam linux runtime|proton|steamvr|steamworks|dedicated server|soundtrack|sdk/i;

function findExes(dir, depth = 0, out = []) {
  let entries = [];
  try { entries = readdirSync(dir, { withFileTypes: true }); } catch { return out; }
  for (const e of entries) {
    const p = join(dir, e.name);
    if (e.isDirectory()) {
      if (depth < 3 && !/^(_CommonRedist|redist|redistributables|directx|dotnet|vcredist|support|tools|engine\\extras)$/i.test(e.name)) findExes(p, depth + 1, out);
    } else if (/\.exe$/i.test(e.name) && !NOT_GAME.test(e.name)) {
      try { out.push({ path: p, size: statSync(p).size, depth }); } catch {}
    }
  }
  return out;
}

const squash = s => s.toLowerCase().replace(/[^a-z0-9]/g, '');

/** The game's own program: named like the game, near the top of its folder, else the biggest. */
export function pickExe(folder, name) {
  const exes = findExes(folder);
  if (!exes.length) return null;
  const want = squash(name);
  const score = e => {
    const n = squash(basename(e.path, '.exe'));
    let s = Math.log10(e.size + 1) - e.depth * 0.7;
    if (n && (want.includes(n) || n.includes(want))) s += 5;
    if (/shipping|win64|x64/i.test(e.path)) s += 1; // Unreal's real game binary
    if (/launcher/i.test(n)) s -= 2;
    return s;
  };
  exes.sort((a, b) => score(b) - score(a));
  return exes[0].path;
}

export async function steamGames() {
  const steam = await steamPath();
  if (!steam) return { steam: null, games: [] };
  // Folder names compare without case (Steam writes the same folder both ways).
  const libs = new Map([[steam.toLowerCase().replace(/[\/]+$/, ''), steam]]);
  try {
    const lf = parseVdf(readFileSync(join(steam, 'steamapps', 'libraryfolders.vdf'), 'utf8')).libraryfolders || {};
    for (const v of Object.values(lf)) if (v?.path) libs.set(v.path.toLowerCase().replace(/[\/]+$/, ''), v.path);
  } catch {}
  const games = [];
  for (const lib of libs.values()) {
    const apps = join(lib, 'steamapps');
    let files = [];
    try { files = readdirSync(apps).filter(f => /^appmanifest_\d+\.acf$/.test(f)); } catch { continue; }
    for (const f of files) {
      try {
        const st = parseVdf(readFileSync(join(apps, f), 'utf8')).AppState;
        if (!st?.appid || !st.installdir || NOT_A_GAME_APP.test(st.name || '')) continue;
        const folder = join(apps, 'common', st.installdir);
        if (!existsSync(folder)) continue;
        games.push({ appid: st.appid, name: st.name || st.installdir, folder, exe: pickExe(folder, st.name || st.installdir),
          lastPlayed: +st.LastPlayed || 0 });
      } catch {}
    }
  }
  games.sort((a, b) => b.lastPlayed - a.lastPlayed || a.name.localeCompare(b.name));
  return { steam, games };
}
