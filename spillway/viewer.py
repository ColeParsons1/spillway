"""Write a self-contained player.html with embedded, quantised dye frames."""

from __future__ import annotations

import base64
import json
import zlib


def quantize_frames(frames, scale=None):
    """Map float dye frames to bytes 0..255. Returns (bytes, scale)."""
    if scale is None:
        vals = sorted(x for f in frames for x in f if x > 1e-3)
        scale = vals[int(0.995 * (len(vals) - 1))] if vals else 1.0
        scale = scale or 1.0
    out = bytearray()
    k = 255.0 / scale
    for f in frames:
        out.extend(min(255, int(x * k + 0.5)) if x > 0 else 0 for x in f)
    return bytes(out), scale


def pack_frames(data, n):
    """Delta-encode quantised frames (each byte minus the same cell in the
    previous frame, mod 256) and zlib-compress them.  Consecutive frames are
    nearly identical, so this shrinks a 240-frame 64x64 run about fivefold."""
    out = bytearray(data[:n])
    for k in range(n, len(data)):
        out.append((data[k] - data[k - n]) & 255)
    return zlib.compress(bytes(out), 9)


def unpack_frames(packed, n):
    """Inverse of :func:`pack_frames`."""
    d = bytearray(zlib.decompress(packed))
    for k in range(n, len(d)):
        d[k] = (d[k] + d[k - n]) & 255
    return bytes(d)


def build_html(meta, frames, solid, stats):
    data, scale = quantize_frames(frames)
    n = len(frames[0]) if frames else 0
    payload = dict(meta)
    frames2 = payload.pop("frames2", None)
    if frames2:
        data2, scale2 = quantize_frames(frames2)
        payload["scale2"] = scale2
        payload["frames2"] = base64.b64encode(pack_frames(data2, n)).decode("ascii")
    payload.update({
        "scale": scale,
        "count": len(frames),
        "encoding": "zlib-delta",
        "frames": base64.b64encode(pack_frames(data, n)).decode("ascii"),
        "solid": base64.b64encode(bytes(1 if s else 0 for s in solid)).decode("ascii"),
        "stats": stats,
    })
    return HTML.replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))


def write_player(path, meta, frames, solid, stats):
    html = build_html(meta, frames, solid, stats)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)
    return len(html.encode("utf-8"))


HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Spillway player</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#0e1116; --panel:#171b22; --ink:#e6e9ef; --dim:#8b93a3; --acc:#ff9f43; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--ink);
         font:14px/1.4 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
  header { padding:16px 24px 4px; }
  h1 { margin:0; font-size:20px; letter-spacing:.5px; }
  h1 span { color:var(--acc); }
  .sub { color:var(--dim); margin-top:2px; }
  main { display:flex; flex-wrap:wrap; gap:20px; padding:16px 24px 24px; }
  .stage { background:var(--panel); padding:12px; border-radius:10px; }
  canvas#view { display:block; width:min(80vw, 576px); height:min(80vw, 576px);
                image-rendering:auto; border-radius:4px; background:#000; }
  .side { background:var(--panel); padding:14px 16px; border-radius:10px;
          min-width:260px; max-width:340px; flex:1; }
  .row { display:flex; align-items:center; gap:8px; margin:8px 0; flex-wrap:wrap; }
  button, select { background:#252b36; color:var(--ink); border:1px solid #333b49;
          border-radius:6px; padding:6px 10px; font:inherit; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  input[type=range] { width:100%; accent-color:var(--acc); }
  .k { color:var(--dim); }
  .v { font-variant-numeric: tabular-nums; }
  table { width:100%; border-collapse:collapse; margin-top:6px; }
  td { padding:2px 0; } td.v { text-align:right; }
  canvas#bar { width:100%; height:14px; border-radius:3px; display:block; }
  .legend { display:flex; justify-content:space-between; color:var(--dim); font-size:12px; }
  .sw { display:inline-block; width:12px; height:12px; background:#5c6473; border-radius:2px;
        vertical-align:-2px; margin-right:6px; }
  svg { width:100%; height:90px; display:block; }
  h3 { margin:14px 0 4px; font-size:13px; color:var(--dim); font-weight:600;
       text-transform:uppercase; letter-spacing:.6px; }
</style>
</head>
<body>
<header>
  <h1><span>Spillway</span> &middot; stable-fluids playback</h1>
  <div class="sub" id="sub"></div>
</header>
<main>
  <div class="stage"><canvas id="view" width="576" height="576"></canvas></div>
  <div class="side">
    <div class="row">
      <button id="play">&#9654; Play</button>
      <button id="prev">&#9664;&#9664;</button>
      <button id="next">&#9654;&#9654;</button>
      <select id="speed">
        <option value="0.25">0.25&times;</option><option value="0.5">0.5&times;</option>
        <option value="1" selected>1&times;</option><option value="2">2&times;</option>
        <option value="4">4&times;</option>
      </select>
    </div>
    <div class="row"><input id="seek" type="range" min="0" value="0"></div>
    <div class="row">
      <span class="k">Colormap</span>
      <select id="cmap"><option>ember</option><option>ice</option><option>mono</option></select>
      <label><input type="checkbox" id="smooth" checked> smooth</label>
    </div>
    <h3>Legend</h3>
    <canvas id="bar" width="256" height="14"></canvas>
    <div class="legend"><span>0</span><span>dye density</span><span id="smax"></span></div>
    <div id="two" style="display:none;margin-top:6px"><span class="sw" style="background:#ff8c1e"></span><span class="k">dye 1</span>
      <span class="sw" style="background:#28c8ff;margin-left:10px"></span><span class="k">dye 2 (overlap mixes)</span></div>
    <div style="margin-top:6px"><span class="sw"></span><span class="k">solid obstacle</span></div>
    <h3>Frame stats</h3>
    <table>
      <tr><td class="k">frame</td><td class="v" id="sf"></td></tr>
      <tr><td class="k">time (s)</td><td class="v" id="st"></td></tr>
      <tr><td class="k">dye mass</td><td class="v" id="sm"></td></tr>
      <tr><td class="k">kinetic energy</td><td class="v" id="sk"></td></tr>
      <tr><td class="k">max |div u|</td><td class="v" id="sd"></td></tr>
    </table>
    <h3>Dye mass (orange) &amp; kinetic energy (blue)</h3>
    <svg id="chart" viewBox="0 0 300 90" preserveAspectRatio="none"></svg>
  </div>
</main>
<script>
const D = /*__DATA__*/null;
const NX = D.nx, NY = D.ny, N = NX * NY;
let bytes = null, bytes2 = null;   // filled by unpack(): zlib inflate, then undo the frame deltas
async function unpack(b64) {
  const z = atob(b64), zb = new Uint8Array(z.length);
  for (let i = 0; i < z.length; i++) zb[i] = z.charCodeAt(i);
  const stream = new Blob([zb]).stream().pipeThrough(new DecompressionStream('deflate'));
  const out = new Uint8Array(await new Response(stream).arrayBuffer());
  for (let k = N; k < out.length; k++) out[k] = (out[k] + out[k - N]) & 255;
  return out;
}
const solidRaw = atob(D.solid);
const solid = new Uint8Array(N);
for (let i = 0; i < N; i++) solid[i] = solidRaw.charCodeAt(i);

document.getElementById('sub').textContent =
  D.scene + ' \u2014 ' + D.description + ' \u00b7 ' + NX + '\u00d7' + NY +
  ' grid \u00b7 ' + D.count + ' frames \u00b7 dt ' + D.dt + ' s' +
  (D.advection ? ' \u00b7 ' + D.advection + ' dye transport' : '');

function lerp(a, b, t) { return a + (b - a) * t; }
function ramp(stops) {
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const x = i / 255;
    let k = 0; while (k < stops.length - 2 && x > stops[k + 1][0]) k++;
    const [x0, c0] = stops[k], [x1, c1] = stops[k + 1];
    const t = Math.min(1, Math.max(0, (x - x0) / (x1 - x0)));
    for (let c = 0; c < 3; c++) lut[i * 3 + c] = Math.round(lerp(c0[c], c1[c], t));
  }
  return lut;
}
const MAPS = {
  ember: ramp([[0,[4,5,12]],[0.25,[70,12,90]],[0.5,[190,45,60]],[0.75,[250,150,30]],[1,[255,250,200]]]),
  ice:   ramp([[0,[3,6,14]],[0.3,[12,50,110]],[0.6,[30,150,200]],[0.85,[150,230,240]],[1,[255,255,255]]]),
  mono:  ramp([[0,[0,0,0]],[1,[255,255,255]]]),
};
let lut = MAPS.ember;

const view = document.getElementById('view'), vctx = view.getContext('2d');
const off = document.createElement('canvas'); off.width = NX; off.height = NY;
const octx = off.getContext('2d'); const img = octx.createImageData(NX, NY);

function draw(f) {
  if (!bytes) return;
  const base = f * N, px = img.data;
  for (let j = 0; j < NY; j++) {
    const row = (NY - 1 - j) * NX;           // flip: y points up in the solver
    for (let i = 0; i < NX; i++) {
      const c = j * NX + i, o = (row + i) * 4;
      if (solid[c]) { px[o] = 92; px[o+1] = 100; px[o+2] = 115; }
      else if (bytes2) {
        // two dyes: additive orange + cyan, so overlap mixes toward white
        const a = Math.sqrt(bytes[base + c] / 255), b = Math.sqrt(bytes2[base + c] / 255);
        px[o] = Math.min(255, 255 * a + 40 * b); px[o+1] = Math.min(255, 140 * a + 200 * b);
        px[o+2] = Math.min(255, 30 * a + 255 * b);
      } else {
        const g = Math.round(255 * Math.sqrt(bytes[base + c] / 255));  // gamma for faint wisps
        px[o] = lut[g*3]; px[o+1] = lut[g*3+1]; px[o+2] = lut[g*3+2];
      }
      px[o+3] = 255;
    }
  }
  octx.putImageData(img, 0, 0);
  vctx.imageSmoothingEnabled = document.getElementById('smooth').checked;
  vctx.drawImage(off, 0, 0, view.width, view.height);
  const s = D.stats[f];
  document.getElementById('sf').textContent = (f + 1) + ' / ' + D.count;
  document.getElementById('st').textContent = s.t.toFixed(2);
  document.getElementById('sm').textContent = s.mass.toFixed(2);
  document.getElementById('sk').textContent = s.ke.toFixed(1);
  document.getElementById('sd').textContent = s.div.toExponential(1);
  document.getElementById('seek').value = f;
  cursor.setAttribute('x1', xs(f)); cursor.setAttribute('x2', xs(f));
}

function drawBar() {
  const bar = document.getElementById('bar'), b = bar.getContext('2d');
  for (let i = 0; i < 256; i++) {
    const g = Math.round(255 * Math.sqrt(i / 255));
    b.fillStyle = 'rgb(' + lut[g*3] + ',' + lut[g*3+1] + ',' + lut[g*3+2] + ')';
    b.fillRect(i, 0, 1, 14);
  }
  document.getElementById('smax').textContent = '\u2265 ' + D.scale.toFixed(2);
}

const svg = document.getElementById('chart'), NS = 'http://www.w3.org/2000/svg';
const xs = f => (D.count > 1 ? f / (D.count - 1) : 0) * 300;
function line(key, color) {
  const vals = D.stats.map(s => s[key]);
  const mx = Math.max(...vals) || 1;
  const p = document.createElementNS(NS, 'polyline');
  p.setAttribute('points', vals.map((v, i) => xs(i).toFixed(1) + ',' + (86 - 80 * v / mx).toFixed(1)).join(' '));
  p.setAttribute('fill', 'none'); p.setAttribute('stroke', color); p.setAttribute('stroke-width', '1.6');
  p.setAttribute('vector-effect', 'non-scaling-stroke');
  svg.appendChild(p);
}
line('mass', '#ff9f43'); line('ke', '#54a0ff');
const cursor = document.createElementNS(NS, 'line');
cursor.setAttribute('y1', 0); cursor.setAttribute('y2', 90);
cursor.setAttribute('stroke', '#e6e9ef'); cursor.setAttribute('stroke-opacity', '.5');
cursor.setAttribute('vector-effect', 'non-scaling-stroke');
svg.appendChild(cursor);

let frame = 0, playing = false, last = 0, acc = 0;
const seek = document.getElementById('seek'); seek.max = D.count - 1;
const playBtn = document.getElementById('play');
function setPlaying(p) { playing = p; playBtn.innerHTML = p ? '&#10074;&#10074; Pause' : '&#9654; Play'; }
playBtn.onclick = () => setPlaying(!playing);
document.getElementById('prev').onclick = () => { setPlaying(false); frame = (frame - 1 + D.count) % D.count; draw(frame); };
document.getElementById('next').onclick = () => { setPlaying(false); frame = (frame + 1) % D.count; draw(frame); };
seek.oninput = () => { frame = +seek.value; draw(frame); };
document.getElementById('cmap').onchange = e => { lut = MAPS[e.target.value]; drawBar(); draw(frame); };
document.getElementById('smooth').onchange = () => draw(frame);
document.addEventListener('keydown', e => { if (e.code === 'Space') { e.preventDefault(); setPlaying(!playing); } });
function tick(ts) {
  const speed = +document.getElementById('speed').value;
  if (playing) {
    acc += (ts - last) * speed * 30 / 1000;   // 30 frames per second at 1x
    if (acc >= 1) { frame = (frame + Math.floor(acc)) % D.count; acc -= Math.floor(acc); draw(frame); }
  }
  last = ts; requestAnimationFrame(tick);
}
Promise.all([unpack(D.frames), D.frames2 ? unpack(D.frames2) : null]).then(([b, b2]) => {
  bytes = b; bytes2 = b2;
  if (bytes2) {
    document.getElementById('cmap').disabled = true;
    document.getElementById('two').style.display = '';
  }
  drawBar(); draw(0); setPlaying(true); requestAnimationFrame(tick); })
  .catch(e => { document.getElementById('sub').textContent = 'could not decode frames: ' + e; });
</script>
</body>
</html>
"""
