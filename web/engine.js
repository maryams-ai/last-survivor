// WebGL2 renderer, sound and input for The Last Survivor.
// The game itself (AI, rules, HUD layout) is last_survivor.py, running in Pyodide through web/panda_shim.py.
"use strict";
const $ = id => document.getElementById(id);
const touch = matchMedia("(pointer:coarse)").matches;
if (touch) document.body.classList.add("touch");
const glc = $("gl"), hudc = $("hud"), gl = glc.getContext("webgl2", {antialias: false, alpha: false, powerPreference: "high-performance"});
const ctx = hudc.getContext("2d");
const FONT = '"Segoe UI","Noto Sans","Helvetica Neue",Arial,sans-serif';

// ---- scene ---------------------------------------------------------------------
const nodes = new Map(), meshes = new Map(), programs = {}, uniNames = [], uni = {};
let rootId = 0, hudId = 0, camId = 0, hudDirty = true, hmap = null, W = 1, H = 1, gw = 1, gh = 1, scale = touch ? 0.75 : 1;
const node = id => {
  let n = nodes.get(id);
  if (!n) nodes.set(id, n = {id, parent: null, kids: [], d: null, m: new Float32Array(16), prog: null});
  return n;
};
const bytes = p => { const b = p.getBuffer("u8"), a = b.data.slice(); b.release(); p.destroy && p.destroy(); return a; };
const doubles = p => { const b = p.getBuffer(), a = b.data.slice(); b.release(); p.destroy && p.destroy(); return a; };

const FLAT_V = `#version 300 es
precision highp float; in vec4 p3d_Vertex; in vec4 p3d_Color; uniform mat4 p3d_ModelViewProjectionMatrix; uniform vec4 p3d_ColorScale; out vec4 col;
void main(){ gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex; col = p3d_Color * p3d_ColorScale; }`;
const FLAT_F = `#version 300 es
precision highp float; in vec4 col; out vec4 frag; void main(){ frag = col; }`;
const ATTR = ["p3d_Vertex", "p3d_Normal", "p3d_Color", "p3d_MultiTexCoord0"];

function build(name, vs, fs) {
  const es = s => s.replace("#version 130", "#version 300 es\nprecision highp float; precision highp int; precision highp sampler2D;");
  const p = gl.createProgram();
  for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
    const o = gl.createShader(t); gl.shaderSource(o, es(s)); gl.compileShader(o);
    if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw Error(name + ": " + gl.getShaderInfoLog(o));
    gl.attachShader(p, o);
  }
  ATTR.forEach((a, i) => gl.bindAttribLocation(p, i, a));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw Error(name + ": " + gl.getProgramInfoLog(p));
  const loc = {};
  for (let i = 0, k = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < k; i++) {
    const n = gl.getActiveUniform(p, i).name; loc[n.replace("[0]", "")] = gl.getUniformLocation(p, n);
  }
  programs[name] = {p, loc};
}

const engine = {
  roots(r, h, c) { rootId = r; hudId = h; camId = c; },
  program: build,
  shader(id, name) { node(id).prog = name; },
  mesh(id, v, i, lines) {
    const vb = bytes(v), ib = bytes(i), f = new Float32Array(vb.buffer), vao = gl.createVertexArray(), b = [gl.createBuffer(), gl.createBuffer()];
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, b[0]); gl.bufferData(gl.ARRAY_BUFFER, vb, gl.STATIC_DRAW);
    [[3, 0], [3, 12], [4, 24], [2, 40]].forEach(([n, o], k) => { gl.enableVertexAttribArray(k); gl.vertexAttribPointer(k, n, gl.FLOAT, false, 48, o); });
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b[1]); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, ib, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
    for (let k = 0; k < f.length; k += 12) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], f[k + a]); hi[a] = Math.max(hi[a], f[k + a]); }
    const c = lo.map((x, a) => (x + hi[a]) / 2);
    meshes.set(id, {vao, b, n: lines ? f.length / 12 : ib.length / 4, lines, c, r: Math.hypot(hi[0] - c[0], hi[1] - c[1], hi[2] - c[2])});
  },
  freeMesh(id) { const m = meshes.get(id); if (m) { gl.deleteVertexArray(m.vao); m.b.forEach(b => gl.deleteBuffer(b)); meshes.delete(id); } },
  nodes(buf) {
    const a = doubles(buf);
    for (let k = 0; k < a.length; k += 21) {
      const n = node(a[k]), p = a[k + 1] ? node(a[k + 1]) : null;
      if (n.parent !== p) {
        if (n.parent) n.parent.kids.splice(n.parent.kids.indexOf(n), 1);
        n.parent = p; if (p) p.kids.push(n);
      }
      n.d = a.subarray(k, k + 21); local(n);
    }
    hudDirty = true;
  },
  remove(buf) {
    const drop = n => { nodes.delete(n.id); n.kids.forEach(drop); };
    for (const id of doubles(buf)) {
      const n = nodes.get(id); if (!n) continue;
      if (n.parent) n.parent.kids.splice(n.parent.kids.indexOf(n), 1);
      drop(n);
    }
  },
  uniformName(k, n) { uniNames[k] = n; },
  uniforms(buf) { const a = doubles(buf); for (let k = 0; k < a.length; k += 2 + a[k + 1]) uni[uniNames[a[k]]] = Float32Array.from(a.subarray(k + 2, k + 2 + a[k + 1])); },
  heightMap(data, w, h) {
    hmap = hmap || gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, hmap); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, w, h, 0, gl.RED, gl.UNSIGNED_BYTE, bytes(data));
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  },
  card(id, l, r, b, t) { node(id).card = [l, r, b, t]; },
  cardImage(id, data, w, h) {
    const a = bytes(data), c = document.createElement("canvas"), g = c.getContext("2d"), im = g.createImageData(w, h);
    c.width = w; c.height = h;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {       // BGRA, bottom row first
      const s = (y * w + x) * 4, d = ((h - 1 - y) * w + x) * 4;
      im.data[d] = a[s + 2]; im.data[d + 1] = a[s + 1]; im.data[d + 2] = a[s]; im.data[d + 3] = 255;
    }
    g.putImageData(im, 0, 0); node(id).img = c;
  },
  cardWindow(id, su, sv, ou, ov) { node(id).win = [su, sv, ou, ov]; hudDirty = true; },
  text(id, s) { node(id).text = JSON.parse(s); hudDirty = true; },
  play(name, v, b, r) { sound(name, v, b, r); },
  loop(name, v) { loopVol[name] = v; if (loops[name]) loops[name].gain.setTargetAtTime(v, ac.currentTime, 0.05); },
  wantMouse(on) { wantMouse = on; if (!on && document.pointerLockElement) document.exitPointerLock(); },
  quit() { location.reload(); },
};

// ---- matrices (column-major) -----------------------------------------------------
const R = Math.PI / 180;
function local(n) {
  const d = n.d, ch = Math.cos(d[6] * R), sh = Math.sin(d[6] * R), cp = Math.cos(d[7] * R), sp = Math.sin(d[7] * R), cr = Math.cos(d[8] * R), sr = Math.sin(d[8] * R);
  const x = d[9], y = d[10], z = d[11];
  n.l = [(ch * cr - sh * sp * sr) * x, (sh * cr + ch * sp * sr) * x, -cp * sr * x, 0, -sh * cp * y, ch * cp * y, sp * y, 0,
         (ch * sr + sh * sp * cr) * z, (sh * sr - ch * sp * cr) * z, cp * cr * z, 0, d[3], d[4], d[5], 1];
}
function mul(o, a, b) {
  for (let c = 0; c < 16; c += 4) for (let r = 0; r < 4; r++) o[c + r] = a[r] * b[c] + a[r + 4] * b[c + 1] + a[r + 8] * b[c + 2] + a[r + 12] * b[c + 3];
  return o;
}
const I = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), VP = new Float32Array(16), MVP = new Float32Array(16);

// ---- drawing ------------------------------------------------------------------------
let fbo = null, sceneTex, depth, quad;
function target() {
  gw = Math.max(320, Math.round(W * scale)); gh = Math.max(180, Math.round(H * scale));
  glc.width = gw; glc.height = gh;
  if (!fbo) { fbo = gl.createFramebuffer(); sceneTex = gl.createTexture(); depth = gl.createRenderbuffer(); }
  gl.bindTexture(gl.TEXTURE_2D, sceneTex);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gw, gh, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
  for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v);
  gl.bindRenderbuffer(gl.RENDERBUFFER, depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, gw, gh);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
  gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, sceneTex, 0);
  gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
}
function resize() {
  const dpr = Math.min(devicePixelRatio || 1, 2), gd = Math.min(dpr, touch ? 1 : 1.25);
  W = Math.round(innerWidth * gd); H = Math.round(innerHeight * gd);
  hudc.width = Math.round(innerWidth * dpr); hudc.height = Math.round(innerHeight * dpr);
  target(); hudDirty = true;
  if (shim) shim.resize(Math.max(innerWidth, 1), Math.max(innerHeight, 1));
}
let labels = [];
function setUniforms(pr) {
  for (const k in pr.loc) {
    const v = uni[k]; if (!v) continue;
    const l = pr.loc[k];
    v.length === 1 ? gl.uniform1f(l, v[0]) : v.length === 3 ? gl.uniform3fv(l, v) : gl.uniform4fv(l, v);
  }
}
function render() {
  const cam = nodes.get(camId), root = nodes.get(rootId);
  if (!cam || !cam.l || !uni.eye || !programs.post) return;
  // view = inverse of the camera; Panda looks along +Y with Z up
  const c = cam.l, r = [c[0], c[1], c[2]], f = [c[4], c[5], c[6]], u = [c[8], c[9], c[10]], e = [c[12], c[13], c[14]], dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const V = [r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, -dot(r, e), -dot(u, e), dot(f, e), 1];
  const t = Math.tan(36 * R), near = 0.08, far = 420, asp = innerWidth / innerHeight;
  mul(VP, [1 / t, 0, 0, 0, 0, asp / t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0], V);
  const lists = {sky: [], world: [], flat: [], clear: []};
  labels = [];
  const cosHalf = Math.hypot(t, t / asp, 1);
  (function walk(n, m, prog, s, alpha) {
    const d = n.d; if (!d || d[2] & 1) return;
    mul(n.m, m, n.l); prog = n.prog || prog; alpha = alpha || d[2] & 2;
    s = [s[0] * d[16], s[1] * d[17], s[2] * d[18], s[3] * d[19]];
    if (n.text && n.text.t) labels.push(n);
    const g = d[20] && meshes.get(d[20]);
    if (g) {
      const M = n.m, x = M[0] * g.c[0] + M[4] * g.c[1] + M[8] * g.c[2] + M[12] - e[0], y = M[1] * g.c[0] + M[5] * g.c[1] + M[9] * g.c[2] + M[13] - e[1], z = M[2] * g.c[0] + M[6] * g.c[1] + M[10] * g.c[2] + M[14] - e[2];
      const rad = g.r * Math.max(Math.hypot(M[0], M[1], M[2]), Math.hypot(M[4], M[5], M[6]), Math.hypot(M[8], M[9], M[10]));
      const along = x * f[0] + y * f[1] + z * f[2], dist = Math.hypot(x, y, z), side = Math.sqrt(Math.max(0, dist * dist - along * along));
      if (prog === "sky" || dist < rad || (along > -rad && side - rad * cosHalf < Math.max(0, along + rad) * Math.hypot(t, t / asp)))
        lists[alpha ? "clear" : prog].push({M, g, s, dist, prog});
    }
    for (const k of n.kids) walk(k, n.m, prog, s, alpha);
  })(root, I, "flat", [1, 1, 1, 1], 0);
  lists.world.sort((a, b) => a.dist - b.dist); lists.clear.sort((a, b) => b.dist - a.dist);

  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, gw, gh);
  gl.depthMask(true); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  gl.enable(gl.CULL_FACE); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
  gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, hmap);
  let now = null;
  const draw = o => {
    const pr = programs[o.prog];
    if (now !== pr) { now = pr; gl.useProgram(pr.p); setUniforms(pr); if (pr.loc.hmap) gl.uniform1i(pr.loc.hmap, 0); }
    gl.uniformMatrix4fv(pr.loc.p3d_ModelViewProjectionMatrix, false, mul(MVP, VP, o.M));
    if (pr.loc.p3d_ModelMatrix) gl.uniformMatrix4fv(pr.loc.p3d_ModelMatrix, false, o.M);
    if (pr.loc.p3d_ColorScale) gl.uniform4fv(pr.loc.p3d_ColorScale, o.s);
    gl.bindVertexArray(o.g.vao);
    o.g.lines ? gl.drawArrays(gl.LINES, 0, o.g.n) : gl.drawElements(gl.TRIANGLES, o.g.n, gl.UNSIGNED_INT, 0);
  };
  gl.disable(gl.DEPTH_TEST); gl.depthMask(false); gl.disable(gl.CULL_FACE); lists.sky.forEach(draw);
  gl.enable(gl.CULL_FACE); gl.enable(gl.DEPTH_TEST); gl.depthMask(true); lists.world.forEach(draw); lists.flat.forEach(draw);
  gl.enable(gl.BLEND); gl.depthMask(false); lists.clear.forEach(draw); gl.disable(gl.BLEND);

  gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, gw, gh); gl.disable(gl.DEPTH_TEST); gl.disable(gl.CULL_FACE);
  const po = programs.post; gl.useProgram(po.p); setUniforms(po); gl.bindTexture(gl.TEXTURE_2D, sceneTex); gl.uniform1i(po.loc.scene, 0);
  gl.uniformMatrix4fv(po.loc.p3d_ModelViewProjectionMatrix, false, I);
  if (!quad) {
    quad = gl.createVertexArray(); gl.bindVertexArray(quad); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 0, 0, 3, -1, 2, 0, -1, 3, 0, 2]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 16, 0);
    gl.enableVertexAttribArray(3); gl.vertexAttribPointer(3, 2, gl.FLOAT, false, 16, 8);
  }
  gl.bindVertexArray(quad); gl.drawArrays(gl.TRIANGLES, 0, 3); gl.bindVertexArray(null);
}

const css = (c, s) => `rgba(${c[0] * s[0] * 255 | 0},${c[1] * s[1] * 255 | 0},${c[2] * s[2] * 255 | 0},${c[3] * s[3]})`;
function wrapped(p) {
  if (p.lines && p.src === p.t) return p.lines;
  ctx.font = (p.bold ? "700 " : "400 ") + "100px " + FONT;
  const out = [];
  for (const para of p.t.split("\n")) {
    let line = "";
    if (p.wrap) for (const w of para.split(" ")) {
      const next = line ? line + " " + w : w;
      if (line && ctx.measureText(next).width > p.wrap * 100) { out.push(line); line = w; } else line = next;
    } else line = para;
    out.push(line);
  }
  p.src = p.t; p.width = Math.max(...out.map(l => ctx.measureText(l).width)) / 100;
  return p.lines = out;
}
function drawText(p, px, s) {                                 // origin = baseline of the first line, px = pixels per unit
  const L = wrapped(p), x0 = p.align === 2 ? -p.width / 2 : p.align === 1 ? -p.width : 0;
  if (p.card && p.margin) {
    const [l, r, b, t] = p.margin; ctx.fillStyle = css(p.card, s);
    ctx.fillRect((x0 - l) * px, (-0.95 - t) * px, (p.width + l + r) * px, (1.2 + (L.length - 1) * 1.325 + t + b) * px);
  }
  ctx.font = (p.bold ? "700 " : "400 ") + px + "px " + FONT; ctx.textAlign = ["left", "right", "center"][p.align];
  L.forEach((l, k) => {
    const y = k * 1.325 * px;
    if (p.shadow) { ctx.fillStyle = `rgba(0,0,0,${0.8 * s[3] * p.col[3]})`; ctx.fillText(l, 0.05 * px, y + 0.05 * px); }
    ctx.fillStyle = css(p.col, s); ctx.fillText(l, 0, y);
  });
}
let hadLabels = false;
function drawHud() {
  if (!hudDirty && !labels.length && !hadLabels) return;
  hudDirty = false; hadLabels = labels.length > 0;
  const w = hudc.width, h = hudc.height, k = h / 2;
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, w, h);
  for (const n of labels) {                                    // zombie states in the AI View
    const M = n.m, x = M[12], y = M[13], z = M[14], q = VP[3] * x + VP[7] * y + VP[11] * z + VP[15];
    if (q < 0.1) continue;
    const X = (VP[0] * x + VP[4] * y + VP[8] * z + VP[12]) / q, Y = (VP[1] * x + VP[5] * y + VP[9] * z + VP[13]) / q;
    ctx.setTransform(1, 0, 0, 1, (X + 1) * w / 2, (1 - Y) * h / 2);
    const px = 0.26 / q / Math.tan(36 * R) * w / 2; if (px > 4) drawText(n.text, px, n.d.subarray(16, 20));
  }
  (function walk(n, x, y, sx, sy, rot, s) {
    const d = n.d; if (!d || d[2] & 1) return;
    const c = Math.cos(rot), q = Math.sin(rot), px = d[3] * sx, py = d[5] * sy;
    x += px * c + py * q; y += -px * q + py * c; sx *= d[9]; sy *= d[11]; rot += d[8] * R;
    s = [s[0] * d[16], s[1] * d[17], s[2] * d[18], s[3] * d[19]];
    if (s[3] > 0.004) {
      ctx.setTransform(1, 0, 0, 1, w / 2 + x * k, h / 2 - y * k); if (rot) ctx.rotate(rot);
      if (n.card) {
        const [l, r, b, t] = n.card, X = l * sx * k, Y = -t * sy * k, ww = (r - l) * sx * k, hh = (t - b) * sy * k;
        if (n.img) {
          const [su, sv, ou, ov] = n.win || [1, 1, 0, 0], iw = n.img.width, ih = n.img.height;
          ctx.save(); ctx.beginPath(); ctx.rect(X, Y, ww, hh); ctx.clip(); ctx.imageSmoothingEnabled = false;
          ctx.drawImage(n.img, X - ou / su * ww, Y - (1 - ov - sv) / sv * hh, ww / su, hh / sv); ctx.restore();
        } else { ctx.fillStyle = css(d.subarray(12, 16), s); ctx.fillRect(X, Y, ww, hh); }
      }
      if (n.text && n.text.t) drawText(n.text, sy * k, s);
    }
    for (const g of n.kids) walk(g, x, y, sx, sy, rot, s);
  })(nodes.get(hudId), 0, 0, 1, 1, 0, [1, 1, 1, 1]);
}

// ---- sound --------------------------------------------------------------------------------
const ac = new (window.AudioContext || window.webkitAudioContext)(), clips = {}, loops = {}, loopVol = {};
const LOOPS = ["music_day", "music_night", "music_chase", "heli", "rain", "heart"];
const CLIPS = ["pistol", "shotgun", "axe", "hit", "groan0", "groan1", "groan2", "alert", "bite", "hurt", "step", "bang", "glass", "click", "pickup", "win"];
async function loadSound(n) {
  const b = await ac.decodeAudioData(await (await fetch(`web/audio/${n}.mp3`)).arrayBuffer());
  clips[n] = b;
  if (LOOPS.includes(n)) {
    const s = ac.createBufferSource(), g = loops[n] = ac.createGain();
    s.buffer = b; s.loop = true; g.gain.value = loopVol[n] || 0; s.connect(g).connect(ac.destination); s.start();
  }
}
function sound(n, v, bal, rate) {
  if (!clips[n] || ac.state !== "running") return;
  const s = ac.createBufferSource(), g = ac.createGain(); s.buffer = clips[n]; s.playbackRate.value = rate; g.gain.value = v; s.connect(g);
  if (ac.createStereoPanner) { const p = ac.createStereoPanner(); p.pan.value = Math.max(-1, Math.min(1, bal)); g.connect(p).connect(ac.destination); } else g.connect(ac.destination);
  s.start();
}
const wake = () => { if (ac.state !== "running") ac.resume(); };

// ---- input -----------------------------------------------------------------------------------
let shim = null, mode = "wait", wantMouse = false;
const KEYS = {ArrowUp: "arrow_up", ArrowDown: "arrow_down", ArrowLeft: "arrow_left", ArrowRight: "arrow_right", ShiftLeft: "shift", ShiftRight: "shift", ControlLeft: "control",
  ControlRight: "control", Space: "space", Enter: "enter", NumpadEnter: "enter", Escape: "escape", Tab: "tab", F1: "f1"};
const keyName = e => KEYS[e.code] || (/^Key[A-Z]$/.test(e.code) ? e.code[3].toLowerCase() : /^(Digit|Numpad)[1-3]$/.test(e.code) ? e.code.slice(-1) : null);
const press = (k, on) => { if (shim) shim.key(k, on); };
const held = new Set();
let lockLost = 0;
addEventListener("keydown", e => {
  wake(); const k = keyName(e); if (!k || e.altKey || e.metaKey) return;
  e.preventDefault(); if (e.repeat) return;
  if (k === "escape" && performance.now() - lockLost < 300) return;
  held.add(k); press(k, true);
});
addEventListener("keyup", e => { const k = keyName(e); if (k) { held.delete(k); press(k, false); } });
addEventListener("blur", () => { held.forEach(k => press(k, false)); held.clear(); press("mouse1", false); });
addEventListener("pointerdown", wake);
document.addEventListener("pointerlockchange", () => {     // Esc releases the mouse first, so treat it as Pause
  if (!document.pointerLockElement && wantMouse && mode === "play") { lockLost = performance.now(); press("escape", true); press("escape", false); }
});
glc.addEventListener("mousedown", e => {
  if (touch || e.button) return;
  if (mode === "play" && !document.pointerLockElement) { const p = glc.requestPointerLock(); if (p && p.catch) p.catch(() => {}); return; }
  press("mouse1", true);
});
addEventListener("mouseup", e => { if (!touch && !e.button) press("mouse1", false); });
addEventListener("mousemove", e => { if (shim && document.pointerLockElement) shim.look(e.movementX, e.movementY); });
addEventListener("contextmenu", e => e.preventDefault());

if (touch) {
  let look = null, gun = 0;
  glc.addEventListener("pointerdown", e => { look = {id: e.pointerId, x: e.clientX, y: e.clientY}; });
  glc.addEventListener("pointermove", e => { if (look && look.id === e.pointerId && shim) { shim.look((e.clientX - look.x) * 2.4, (e.clientY - look.y) * 2); look.x = e.clientX; look.y = e.clientY; } });
  for (const t of ["pointerup", "pointercancel"]) glc.addEventListener(t, () => { look = null; });
  for (const b of document.querySelectorAll("#pad button")) {
    const k = b.dataset.key;
    b.addEventListener("pointerdown", e => {
      e.preventDefault(); wake();
      if (b.dataset.hold) press(b.dataset.hold, b.classList.toggle("on"));
      else if ("weapon" in b.dataset) { gun = gun % 3 + 1; press(String(gun), true); press(String(gun), false); }
      else if (k === "continue") { const c = mode === "pause" ? "escape" : mode === "dead" ? "enter" : "r"; press(c, true); press(c, false); }
      else press(k, true);
    });
    for (const t of ["pointerup", "pointercancel", "pointerleave"]) b.addEventListener(t, () => { if (k && k !== "continue") press(k, false); });
  }
  const st = $("stick"), dot = st.firstElementChild;
  const move = e => {
    const r = st.getBoundingClientRect(); let x = (e.clientX - r.left) / r.width * 2 - 1, y = (e.clientY - r.top) / r.height * 2 - 1;
    const d = Math.max(1, Math.hypot(x, y)); x /= d; y /= d; dot.style.transform = `translate(${x * 34}px,${y * 34}px)`;
    press("w", y < -0.35); press("s", y > 0.35); press("a", x < -0.35); press("d", x > 0.35);
  };
  st.addEventListener("pointerdown", e => { st.setPointerCapture(e.pointerId); move(e); });
  st.addEventListener("pointermove", e => { if (st.hasPointerCapture(e.pointerId)) move(e); });
  for (const t of ["pointerup", "pointercancel"]) st.addEventListener(t, () => { dot.style.transform = ""; for (const k of "wasd") press(k, false); });
}

// ---- start ---------------------------------------------------------------------------------------
const say = (t, p) => { $("msg").textContent = t; $("bar").firstElementChild.style.width = p + "%"; return new Promise(r => setTimeout(r, 60)); };
const stats = window.stats = {frames: 0, py: 0, gl: 0, worst: 0, get mode() { return mode; }, get scale() { return scale; }};
let resized = false, last = 0, slow = 0, count = 0, pyT = 0;
function frame(t) {
  try {
    const dt = Math.min(0.05, (t - last) / 1000 || 0.016), gap = t - last; last = t;
    const a = performance.now(), m = shim.tick(dt), b = performance.now();
    if (m !== mode) { mode = m; $("pad").dataset.mode = m === "leaving" || m === "dying" ? "wait" : m; }
    if (resized) { resized = false; target(); }            // resizing clears the canvas, so do it just before drawing
    render(); drawHud();
    const c = performance.now(); stats.frames++; stats.py += b - a; stats.gl += c - b; stats.worst = Math.max(stats.worst, b - a);
    if (gap < 400) { slow += gap; pyT += b - a; count++; }
    if (count === 45) {                                    // lower the 3D resolution when the graphics card is the bottleneck
      const g = slow / count, p = pyT / count;
      if (g > 26 && p < g * 0.6 && scale > 0.4) { scale = Math.max(0.4, scale * 0.82); resized = true; }
      slow = pyT = count = 0;
    }
    requestAnimationFrame(frame);
  } catch (e) { fail(e); }
}
function fail(e) {
  console.error(e); $("load").style.display = "flex"; $("pad").dataset.mode = "wait";
  $("msg").textContent = "Sorry, the game could not run here. Please try the latest Chrome or Edge on a computer. (" + String(e.message || e).trim().split("\n").pop().slice(0, 160) + ")";
}
async function start() {
  if (gl) build("flat", FLAT_V, FLAT_F);
  if (!gl) throw Error("WebGL 2 is not available");
  await say("Downloading Python for the browser...", 10);
  const text = async f => { const r = await fetch(f); if (!r.ok) throw Error(f + " " + r.status); return r.text(); };
  const files = Promise.all([text("web/panda_shim.py"), text("last_survivor.py")]);
  const sounds = Promise.allSettled([...CLIPS, ...LOOPS].map(loadSound));
  const py = await loadPyodide();
  await say("Loading the maths library...", 45);
  await py.loadPackage("numpy");
  const [a, b] = await files;
  py.FS.writeFile("/home/pyodide/panda_shim.py", a); py.FS.writeFile("/home/pyodide/last_survivor.py", b);
  py.registerJsModule("web_engine", engine);
  await say("Building the city...", 75);
  py.runPython(`
import os, tempfile, sys
folder = os.path.join(tempfile.gettempdir(), "last_survivor_audio_v1")   # sounds are shipped as MP3, so skip making them
os.makedirs(folder, exist_ok=True); open(os.path.join(folder, "done"), "w").close()
import web_engine, panda_shim
panda_shim.install(web_engine)
import last_survivor
game = last_survivor.Game()`);
  const s = py.pyimport("panda_shim");
  if (touch) py.runPython("game.on_help()\ngame.s_keys.setText(\"\")\nfor n in (game.tl, game.tr, game.bl, game.br): n.setScale(1.3)");
  await say("Loading sounds...", 95); await sounds;
  shim = s; window.py = py;
  resize(); addEventListener("resize", resize);
  $("load").style.display = "none"; requestAnimationFrame(t => { last = t; frame(t); });
}
start().catch(fail);
