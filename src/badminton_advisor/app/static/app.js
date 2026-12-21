// Rally Read (badminton shot advisor) v2.2 - photo analysis + live 3-D playground (ES module, no build step)
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

const $ = (id) => document.getElementById(id);
// palette: hawk = your shot / target (shuttle-tube yellow), coral = opponent (tournament red), sky = you (kit blue)
const C = { hawk: 0xf2c230, coral: 0xe0393f, sky: 0x4a7cf0, chalk: 0xf7f5ee, mat: 0x1d6a4c, night: 0x2a211b, kitA: 0x2f5dd0, kitB: 0xd3313a };
const CSS = { hawk: "#f2c230", coral: "#e8453f", sky: "#5b8cff", chalk: "#f7f5ee" };
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const pct = (p) => (p == null || isNaN(p) ? "--" : `${Math.round(100 * p)}%`);
const cap = (s) => s.charAt(0).toUpperCase() + s.slice(1);

const S = {
  meta: null, mode: "photo", plan: null, vision: null, img: null, scale: 1, revealT: 0,
  shot: null, chosen: null, reply: null, recovery: null, view: "3d", swap: false, sampleId: null, file: null,
  play: { a: [3.0, 10.6], b: [3.4, 2.4], landing: [1.6, 12.4], type: "clear" },
};

// ------------------------------------------------------------------ API
let planSeq = 0, whatSeq = 0;
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch (e) { /* noop */ }
    throw new Error(typeof m === "string" ? m : JSON.stringify(m));
  }
  return r.json();
}
const settings = () => ({ accuracy: $("in-acc").value, level_override: $("in-level").value || null });

function throttle(fn, ms) {
  let last = 0, timer = null, args = null;
  return (...a) => {
    args = a;
    const now = performance.now();
    const run = () => { last = performance.now(); timer = null; fn(...args); };
    if (now - last >= ms) run();
    else if (!timer) timer = setTimeout(run, ms - (now - last));
  };
}

// ------------------------------------------------------------------ boot
async function init() {
  S.meta = await api("/api/meta");
  S.meta.accuracy_levels.forEach((l) => $("in-acc").add(new Option(cap(l), l, l === "advanced", l === "advanced")));
  S.meta.skill_levels.forEach((l) => $("in-level").add(new Option(cap(l), l)));
  S.meta.incoming_types.forEach((t) => $("in-type").add(new Option(S.meta.shot_labels[t] || t, t, t === "clear", t === "clear")));
  buildShotPick();
  buildThumbs();
  initThree();
  try { FX.init(); } catch (e) { console.warn("fx", e); }
  wireUI();
  moveSlider();
  // start on the upload / drop zone: no sample is loaded automatically
  requestAnimationFrame(loop);
}

function wireUI() {
  $("tab-photo").onclick = () => setMode("photo");
  $("tab-play").onclick = () => setMode("play");
  $("file").onchange = (e) => e.target.files[0] && loadFile(e.target.files[0]);
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
  $("photo").addEventListener("dragover", (e) => e.preventDefault());
  $("photo").addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
  $("v-3d").onclick = () => setView("3d");
  $("v-top").onclick = () => setView("top");
  $("replay").onclick = () => { anim.t0 = performance.now(); };
  $("in-acc").onchange = $("in-level").onchange = () => replan();
  $("in-type").onchange = () => { S.play.type = $("in-type").value; replan(); };
  $("in-side").onchange = () => { S.swap = $("in-side").value === "far"; if (S.file || S.sampleId) analyze(); };
}

function moveSlider() {
  const on = document.querySelector(".modes button.on");
  const sl = document.querySelector(".modes .slider");
  sl.style.width = `${on.offsetWidth}px`;
  sl.style.transform = `translateX(${on.offsetLeft - 4}px)`;
}

function setMode(m) {
  S.mode = m;
  document.body.classList.toggle("play", m === "play");
  $("tab-photo").classList.toggle("on", m === "photo");
  $("tab-play").classList.toggle("on", m === "play");
  $("tab-photo").setAttribute("aria-selected", m === "photo");
  $("tab-play").setAttribute("aria-selected", m === "play");
  moveSlider();
  resize3d();
  if (m === "play") playgroundPlan();
  else if (S.plan && S.planMode !== "photo" && (S.file || S.sampleId)) analyze();
}

function buildThumbs() {
  const t = $("thumbs");
  if (!t) return; // the example strip was removed from the page; nothing to build
  t.innerHTML = "";
  const list = [...S.meta.samples.filter((s) => s.kind === "real").slice(0, 10), ...S.meta.samples.filter((s) => s.kind === "synthetic")];
  list.forEach((s) => {
    const b = document.createElement("button");
    b.title = s.kind === "real" ? "Real broadcast frame (local test data)" : "Synthetic demo frame";
    b.innerHTML = `<img src="${s.url}" alt="" loading="lazy"><small>${s.kind === "real" ? "real" : "demo"}</small>`;
    b.onclick = () => { setMode("photo"); loadSample(s); };
    t.appendChild(b);
  });
}

function buildShotPick() {
  const box = $("shot-pick");
  box.innerHTML = "";
  const mk = (id, label) => {
    const b = document.createElement("button");
    b.textContent = label; b.dataset.shot = id || "";
    try { b.insertAdjacentHTML("afterbegin", glyph(id)); } catch (e) { /* decorative only */ }
    b.onclick = () => {
      S.shot = id;
      [...box.children].forEach((c) => c.classList.toggle("on", c === b));
      if (S.plan) whatif(S.chosen ? S.chosen.target : S.plan.chosen.target);
    };
    box.appendChild(b);
    return b;
  };
  mk(null, "Auto").classList.add("on");
  S.meta.shot_types.forEach((s) => mk(s, S.meta.shot_labels[s].replace(" (rush)", "").replace(" / lob", "")));
}

function refreshShotPick() {
  const per = (S.plan && S.plan.grid.per_type) || {};
  [...$("shot-pick").children].forEach((b) => { if (b.dataset.shot) b.disabled = !per[b.dataset.shot]; });
}

// ------------------------------------------------------------------ photo flow
function setImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => { S.img = im; res(im); }; im.onerror = rej; im.src = src; });
}
async function loadSample(s) {
  S.sampleId = s.id; S.file = null;
  await setImage(s.url);
  showPhoto();
  analyze();
}
async function loadFile(f) {
  S.file = f; S.sampleId = null;
  setMode("photo");
  await setImage(URL.createObjectURL(f));
  showPhoto();
  analyze();
}
function showPhoto() {
  $("drop").classList.add("hidden");
  $("photo").classList.remove("hidden");
  $("reject").classList.add("hidden");
}

const SCAN_STEPS = ["Reading the court…", "Finding both players…", "Spotting the shuttle…", "Clocking their stance…", "Working out the flight…"];
async function analyze() {
  const fd = new FormData();
  if (S.file) fd.append("file", S.file); else fd.append("sample_id", S.sampleId);
  fd.append("swap", S.swap ? "true" : "false");
  const st = settings();
  fd.append("accuracy", st.accuracy);
  if (st.level_override) fd.append("level_override", st.level_override);
  S.vision = null; S.revealT = 0;
  $("scan").classList.remove("hidden");
  let k = 0;
  $("scan-text").textContent = SCAN_STEPS[0];
  const iv = setInterval(() => { k = (k + 1) % SCAN_STEPS.length; $("scan-text").textContent = SCAN_STEPS[k]; }, 650);
  try {
    const out = await api("/api/analyze", { method: "POST", body: fd });
    S.vision = out.vision;
    S.scale = out.vision.scale || 1;
    S.revealT = performance.now();
    if (!out.plan) { showReject(out.vision.gate); setVerdictIdle(out.vision.gate); return; }
    S.planMode = "photo";
    setPlan(out.plan);
  } catch (e) {
    S.plan = null;
    showReject({ message: "Couldn't analyse this image", reasons: [String(e.message || e)] });
    setVerdictIdle({ message: "Couldn't analyse this image", reasons: [String(e.message || e)] });
  } finally {
    clearInterval(iv);
    $("scan").classList.add("hidden");
  }
}

function showReject(g) {
  const r = $("reject");
  r.innerHTML = `<div><h2>${g.message}</h2><ul>${(g.reasons || []).map((x) => `<li>${cap(x)}</li>`).join("")}</ul>
    <p class="muted">Try a broadcast-style frame that shows the whole court and both players.</p></div>`;
  r.classList.remove("hidden");
}
function setVerdictIdle(g) {
  $("verdict").classList.add("warn");
  $("v-head").textContent = g.message;
  $("v-sub").textContent = (g.reasons || []).map(cap).join(". ");
  setGauge(null);
}

// ------------------------------------------------------------------ planning
async function playgroundPlan() {
  const p = S.play;
  const seq = ++planSeq;
  try {
    const plan = await api("/api/plan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a_pos: p.a, b_pos: p.b, incoming: { type: p.type, landing: p.landing }, ...settings() }),
    });
    if (seq !== planSeq) return;
    S.planMode = "play";
    setPlan(plan);
  } catch (e) { console.error(e); }
}

async function replanFromState(a, b, landing) {
  // photo mode after a drag: keep the detected positions but use the user's edits
  const seq = ++planSeq;
  const inc = S.plan.incoming;
  try {
    const plan = await api("/api/plan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a_pos: a, b_pos: b, incoming: { type: inc.type in S.meta.shot_labels ? inc.type : null, landing },
        b_stance: S.plan.state.b_stance, ...settings() }),
    });
    if (seq !== planSeq) return;
    S.planMode = "photo-edit";
    setPlan(plan, true);
  } catch (e) { console.error(e); }
}

function replan() {
  if (S.mode === "play") return playgroundPlan();
  if (!S.plan) return;
  replanFromState(S.plan.a_pos, S.plan.b_pos, S.plan.incoming.landing);
}
const replanThrottled = throttle((a, b, l) => (S.mode === "play" ? playgroundPlan() : replanFromState(a, b, l)), 260);

async function whatif(target) {
  if (!S.plan) return;
  const seq = ++whatSeq;
  const st = S.plan.state;
  try {
    const w = await api("/api/whatif", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...st, target, shot: S.shot }),
    });
    if (seq !== whatSeq) return;
    S.chosen = w.chosen; S.reply = w.reply; S.recovery = w.recovery;
    updateDynamic();
    renderCards();
  } catch (e) { console.error(e); }
}
const whatifThrottled = throttle(whatif, 110);

function setPlan(plan, keepAnim = false) {
  S.plan = plan;
  S.chosen = plan.chosen; S.reply = plan.reply; S.recovery = plan.recovery;
  if (S.shot && plan.grid.per_type[S.shot]) { whatif(plan.chosen.target); }
  if (S.mode === "play") { S.play.a = plan.a_pos; S.play.b = plan.b_pos; S.play.landing = plan.incoming.landing; }
  refreshShotPick();
  updateScene();
  renderCards();
  if (!keepAnim) anim.t0 = performance.now();
}

// ------------------------------------------------------------------ cards
let gaugeShown = 0;
function setGauge(p) {
  const fg = $("g-fg");
  fg.style.strokeDashoffset = 314.16 * (1 - (p || 0));
  const from = gaugeShown, to = p == null ? 0 : p;
  const t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / 600);
    const v = from + (to - from) * (1 - Math.pow(1 - k, 3));
    $("g-val").textContent = p == null ? "--" : `${Math.round(100 * v)}%`;
    if (k < 1) requestAnimationFrame(step); else gaugeShown = to;
  };
  requestAnimationFrame(step);
  try { Flip.set(p == null ? null : Math.round(100 * p)); } catch (e) { /* decorative only */ }
}

function verdictText() {
  const v = S.plan.verdict;
  if (v.kind !== "play") return { head: v.headline, sub: v.detail, warn: true };
  const c = S.chosen;
  return {
    head: `${c.label} to the ${c.zone_name.replace("-", " ")}`,
    sub: `${S.plan.verdict.detail}${c.p_out > 0.15 ? ` Careful: ${pct(c.p_out)} of your attempts would land out.` : ""}`,
    warn: false,
  };
}

function renderCards() {
  const P = S.plan;
  if (!P) return;
  const vt = verdictText();
  $("verdict").classList.toggle("warn", vt.warn);
  $("v-head").textContent = vt.head;
  $("v-sub").textContent = vt.sub;
  setGauge(P.verdict.kind === "play" ? S.chosen.p_win : P.reach.p_reach);
  const inc = P.incoming, c = S.chosen, r = S.reply, rec = S.recovery;
  const story = [
    `${inc.label} from B, lands ${P.reach.landing_in ? "inside the lines" : "OUT"} after ${inc.time_to_land.toFixed(2)} s${{ shuttle: "", user: " (your landing)", at_b_racket: " (B is striking now: pro shot prior)" }[inc.evidence] ?? " (no shuttle seen: pro shot prior)"}`,
    `${c.label} to ${c.zone_name.replace("-", " ")}, ${pct(c.p_win)}`,
    r.top.length ? `${r.top[0].label} to your ${r.top[0].zone_name.replace("-", " ")} (${pct(r.top[0].prob)}); no return ${pct(r.no_return)}` : "-",
    `Move to ${rec.point[0].toFixed(1)}, ${rec.point[1].toFixed(1)} m (avg ${rec.expected_distance_to_reply_m} m to their reply)`,
  ];
  document.querySelectorAll("#story li").forEach((li, i) => { li.querySelector("p").textContent = story[i]; });

  const box = $("options");
  box.innerHTML = "";
  P.options.slice(0, 6).forEach((o) => {
    const b = document.createElement("button");
    b.className = "opt" + (o.shot === c.shot ? " sel" : "");
    b.innerHTML = `${glyph(o.shot)}<span class="nm"><b>${o.label}</b> <small>${o.zone_name}${o.attacking ? ", attacking" : ""}</small></span><span class="pw">${pct(o.p_win)}</span>
      <span class="meter"><i style="width:${(100 * o.p_win).toFixed(0)}%"></i></span>${CIRCLE}`;
    b.onclick = () => {
      S.shot = o.shot;
      [...$("shot-pick").children].forEach((x) => x.classList.toggle("on", x.dataset.shot === o.shot));
      whatif(o.target);
    };
    box.appendChild(b);
  });
  $("opt-note").textContent = `contact at ${P.contact[2].toFixed(1)} m`;

  const R = P.reach;
  $("reach").innerHTML = `<dt>Can you get there?</dt><dd>${R.reachable ? "Yes" : "No"} (${pct(R.p_reach)})</dd>
    <dt>Time to spare</dt><dd>${R.margin > -5 ? R.margin.toFixed(2) + " s" : "-"}</dd>
    <dt>Contact height</dt><dd>${P.contact[2].toFixed(2)} m</dd>
    <dt>Run</dt><dd>${R.move_m != null ? R.move_m.toFixed(1) + " m" : "-"}</dd>
    <dt>Landing</dt><dd>${P.incoming.landing.map((v) => v.toFixed(1)).join(", ")} m &plusmn;${Math.max(...P.incoming.landing_sd).toFixed(1)}</dd>`;
  const K = P.skill;
  $("lvl").textContent = K.level_used;
  $("levels").innerHTML = Object.entries(K.probabilities).map(([k, v]) =>
    `<div><span>${k}</span><span class="t"><i style="width:${(100 * v).toFixed(0)}%"></i></span><em>${pct(v)}</em></div>`).join("");
}

// ------------------------------------------------------------------ three.js scene
const W = (x, y, z = 0) => new THREE.Vector3(x - 3.05, z, y - 6.7);
let renderer, scene, cam3, camTop, controls, ray, groundPlane;
const G = {};
const anim = { t0: 0, segs: [] };

function initThree() {
  const host = $("three");
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  host.appendChild(renderer.domElement);
  scene = new THREE.Scene();
  scene.background = new THREE.Color(C.night);
  scene.fog = new THREE.Fog(C.night, 20, 46);
  cam3 = new THREE.PerspectiveCamera(42, 1, 0.1, 200);
  cam3.position.set(0, 9.5, 15.5);
  camTop = new THREE.OrthographicCamera(-5, 5, 8, -8, 0.1, 100);
  camTop.position.set(0, 30, 0);
  camTop.up.set(0, 0, -1);
  camTop.lookAt(0, 0, 0);
  controls = new OrbitControls(cam3, renderer.domElement);
  controls.target.set(0, 0, -0.8);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.47;
  controls.minDistance = 6; controls.maxDistance = 32;
  ray = new THREE.Raycaster();
  groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

  // warm sports-hall lighting: soft sky fill, warm bounce off the maple, one overhead key
  scene.add(new THREE.HemisphereLight(0xfff3dc, 0x7a5232, 1.15));
  const key = new THREE.DirectionalLight(0xfff1d6, 1.35);
  key.position.set(3, 14, 6);
  scene.add(key);
  // maple floor + green court mat + white lines + net
  const floorMat = new THREE.MeshStandardMaterial({ color: 0xd9ad74, roughness: 0.55 });
  try { floorMat.map = woodTexture(); floorMat.color.set(0xffffff); } catch (e) { /* plain floor */ }
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(60, 60), floorMat);
  floor.rotation.x = -Math.PI / 2; floor.position.y = -0.01; scene.add(floor);
  const mat = new THREE.Mesh(new THREE.PlaneGeometry(7.7, 15.6), new THREE.MeshStandardMaterial({ color: C.mat, roughness: 0.8 }));
  mat.rotation.x = -Math.PI / 2; mat.position.y = -0.005; scene.add(mat);
  const lineMat = new THREE.MeshBasicMaterial({ color: C.chalk });
  S.meta.court.lines.forEach(([a, b]) => {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const g = new THREE.Mesh(new THREE.PlaneGeometry(a[0] === b[0] ? 0.045 : len + 0.04, a[0] === b[0] ? len + 0.04 : 0.045), lineMat);
    g.rotation.x = -Math.PI / 2;
    g.position.copy(W((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0.004));
    scene.add(g);
  });
  const netMat = new THREE.MeshBasicMaterial({ color: 0x15191a, transparent: true, opacity: 0.6, side: THREE.DoubleSide, depthWrite: false });
  try { netMat.map = netTexture(); netMat.color.set(0xffffff); netMat.opacity = 0.95; netMat.alphaTest = 0.05; } catch (e) { /* plain net */ }
  const net = new THREE.Mesh(new THREE.PlaneGeometry(6.3, 0.76), netMat);
  net.position.copy(W(3.05, 6.7, 1.17)); scene.add(net);
  const tape = new THREE.Mesh(new THREE.BoxGeometry(6.3, 0.06, 0.03), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6 }));
  tape.position.copy(W(3.05, 6.7, 1.52)); scene.add(tape);
  const postMat = new THREE.MeshStandardMaterial({ color: 0x1f3b2e, roughness: 0.5, metalness: 0.2 });
  [-0.1, 6.2].forEach((x) => {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1.55, 12), postMat);
    post.position.copy(W(x, 6.7, 0.775)); scene.add(post);
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.24, 0.07, 20), postMat);
    foot.position.copy(W(x, 6.7, 0.035)); scene.add(foot);
  });

  // win-probability heat (B's half) and reply heat (A's half) as canvas textures
  G.heatCanvas = Object.assign(document.createElement("canvas"), { width: 16, height: 20 });
  G.heatTex = new THREE.CanvasTexture(G.heatCanvas);
  G.heatTex.magFilter = THREE.LinearFilter; G.heatTex.minFilter = THREE.LinearFilter;
  G.heat = new THREE.Mesh(new THREE.PlaneGeometry(5.18, 6.7), new THREE.MeshBasicMaterial({ map: G.heatTex, transparent: true, depthWrite: false }));
  try { G.heatTex.premultiplyAlpha = true; G.heat.material.premultipliedAlpha = true; } catch (e) { /* decorative only */ }
  G.heat.rotation.x = -Math.PI / 2; G.heat.position.copy(W(3.05, 3.35, 0.008)); scene.add(G.heat);
  G.repCanvas = Object.assign(document.createElement("canvas"), { width: 160, height: 200 });
  G.repTex = new THREE.CanvasTexture(G.repCanvas);
  G.rep = new THREE.Mesh(new THREE.PlaneGeometry(6.1, 6.7), new THREE.MeshBasicMaterial({ map: G.repTex, transparent: true, depthWrite: false }));
  try { G.repTex.premultiplyAlpha = true; G.rep.material.premultipliedAlpha = true; } catch (e) { /* decorative only */ }
  G.rep.rotation.x = -Math.PI / 2; G.rep.position.copy(W(3.05, 10.05, 0.009)); scene.add(G.rep);

  G.A = player(C.kitA, "YOU", true); G.B = player(C.kitB, "OPP", false); scene.add(G.A, G.B);
  G.target = ring(C.hawk, 0.32, "target"); G.landing = ring(C.coral, 0.26, "landing"); G.recov = ring(C.sky, 0.3, "recover");
  scene.add(G.target, G.landing, G.recov);
  G.ellipse = new THREE.Mesh(new THREE.CircleGeometry(1, 48), new THREE.MeshBasicMaterial({ color: C.coral, transparent: true, opacity: 0.16, depthWrite: false }));
  G.ellipse.rotation.x = -Math.PI / 2; scene.add(G.ellipse);
  G.cloud = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: C.coral, size: 0.07, transparent: true, opacity: 0.55 }));
  scene.add(G.cloud);
  G.inLine = line(C.coral, 0.9); G.shotLine = line(C.hawk, 1); G.repLine = line(C.coral, 0.9, true); G.recLine = line(C.sky, 0.9, true);
  scene.add(G.inLine, G.shotLine, G.repLine, G.recLine);
  G.contact = new THREE.Mesh(new THREE.SphereGeometry(0.09), new THREE.MeshBasicMaterial({ color: C.hawk }));
  G.contactStem = line(C.hawk, 0.4, true);
  scene.add(G.contact, G.contactStem);
  G.shuttle = shuttleMesh(); scene.add(G.shuttle);
  G.trailN = 40;
  const tg = new THREE.BufferGeometry();
  tg.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(G.trailN * 3), 3));
  const cols = new Float32Array(G.trailN * 3);
  for (let i = 0; i < G.trailN; i++) { const k = i / G.trailN; cols.set([k, k, k * 0.85], i * 3); }
  tg.setAttribute("color", new THREE.Float32BufferAttribute(cols, 3));
  G.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 }));
  G.trailPts = [];
  scene.add(G.trail);

  bindDrag();
  window.addEventListener("resize", resize3d);
  resize3d();
}

// stylised player: legs, shorts, kit shirt, head, racket raised on the right side; faces the net
function player(color, tag, near) {
  const g = new THREE.Group(), fig = new THREE.Group();
  const kit = new THREE.MeshStandardMaterial({ color, roughness: 0.55 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x1b201d, roughness: 0.75 });
  const skin = new THREE.MeshStandardMaterial({ color: 0xd9a77c, roughness: 0.7 });
  const white = new THREE.MeshStandardMaterial({ color: 0xf7f5ee, roughness: 0.5 });
  const leg = new THREE.CylinderGeometry(0.065, 0.055, 0.8, 10);
  [-1, 1].forEach((sd) => {
    const l = new THREE.Mesh(leg, skin); l.position.set(0.13 * sd, 0.42, 0); l.rotation.z = -0.13 * sd;
    const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.07, 0.25), white); shoe.position.set(0.18 * sd, 0.035, 0.04);
    fig.add(l, shoe);
  });
  const shorts = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.23, 0.26, 16), dark); shorts.position.y = 0.88;
  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.18, 0.56, 16), kit); torso.position.y = 1.28;
  const collar = new THREE.Mesh(new THREE.CylinderGeometry(0.11, 0.2, 0.06, 16), kit); collar.position.y = 1.58;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 14), skin); head.position.y = 1.74;
  const hair = new THREE.Mesh(new THREE.SphereGeometry(0.137, 20, 10, 0, Math.PI * 2, 0, Math.PI * 0.55), dark); hair.position.y = 1.755; hair.rotation.x = -0.25;
  const armGeo = new THREE.CylinderGeometry(0.045, 0.04, 0.56, 8);
  const armL = new THREE.Mesh(armGeo, skin); armL.position.set(-0.29, 1.27, 0.06); armL.rotation.set(0.35, 0, 0.3);
  const armR = new THREE.Mesh(armGeo, skin); armR.position.set(0.34, 1.73, 0); armR.rotation.z = -0.42;
  const racket = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.016, 0.42, 6), dark); shaft.position.y = 0.21;
  const frame = new THREE.Mesh(new THREE.TorusGeometry(0.1, 0.013, 6, 28), new THREE.MeshStandardMaterial({ color: color, roughness: 0.4 }));
  frame.scale.set(0.82, 1.15, 1); frame.position.y = 0.52;
  const strings = new THREE.Mesh(new THREE.CircleGeometry(0.096, 24), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.35, side: THREE.DoubleSide }));
  strings.scale.copy(frame.scale); strings.position.y = 0.52;
  racket.add(shaft, frame, strings);
  racket.position.set(0.45, 1.97, 0); racket.rotation.z = -0.3;
  fig.add(shorts, torso, collar, head, hair, armL, armR, racket);
  fig.rotation.y = near ? Math.PI : 0;
  const base = new THREE.Mesh(new THREE.RingGeometry(0.36, 0.43, 40), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.9, side: THREE.DoubleSide }));
  base.rotation.x = -Math.PI / 2; base.position.y = 0.012;
  g.add(fig, base);
  try { g.add(blobShadow(0.95, 0.45)); g.add(tagSprite(tag, color)); } catch (e) { /* decorative only */ }
  g.userData.base = base; g.userData.fig = fig;
  return g;
}
// court markers, chalk style: target = rings + cross ticks, landing = ring + X, recover = dashed ring
function ring(color, r, kind = "target") {
  const g = new THREE.Group();
  const mk = (geo, opacity = 1) => {
    const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity, depthWrite: false }));
    m.rotation.x = -Math.PI / 2; m.position.y = 0.02; g.add(m); return m;
  };
  if (kind === "recover") {
    for (let i = 0; i < 10; i++) mk(new THREE.RingGeometry(r * 0.8, r, 8, 1, (i / 10) * Math.PI * 2, Math.PI * 0.12));
    mk(new THREE.CircleGeometry(r * 0.18, 20));
  } else if (kind === "landing") {
    mk(new THREE.RingGeometry(r * 0.78, r, 48));
    [Math.PI / 4, -Math.PI / 4].forEach((a) => { const x = mk(new THREE.PlaneGeometry(r * 1.05, r * 0.14)); x.rotation.z = a; });
  } else {
    mk(new THREE.RingGeometry(r * 0.84, r, 56));
    mk(new THREE.RingGeometry(r * 0.46, r * 0.58, 48), 0.85);
    mk(new THREE.CircleGeometry(r * 0.15, 24));
    for (let i = 0; i < 4; i++) {
      const a = (i / 4) * Math.PI * 2, t = mk(new THREE.PlaneGeometry(r * 0.09, r * 0.4));
      t.rotation.z = a; t.position.set(Math.sin(a) * r * 1.32, 0.02, Math.cos(a) * r * 1.32);
    }
  }
  const halo = new THREE.Mesh(new THREE.RingGeometry(r, r * 1.1, 48), new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity: 0.5, depthWrite: false }));
  halo.rotation.x = -Math.PI / 2; halo.position.y = 0.02;
  g.add(halo);
  g.userData.halo = halo;
  return g;
}
function line(color, opacity, dashed = false) {
  const mat = dashed ? new THREE.LineDashedMaterial({ color, dashSize: 0.18, gapSize: 0.12, transparent: true, opacity })
    : new THREE.LineBasicMaterial({ color, transparent: true, opacity });
  const l = new THREE.Line(new THREE.BufferGeometry(), mat);
  l.userData.dashed = dashed;
  return l;
}
function setLine(l, pts) {
  l.geometry.dispose();
  l.geometry = new THREE.BufferGeometry().setFromPoints(pts);
  if (l.userData.dashed) l.computeLineDistances();
}
// shuttlecock: cork dome leads (+Y = flight direction), feather skirt trails; inner group spins
function shuttleMesh() {
  const g = new THREE.Group(), spin = new THREE.Group();
  const cork = new THREE.Mesh(new THREE.SphereGeometry(0.05, 18, 12, 0, Math.PI * 2, 0, Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0xdba45e, roughness: 0.8, emissive: 0x3a2410, emissiveIntensity: 0.4 }));
  cork.position.y = 0.012;
  const band = new THREE.Mesh(new THREE.CylinderGeometry(0.05, 0.05, 0.026, 18), new THREE.MeshStandardMaterial({ color: 0xd3313a, roughness: 0.6 }));
  const featherMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7, emissive: 0xffffff, emissiveIntensity: 0.28, side: THREE.DoubleSide });
  try { featherMat.map = featherTexture(); featherMat.alphaTest = 0.3; } catch (e) { /* plain skirt */ }
  const skirt = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.11, 0.18, 16, 1, true), featherMat);
  skirt.position.y = -0.1;
  const thread = new THREE.Mesh(new THREE.TorusGeometry(0.075, 0.005, 4, 24), new THREE.MeshBasicMaterial({ color: 0x3a3f3c }));
  thread.rotation.x = Math.PI / 2; thread.position.y = -0.085;
  spin.add(cork, band, skirt, thread);
  g.add(spin);
  g.scale.setScalar(1.25);
  g.userData.spin = spin;
  return g;
}
// ---- procedural textures (decorative; every caller falls back to a plain material)
function canvasTex(w, h, draw) {
  const cv = Object.assign(document.createElement("canvas"), { width: w, height: h });
  draw(cv.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(cv);
  if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
function woodTexture() {
  const t = canvasTex(512, 512, (x, w, h) => {
    const rows = 20, rh = h / rows;
    let seed = 7; const rnd = () => ((seed = (seed * 9301 + 49297) % 233280) / 233280);
    for (let r = 0; r < rows; r++) {
      let px = -rnd() * 260;
      while (px < w) {
        const len = 150 + rnd() * 230, tone = 0.9 + rnd() * 0.13;
        for (const off of [0, w]) {
          const x0 = px - off;
          x.fillStyle = `rgb(${Math.round(208 * tone)},${Math.round(164 * tone)},${Math.round(114 * tone)})`;
          x.fillRect(x0, r * rh, len, rh);
          for (let k = 0; k < 7; k++) {
            x.strokeStyle = `rgba(122,72,32,${0.05 + rnd() * 0.09})`; x.lineWidth = 0.6 + rnd() * 1.1;
            const y0 = r * rh + 2 + rnd() * (rh - 4), ph = rnd() * 6;
            x.beginPath(); x.moveTo(x0, y0);
            for (let s2 = 0; s2 <= len; s2 += 16) x.lineTo(x0 + s2, y0 + Math.sin(s2 * 0.025 + ph) * 1.3);
            x.stroke();
          }
          x.fillStyle = "rgba(82,46,18,0.35)"; x.fillRect(x0 + len - 1, r * rh, 1.5, rh);
        }
        px += len;
      }
      x.fillStyle = "rgba(82,46,18,0.32)"; x.fillRect(0, r * rh, w, 1.2);
    }
  });
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.repeat.set(16, 16);
  t.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy ? renderer.capabilities.getMaxAnisotropy() : 1);
  return t;
}
function netTexture() {
  const t = canvasTex(32, 32, (x, w, h) => {
    x.clearRect(0, 0, w, h);
    x.strokeStyle = "rgba(20,24,22,0.95)"; x.lineWidth = 3;
    x.strokeRect(0, 0, w, h);
  });
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(126, 15);
  return t;
}
function featherTexture() {
  const t = canvasTex(128, 64, (x, w, h) => {
    x.clearRect(0, 0, w, h);
    const n = 16, fw = w / n;
    for (let i = 0; i < n; i++) {
      x.fillStyle = i % 2 ? "#fbf8f0" : "#ece8dd";
      x.beginPath(); x.moveTo(i * fw, h); x.lineTo(i * fw, 10); x.quadraticCurveTo(i * fw + fw / 2, -4, (i + 1) * fw, 10); x.lineTo((i + 1) * fw, h); x.fill();
      x.strokeStyle = "rgba(90,90,80,0.5)"; x.lineWidth = 1; x.beginPath(); x.moveTo(i * fw + fw / 2, h); x.lineTo(i * fw + fw / 2, 6); x.stroke();
    }
    x.fillStyle = "rgba(60,60,55,0.7)"; x.fillRect(0, h * 0.58, w, 2);
  });
  t.wrapS = THREE.RepeatWrapping;
  t.flipY = false; // texture v=0 at the wide (trailing) rim so the scalloped tips sit at the back
  return t;
}
function blobShadow(size, opacity) {
  const tex = canvasTex(64, 64, (x) => {
    const gr = x.createRadialGradient(32, 32, 0, 32, 32, 32);
    gr.addColorStop(0, "rgba(30,18,8,1)"); gr.addColorStop(1, "rgba(30,18,8,0)");
    x.fillStyle = gr; x.fillRect(0, 0, 64, 64);
  });
  const m = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity, depthWrite: false }));
  m.rotation.x = -Math.PI / 2; m.position.y = 0.006;
  return m;
}
function tagSprite(text, color) {
  const hex = "#" + new THREE.Color(color).getHexString();
  const tex = canvasTex(128, 56, (x) => {
    x.fillStyle = hex; x.beginPath();
    if (x.roundRect) x.roundRect(8, 6, 112, 40, 8); else x.rect(8, 6, 112, 40);
    x.fill();
    x.beginPath(); x.moveTo(56, 46); x.lineTo(64, 55); x.lineTo(72, 46); x.fill();
    x.fillStyle = "#f7f5ee"; x.font = '800 30px "Big Shoulders Display", "Arial Narrow", sans-serif';
    x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(text, 64, 28);
  });
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthWrite: false }));
  sp.scale.set(0.8, 0.35, 1); sp.position.y = 2.5;
  return sp;
}

function resize3d() {
  const host = $("three");
  const w = host.clientWidth, h = host.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  cam3.aspect = w / h; cam3.updateProjectionMatrix();
  const aspect = w / h, halfH = 8.4, halfW = Math.max(halfH * aspect, 4.2);
  camTop.left = -halfW; camTop.right = halfW; camTop.top = halfH; camTop.bottom = -halfH;
  if (aspect < 0.55) { camTop.top = 4.4 / aspect; camTop.bottom = -4.4 / aspect; camTop.left = -4.4; camTop.right = 4.4; }
  camTop.updateProjectionMatrix();
}
function setView(v) {
  S.view = v;
  $("v-3d").classList.toggle("on", v === "3d");
  $("v-top").classList.toggle("on", v === "top");
  controls.enabled = v === "3d";
}
const activeCam = () => (S.view === "3d" ? cam3 : camTop);

// heat colour ramp: deep court -> hawk yellow
function heatColor(p) {
  const t = Math.max(0, Math.min(1, (p - 0.3) / 0.5));
  const a = [236, 186, 52], b = [246, 206, 70], c = [255, 249, 226];
  const mix = t < 0.85 ? a.map((v, i) => v + (b[i] - v) * (t / 0.85)) : b.map((v, i) => v + (c[i] - v) * ((t - 0.85) / 0.15));
  return `rgb(${mix.map(Math.round).join(",")})`;
}
function gridArray() {
  const g = S.plan.grid;
  return S.shot && g.per_type[S.shot] ? g.per_type[S.shot] : g.best;
}
function drawHeat() {
  const g = S.plan.grid, arr = gridArray(), cv = G.heatCanvas, ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  const nx = g.x.length, ny = g.y.length, cw = cv.width / nx, ch = cv.height / ny;
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    const p = arr[iy * nx + ix];
    if (p == null) continue;
    ctx.fillStyle = heatColor(p);
    ctx.globalAlpha = 0.02 + 0.62 * Math.pow(Math.max(0, Math.min(1, (p - 0.3) / 0.5)), 1.6);
    ctx.fillRect(ix * cw, iy * ch, cw, ch);
  }
  ctx.globalAlpha = 1;
  G.heatTex.needsUpdate = true;
}
function drawReply() {
  const r = S.reply, cv = G.repCanvas, ctx = cv.getContext("2d");
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (!r) return;
  r.zone_probs.forEach((p, z) => {
    const xy = r.zone_xy[z];
    if (!xy || !Number.isFinite(xy[0]) || p < 0.01) return;
    const px = (xy[0] / 6.1) * cv.width, py = ((xy[1] - 6.7) / 6.7) * cv.height;
    const rad = 26 + 70 * Math.sqrt(p);
    const gr = ctx.createRadialGradient(px, py, 0, px, py, rad);
    gr.addColorStop(0, `rgba(236,72,62,${Math.min(0.95, p * 2.2)})`);
    gr.addColorStop(1, "rgba(236,72,62,0)");
    ctx.fillStyle = gr;
    ctx.fillRect(0, 0, cv.width, cv.height);
  });
  G.repTex.needsUpdate = true;
}

function arcPts(path) { return path.map(([x, y, z]) => W(x, y, z)); }
function replyArc(from, to, shot) {
  const apex = { clear: 6, lift: 5.5, drop: 2.4, net_shot: 1.8, smash: 0, drive: 1.8, push: 1.7, net_kill: 0 }[shot] ?? 2.5;
  const h0 = { clear: 2.6, smash: 2.8, drop: 2.5, lift: 0.6, net_shot: 0.8 }[shot] ?? 1.4;
  const pts = [];
  for (let i = 0; i <= 40; i++) {
    const t = i / 40;
    const x = from[0] + (to[0] - from[0]) * t, y = from[1] + (to[1] - from[1]) * t;
    const z = apex <= 0 ? h0 * (1 - t) : Math.max(0, h0 * (1 - t) + 4 * apex * t * (1 - t));
    pts.push([x, y, Math.max(z, Math.abs(y - 6.7) < 0.3 ? 1.7 : 0)]);
  }
  return pts;
}

function updateScene() {
  const P = S.plan;
  if (!P) return;
  G.A.position.copy(W(...P.a_pos)); G.B.position.copy(W(...P.b_pos));
  const inc = P.incoming;
  setLine(G.inLine, arcPts(inc.traj));
  G.landing.position.copy(W(inc.landing[0], inc.landing[1]));
  const cov = inc.landing_cov;
  const sx = Math.sqrt(Math.max(cov[0][0], 0.01)), sy = Math.sqrt(Math.max(cov[1][1], 0.01));
  G.ellipse.scale.set(Math.min(3, 1.5 * sx), Math.min(4, 1.5 * sy), 1);
  const lm = inc.landing_mean || inc.landing;
  G.ellipse.position.copy(W(lm[0], lm[1], 0.012));
  const cloud = (inc.landing_cloud || []).filter((p) => Number.isFinite(p[0])).map((p) => W(p[0], p[1], 0.03));
  G.cloud.geometry.dispose(); G.cloud.geometry = new THREE.BufferGeometry().setFromPoints(cloud);
  const c = P.contact;
  G.contact.position.copy(W(c[0], c[1], c[2]));
  setLine(G.contactStem, [W(c[0], c[1], 0), W(c[0], c[1], c[2])]);
  updateDynamic();
}

function updateDynamic() {
  const P = S.plan, c = S.chosen;
  if (!P || !c) return;
  drawHeat(); drawReply();
  setLine(G.shotLine, arcPts(c.path));
  G.target.position.copy(W(c.target[0], c.target[1]));
  const top = S.reply.top[0];
  const repPts = top ? replyArc(c.target, top.landing, top.shot) : [];
  S.replyPath = repPts;
  setLine(G.repLine, arcPts(repPts));
  const rec = S.recovery.point, body = P.reach.body_xy || P.a_pos;
  G.recov.position.copy(W(rec[0], rec[1]));
  setLine(G.recLine, [W(body[0], body[1], 0.03), W(rec[0], rec[1], 0.03)]);
  buildTimeline();
}

// timeline: incoming flight -> our shot -> their reply -> recovery pause
function buildTimeline() {
  const P = S.plan, inc = P.incoming;
  const dt = inc.traj_dt || 0.05;
  const k = P.reach.index != null ? Math.min(inc.traj.length - 1, Math.round(P.reach.t / dt)) : inc.traj.length - 1;
  const start = Math.min(Math.round((inc.t_now || 0) / dt), k);
  const seg1 = inc.traj.slice(start, k + 1);
  const shotT = { smash: 0.45, net_kill: 0.4, drive: 0.6, push: 0.7, drop: 1.0, net_shot: 1.0, clear: 1.6, lift: 1.7 }[S.chosen.shot] || 1;
  const repT = 1.2;
  anim.segs = [
    { pts: seg1.length > 1 ? seg1 : inc.traj, dur: Math.max(0.5, (seg1.length - 1) * dt) * 1.25, step: 0 },
    { pts: S.chosen.path, dur: shotT * 1.25, step: 1 },
    { pts: S.replyPath.length ? S.replyPath : S.chosen.path, dur: repT * 1.25, step: 2 },
    { pts: null, dur: 1.4, step: 3 },
  ];
}
function samplePath(pts, f) {
  const n = pts.length - 1;
  const x = Math.max(0, Math.min(n, f * n)), i = Math.floor(x), t = x - i, a = pts[i], b = pts[Math.min(n, i + 1)];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
function animState(now) {
  if (!anim.segs.length) return null;
  const total = anim.segs.reduce((s, g) => s + g.dur, 0);
  let t = REDUCED ? total - 0.01 : ((now - anim.t0) / 1000) % total;
  for (const g of anim.segs) {
    if (t <= g.dur) return { seg: g, f: t / g.dur };
    t -= g.dur;
  }
  return null;
}

let lastStep = -1;
function loop(now) {
  requestAnimationFrame(loop);
  const st = animState(now);
  if (st && S.plan) {
    if (st.step !== lastStep) {
      document.querySelectorAll("#story li").forEach((li, i) => li.classList.toggle("live", i === st.seg.step));
      lastStep = st.seg.step;
    }
    if (st.seg.pts) {
      const p = samplePath(st.seg.pts, st.f);
      G.shuttle.visible = true;
      G.shuttle.position.copy(W(...p));
      const q = samplePath(st.seg.pts, Math.min(1, st.f + 0.02));
      const d = W(...q).sub(W(...p));
      if (d.lengthSq() > 1e-8) G.shuttle.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), d.normalize().negate());
      G.trailPts.push(W(...p));
      if (G.trailPts.length > G.trailN) G.trailPts.shift();
      // A runs to the intercept during the incoming flight, then to the recovery spot
      const P = S.plan, body = P.reach.body_xy || P.a_pos, rec = S.recovery.point;
      let ax = P.a_pos;
      if (st.seg.step === 0) ax = [P.a_pos[0] + (body[0] - P.a_pos[0]) * st.f, P.a_pos[1] + (body[1] - P.a_pos[1]) * st.f];
      else if (st.seg.step >= 1) { const f = st.seg.step === 1 ? st.f : 1; ax = [body[0] + (rec[0] - body[0]) * f, body[1] + (rec[1] - body[1]) * f]; }
      if (!dragging || dragging.key !== "A") G.A.position.copy(W(ax[0], ax[1]));
    } else {
      G.shuttle.visible = false;
      G.trailPts.length = 0;
    }
    const pos = G.trail.geometry.attributes.position;
    for (let i = 0; i < G.trailN; i++) {
      const v = G.trailPts[Math.max(0, G.trailPts.length - G.trailN + i)] || G.shuttle.position;
      pos.setXYZ(i, v.x, v.y, v.z);
    }
    pos.needsUpdate = true;
  }
  const pulse = REDUCED ? 1 : 1 + 0.18 * Math.sin(now / 260);
  [G.target, G.recov].forEach((r) => { r.userData.halo.scale.setScalar(pulse); r.userData.halo.material.opacity = 0.65 - 0.3 * (pulse - 1) / 0.18; });
  if (S.view === "3d") controls.update();
  renderer.render(scene, activeCam());
  drawPhoto(now, st);
}

// ------------------------------------------------------------------ dragging & hover on the court
let dragging = null;
function groundAt(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  const ndc = new THREE.Vector2(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(ndc, activeCam());
  const hit = new THREE.Vector3();
  if (!ray.ray.intersectPlane(groundPlane, hit)) return null;
  return [hit.x + 3.05, hit.z + 6.7];
}
function bindDrag() {
  const el = renderer.domElement;
  el.addEventListener("pointerdown", (ev) => {
    if (!S.plan) return;
    const g = groundAt(ev);
    if (!g) return;
    const P = S.plan;
    const handles = [["target", S.chosen.target], ["landing", P.incoming.landing], ["A", P.a_pos], ["B", P.b_pos]];
    let best = null;
    handles.forEach(([k, xy]) => { const d = Math.hypot(xy[0] - g[0], xy[1] - g[1]); if (d < 0.75 && (!best || d < best.d)) best = { key: k, d }; });
    if (!best) return;
    dragging = best;
    controls.enabled = false;
    el.setPointerCapture(ev.pointerId);
    $("drag-hint").style.opacity = 0.35;
  });
  el.addEventListener("pointermove", (ev) => {
    const g = groundAt(ev);
    if (!g || !S.plan) return;
    if (!dragging) return hover(ev, g);
    $("tip").classList.add("hidden");
    const P = S.plan;
    if (dragging.key === "target") {
      const t = [clamp(g[0], 0.3, 5.8), clamp(g[1], 0.05, 6.6)];
      G.target.position.copy(W(t[0], t[1]));
      const p = lookup(t);
      if (p != null) { setGauge(p); $("v-head").textContent = `${S.shot ? S.meta.shot_labels[S.shot] : "Best shot"} here`; }
      whatifThrottled(t);
    } else if (dragging.key === "landing") {
      const l = [clamp(g[0], -0.5, 6.6), clamp(g[1], 6.9, 14.6)];
      G.landing.position.copy(W(l[0], l[1]));
      if (S.mode === "play") S.play.landing = l;
      replanThrottled(P.a_pos, P.b_pos, l);
    } else {
      const xy = dragging.key === "A" ? [clamp(g[0], -0.3, 6.4), clamp(g[1], 6.95, 14.2)] : [clamp(g[0], -0.3, 6.4), clamp(g[1], -0.8, 6.45)];
      (dragging.key === "A" ? G.A : G.B).position.copy(W(...xy));
      if (S.mode === "play") S.play[dragging.key === "A" ? "a" : "b"] = xy;
      replanThrottled(dragging.key === "A" ? xy : P.a_pos, dragging.key === "B" ? xy : P.b_pos, P.incoming.landing);
    }
  });
  const end = () => { if (dragging) { try { FX.onDrop(dragging.key); } catch (e) { /* decorative only */ } dragging = null; controls.enabled = S.view === "3d"; $("drag-hint").style.opacity = 1; } };
  el.addEventListener("pointerup", end);
  el.addEventListener("pointerleave", () => $("tip").classList.add("hidden"));
}
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
function lookup(t) {
  const g = S.plan.grid, arr = gridArray();
  let ix = 0, iy = 0;
  g.x.forEach((v, i) => { if (Math.abs(v - t[0]) < Math.abs(g.x[ix] - t[0])) ix = i; });
  g.y.forEach((v, i) => { if (Math.abs(v - t[1]) < Math.abs(g.y[iy] - t[1])) iy = i; });
  return arr[iy * g.x.length + ix];
}
function hover(ev, g) {
  const tip = $("tip");
  if (g[1] < 6.7 && g[1] > 0 && g[0] > 0.46 && g[0] < 5.64) {
    const p = lookup(g);
    if (p != null) {
      const r = $("three").getBoundingClientRect(), wr = $("court-wrap").getBoundingClientRect();
      tip.style.left = `${ev.clientX - wr.left}px`; tip.style.top = `${ev.clientY - wr.top}px`;
      tip.textContent = `${S.shot ? S.meta.shot_labels[S.shot] : "Best shot"} here: ${pct(p)}`;
      tip.classList.remove("hidden");
      return;
    }
  }
  tip.classList.add("hidden");
}

// ------------------------------------------------------------------ photo overlay
function proj(P, x, y, z) {
  const u = P[0][0] * x + P[0][1] * y + P[0][2] * z + P[0][3];
  const v = P[1][0] * x + P[1][1] * y + P[1][2] * z + P[1][3];
  const w = P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3];
  return [u / w / S.scale, v / w / S.scale];
}
function drawPhoto(now, st) {
  if (S.mode !== "photo" || !S.img) return;
  const cv = $("photo-canvas"), ctx = cv.getContext("2d");
  if (cv.width !== S.img.naturalWidth) { cv.width = S.img.naturalWidth; cv.height = S.img.naturalHeight; }
  ctx.drawImage(S.img, 0, 0);
  const V = S.vision;
  if (!V || !V.camera) return;
  const lw = Math.max(1.5, cv.width / 700), age = (now - S.revealT) / 1000;
  const P = V.camera.P, pr = (x, y, z = 0) => proj(P, x, y, z);
  const path = (pts, col, width, alpha = 1, dash = null) => {
    ctx.save(); ctx.globalAlpha = alpha; ctx.strokeStyle = col; ctx.lineWidth = width; ctx.lineCap = "round";
    if (dash) ctx.setLineDash(dash);
    ctx.beginPath(); pts.forEach((p, i) => { const q = pr(p[0], p[1], p[2] || 0); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }); ctx.stroke(); ctx.restore();
  };
  // 1) court lines
  if (age > 0) {
    const a = Math.min(1, age / 0.4);
    S.meta.court.lines.forEach(([p, q]) => path([[p[0], p[1]], [q[0], q[1]]], "rgba(247,245,238,0.95)", lw * 1.2, a * 0.85));
  }
  // 2) players pop in
  [["A", CSS.sky, 0.35], ["B", CSS.coral, 0.55]].forEach(([n, col, t]) => {
    const p = V.players[n];
    if (!p || age < t) return;
    const k = Math.min(1, (age - t) / 0.25), [x1, y1, x2, y2] = p.bbox;
    const cx = (x1 + x2) / 2 / S.scale, cy = (y1 + y2) / 2 / S.scale, w = (x2 - x1) / S.scale * (0.6 + 0.4 * k), h = (y2 - y1) / S.scale * (0.6 + 0.4 * k);
    ctx.save(); ctx.globalAlpha = k; ctx.strokeStyle = col; ctx.lineWidth = lw * 1.4;
    ctx.strokeRect(cx - w / 2, cy - h / 2, w, h);
    ctx.fillStyle = col; ctx.font = `800 ${Math.round(lw * 10)}px "Big Shoulders Display", sans-serif`;
    ctx.fillText(n === "A" ? "YOU" : "OPPONENT", cx - w / 2, cy - h / 2 - lw * 3);
    ctx.restore();
  });
  // 3) shuttle detection pulse
  const sh = V.shuttle && V.shuttle.px;
  if (sh && age > 0.75) {
    const r = lw * (7 + 3 * Math.sin(now / 200));
    ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = lw * 1.5;
    ctx.beginPath(); ctx.arc(sh[0] / S.scale, sh[1] / S.scale, r, 0, 7); ctx.stroke(); ctx.restore();
  }
  const plan = S.plan;
  if (!plan || S.planMode === "play" || age < 1.0) return;
  const inc = plan.incoming;
  // 4) landing uncertainty, incoming arc, our shot, reply heat, recovery
  const lm = inc.landing_mean || inc.landing, cov = inc.landing_cov, sx = Math.sqrt(Math.max(cov[0][0], 0.01)), sy = Math.sqrt(Math.max(cov[1][1], 0.01));
  const ell = []; for (let i = 0; i <= 40; i++) { const a = (i / 40) * 2 * Math.PI; ell.push([lm[0] + 1.5 * sx * Math.cos(a), lm[1] + 1.5 * sy * Math.sin(a), 0]); }
  ctx.save(); ctx.fillStyle = "rgba(232,69,63,0.2)"; ctx.beginPath(); ell.forEach((p, i) => { const q = pr(...p); i ? ctx.lineTo(...q) : ctx.moveTo(...q); }); ctx.fill(); ctx.restore();
  path(inc.traj, CSS.coral, lw * 2, 0.9, [lw * 4, lw * 3]);
  const tl = pr(inc.landing[0], inc.landing[1]);
  ctx.save(); ctx.strokeStyle = CSS.coral; ctx.lineWidth = lw * 2; ctx.beginPath(); ctx.ellipse(tl[0], tl[1], lw * 9, lw * 4, 0, 0, 7); ctx.stroke(); ctx.restore();
  if (S.reply) S.meta.zones.hitter.forEach((z) => {
    const p = S.reply.zone_probs[z.id]; if (p < 0.03) return;
    const [x0, y0, x1, y1] = z.rect;
    ctx.save(); ctx.globalAlpha = Math.min(0.55, p * 1.5); ctx.fillStyle = "#e8453f";
    ctx.beginPath(); [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].forEach((q, i) => { const r = pr(q[0], q[1]); i ? ctx.lineTo(...r) : ctx.moveTo(...r); }); ctx.fill(); ctx.restore();
  });
  if (S.chosen) {
    ctx.save(); ctx.shadowColor = "rgba(0,0,0,0.55)"; ctx.shadowBlur = 6; path(S.chosen.path, CSS.hawk, lw * 2.8); ctx.restore();
    const t = pr(S.chosen.target[0], S.chosen.target[1]), pul = 1 + 0.2 * Math.sin(now / 260);
    ctx.save(); ctx.strokeStyle = CSS.hawk; ctx.lineWidth = lw * 2; ctx.beginPath(); ctx.ellipse(t[0], t[1], lw * 10 * pul, lw * 4.5 * pul, 0, 0, 7); ctx.stroke(); ctx.restore();
  }
  if (S.recovery) {
    const r = pr(S.recovery.point[0], S.recovery.point[1]), pul = 1 + 0.25 * Math.sin(now / 300);
    ctx.save(); ctx.strokeStyle = CSS.sky; ctx.lineWidth = lw * 2; ctx.setLineDash([lw * 3, lw * 2]);
    ctx.beginPath(); ctx.ellipse(r[0], r[1], lw * 11 * pul, lw * 5 * pul, 0, 0, 7); ctx.stroke();
    ctx.fillStyle = CSS.sky; ctx.font = `800 ${Math.round(lw * 9)}px "Big Shoulders Display", sans-serif`; ctx.fillText("RECOVER", r[0] + lw * 12, r[1]);
    ctx.restore();
  }
  // animated shuttle on the photo, synchronised with the 3-D timeline
  if (st && st.seg.pts) {
    const p = samplePath(st.seg.pts, st.f), q = pr(...p);
    ctx.save(); ctx.fillStyle = "#fffdf5"; ctx.shadowColor = "rgba(0,0,0,0.6)"; ctx.shadowBlur = 6;
    ctx.beginPath(); ctx.arc(q[0], q[1], lw * 3.2, 0, 7); ctx.fill(); ctx.restore();
  }
}

// test hook used by scripts/screenshot.py: screen position of the draggable target
window.__debugTarget = () => {
  if (!S.chosen) return null;
  const v = W(S.chosen.target[0], S.chosen.target[1]).project(activeCam());
  const r = renderer.domElement.getBoundingClientRect();
  return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height };
};

// ================================================================== decorative layer
// Everything below is presentation only. Each entry point is wrapped so that a failure here can
// never stop the analysis, the planner calls or the dragging above.

// ---- shot pictograms: side-on trajectory doodles (hitter on the left, net in the middle)
const GLYPHS = {
  clear: ["M5 11 Q24 -9 44 20", [44, 20]], lift: ["M17 19 Q28 -7 44 20", [44, 20]],
  drop: ["M5 8 Q18 1 30 20", [30, 20]], smash: ["M5 3 L35 20", [35, 20]],
  net_shot: ["M19 18 Q24 7 29 20", [29, 20]], net_kill: ["M20 7 L30 20", [30, 20]],
  drive: ["M5 12 Q24 9 43 14", [43, 14]], push: ["M15 12 Q24 9 34 20", [34, 20]],
};
function glyph(shot) {
  const g = GLYPHS[shot];
  if (!g) return "";
  const [x, y] = g[1];
  return `<svg class="glyph" viewBox="0 0 48 24" aria-hidden="true"><path class="fl" d="M2 21.5H46M24 21.5V13"/><path class="tr" d="${g[0]}"/>` +
    `<path class="x" d="M${x - 2.6} ${y - 2.6}l5.2 5.2m0 -5.2l-5.2 5.2"/></svg>`;
}
// red marker circle drawn around the chosen option's number
const CIRCLE = '<svg class="circ" viewBox="0 0 72 46" aria-hidden="true"><path d="M10 25 C7 11 27 4 44 5 C61 6 68 17 65 28 C61 40 35 43 19 38 C8 34 5 24 14 15"/></svg>';

// ---- umpire flip scoreboard: two or three flip cards that riffle towards the new number
const Flip = {
  el: null, cur: null, tgt: null, timer: null, str: "",
  init() { this.el = $("flip"); if (this.el) this.show("--", true); },
  set(v) {
    if (!this.el) return;
    this.tgt = v;
    if (!this.timer) this.tick();
  },
  tick() {
    this.timer = null;
    const tgt = this.tgt;
    let next = tgt;
    if (tgt != null && this.cur != null && !REDUCED) {
      const d = tgt - this.cur;
      const step = Math.sign(d) * Math.max(1, Math.ceil(Math.abs(d) / 6));
      next = Math.abs(d) <= Math.abs(step) ? tgt : this.cur + step;
    }
    const final = next === tgt;
    this.cur = next;
    this.show(next == null ? "--" : String(next).padStart(2, " "), REDUCED, final ? 170 : 70);
    if (!final) this.timer = setTimeout(() => this.tick(), 85);
  },
  card() {
    const c = document.createElement("span");
    c.className = "fc";
    c.innerHTML = '<span class="fc-t"><b></b></span><span class="fc-b"><b></b></span>';
    return c;
  },
  show(str, instant = false, half = 150) {
    if (str === this.str) return;
    const cards = this.el.children;
    if (cards.length !== str.length) {
      this.el.innerHTML = "";
      for (let i = 0; i < str.length; i++) this.el.appendChild(this.card());
      this.str = " ".repeat(str.length);
    }
    for (let i = 0; i < str.length; i++) {
      const o = this.str[i], n = str[i];
      if (o !== n) this.flipCard(cards[i], o, n, instant, half);
    }
    this.str = str;
  },
  flipCard(c, o, n, instant, half) {
    const top = c.querySelector(".fc-t b"), bot = c.querySelector(".fc-b b");
    c.querySelectorAll(".fc-ft, .fc-fb").forEach((x) => x.remove());
    clearTimeout(c._t);
    c.classList.toggle("blank", false);
    const txt = (ch) => (ch === " " ? "" : ch);
    if (instant) { top.textContent = txt(n); bot.textContent = txt(n); return; }
    top.textContent = txt(n);
    bot.textContent = txt(o);
    const ft = document.createElement("span"), fb = document.createElement("span");
    ft.className = "fc-ft"; fb.className = "fc-fb";
    ft.innerHTML = `<b>${txt(o)}</b>`; fb.innerHTML = `<b>${txt(n)}</b>`;
    ft.style.setProperty("--d", `${half}ms`); fb.style.setProperty("--d", `${half}ms`);
    c.append(ft, fb);
    c._t = setTimeout(() => { bot.textContent = txt(n); ft.remove(); fb.remove(); }, half * 2 + 30);
  },
};

// ---- sound (WebAudio, synthesised, off until the speaker is switched on) + court micro-interactions
const FX = {
  sound: false, had: null, ac: null, noise: null, ripples: [], lastSeg: -1, lastT0: -1, soundUntil: 0,
  restT: 0, squashT: 0, hopKey: null, hopT: 0,
  init() {
    try { Flip.init(); } catch (e) { console.warn("flip", e); }
    try { this.wireSound(); } catch (e) { console.warn("sound", e); }
    try { this.wireDropVeil(); } catch (e) { console.warn("veil", e); }
    try { this.initScene(); } catch (e) { console.warn("fx scene", e); }
    const tick = (t) => { requestAnimationFrame(tick); try { this.tick(t); } catch (e) { /* decorative only */ } };
    requestAnimationFrame(tick);
  },
  wireSound() {
    const b = $("sound");
    if (!b) return;
    b.addEventListener("click", () => {
      this.sound = !this.sound;
      b.setAttribute("aria-pressed", String(this.sound));
      b.title = `Sound effects (${this.sound ? "on" : "off"})`;
      if (this.sound) { this.ctx(); this.thwack(0.7); }
    });
    $("replay").addEventListener("click", () => { this.soundUntil = performance.now() + 9000; });
  },
  ctx() {
    if (!this.ac) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      this.ac = new AC();
      this.out = this.ac.createGain(); this.out.gain.value = 0.5; this.out.connect(this.ac.destination);
      const n = Math.floor(this.ac.sampleRate * 0.2);
      this.noise = this.ac.createBuffer(1, n, this.ac.sampleRate);
      const d = this.noise.getChannelData(0);
      for (let i = 0; i < n; i++) d[i] = Math.random() * 2 - 1;
    }
    if (this.ac.state === "suspended") this.ac.resume();
    return this.ac;
  },
  env(g, t, peak, dur) {
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(peak, t + 0.004);
    g.gain.exponentialRampToValueAtTime(0.0001, t + dur);
  },
  thwack(vol = 1) { // racket on shuttle: a bright noise crack, a low thump and a short string ping
    if (!this.sound) return;
    const ac = this.ctx(); if (!ac) return;
    const t = ac.currentTime;
    const src = ac.createBufferSource(); src.buffer = this.noise;
    const bp = ac.createBiquadFilter(); bp.type = "bandpass"; bp.frequency.value = 2600; bp.Q.value = 0.9;
    const g1 = ac.createGain(); this.env(g1, t, 0.75 * vol, 0.08);
    src.connect(bp).connect(g1).connect(this.out); src.start(t); src.stop(t + 0.12);
    const o = ac.createOscillator(); o.type = "sine";
    o.frequency.setValueAtTime(230, t); o.frequency.exponentialRampToValueAtTime(70, t + 0.08);
    const g2 = ac.createGain(); this.env(g2, t, 0.55 * vol, 0.1);
    o.connect(g2).connect(this.out); o.start(t); o.stop(t + 0.12);
    const p = ac.createOscillator(); p.type = "triangle"; p.frequency.value = 1320;
    const g3 = ac.createGain(); this.env(g3, t, 0.07 * vol, 0.07);
    p.connect(g3).connect(this.out); p.start(t); p.stop(t + 0.09);
  },
  tock(vol = 1) { // shuttle landing on the mat
    if (!this.sound) return;
    const ac = this.ctx(); if (!ac) return;
    const t = ac.currentTime;
    const o = ac.createOscillator(); o.type = "sine";
    o.frequency.setValueAtTime(760, t); o.frequency.exponentialRampToValueAtTime(380, t + 0.06);
    const g = ac.createGain(); this.env(g, t, 0.32 * vol, 0.12);
    o.connect(g).connect(this.out); o.start(t); o.stop(t + 0.14);
    const src = ac.createBufferSource(); src.buffer = this.noise;
    const lp = ac.createBiquadFilter(); lp.type = "lowpass"; lp.frequency.value = 1400;
    const g2 = ac.createGain(); this.env(g2, t, 0.25 * vol, 0.03);
    src.connect(lp).connect(g2).connect(this.out); src.start(t); src.stop(t + 0.05);
  },
  wireDropVeil() {
    const st = $("photo-stage"); let n = 0;
    const off = () => { n = 0; st.classList.remove("dragging"); };
    st.addEventListener("dragenter", () => { if (!$("photo").classList.contains("hidden")) { n++; st.classList.add("dragging"); } });
    st.addEventListener("dragleave", () => { n = Math.max(0, n - 1); if (!n) st.classList.remove("dragging"); });
    st.addEventListener("drop", off);
    window.addEventListener("dragend", off);
  },
  initScene() {
    G.shShadow = blobShadow(0.45, 0.4); scene.add(G.shShadow);
    G.rest = shuttleMesh(); G.rest.visible = false; scene.add(G.rest);
    G.restShadow = blobShadow(0.4, 0.35); G.restShadow.visible = false; scene.add(G.restShadow);
    for (let i = 0; i < 6; i++) {
      const m = new THREE.Mesh(new THREE.RingGeometry(0.86, 1, 56), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }));
      m.rotation.x = -Math.PI / 2; m.visible = false; scene.add(m);
      this.ripples.push({ m, t0: -1e9, size: 1 });
    }
  },
  ripple(pos, color, size = 1, delay = 0) {
    if (!pos || REDUCED) return;
    const r = this.ripples.reduce((a, b) => (a.t0 < b.t0 ? a : b));
    r.m.material.color.set(color); r.m.position.set(pos.x, 0.025, pos.z);
    r.t0 = performance.now() + delay; r.size = size;
  },
  onDrop(key) {
    const now = performance.now();
    if (key === "target") { this.squashT = now; this.ripple(G.target.position, C.hawk, 0.9); this.ripple(G.target.position, 0xffffff, 0.6, 110); this.thwack(0.8); }
    else if (key === "landing") { this.ripple(G.landing.position, C.coral, 0.8); this.tock(0.8); }
    else { this.hopKey = key; this.hopT = now; this.ripple((key === "A" ? G.A : G.B).position, key === "A" ? C.kitA : C.kitB, 0.7); this.tock(0.5); }
  },
  onStep(to, now) {
    const loud = now < this.soundUntil;
    const P = S.plan;
    if (!P) return;
    if (to === 1) { if (loud) this.thwack(1); }
    else if (to === 2) {
      if (S.chosen) this.ripple(W(S.chosen.target[0], S.chosen.target[1]), C.hawk, 0.85);
      if (loud) this.thwack(0.7);
    } else if (to === 3) {
      const path = S.replyPath && S.replyPath.length ? S.replyPath : null;
      if (path) {
        const end = path[path.length - 1], prev = path[Math.max(0, path.length - 4)];
        const at = W(end[0], end[1], 0);
        this.ripple(at, C.coral, 0.8);
        G.rest.position.copy(at); G.rest.userData.dir = new THREE.Vector3(end[0] - prev[0], 0, end[1] - prev[1]).normalize();
        G.rest.visible = true; G.restShadow.visible = true; G.restShadow.position.set(at.x, 0.008, at.z); this.restT = now;
      }
      if (loud) this.tock(1);
    }
  },
  tick(now) {
    if (!G.shuttle) return;
    // before the first plan the court is empty: no players or markers parked at the centre
    const has = !!S.plan;
    if (has !== this.had) {
      this.had = has;
      document.body.classList.toggle("no-plan", !has);
      [G.A, G.B, G.target, G.landing, G.recov, G.ellipse, G.contact, G.cloud].forEach((o) => { if (o) o.visible = has; });
    }
    if (!has) G.shuttle.visible = false;
    // shuttle spins about its flight axis; a soft shadow follows it across the mat
    if (!REDUCED && G.shuttle.userData.spin) G.shuttle.userData.spin.rotation.y += 0.32;
    if (G.shShadow) {
      G.shShadow.visible = G.shuttle.visible && !!S.plan && !!anim.segs.length;
      if (G.shShadow.visible) {
        const h = G.shuttle.position.y;
        G.shShadow.position.set(G.shuttle.position.x, 0.007, G.shuttle.position.z);
        G.shShadow.scale.setScalar(0.6 + 0.12 * h);
        G.shShadow.material.opacity = Math.max(0.06, 0.42 - 0.05 * h);
      }
    }
    // rally beats -> sounds, ripples, the shuttle coming to rest
    const st = S.plan ? animState(now) : null;
    if (st) {
      if (anim.t0 !== this.lastT0) {
        const total = anim.segs.reduce((a, g) => a + g.dur, 0);
        if (this.lastT0 !== -1) this.soundUntil = Math.max(this.soundUntil, anim.t0 + total * 1000);
        this.lastT0 = anim.t0; this.lastSeg = st.seg.step;
      } else if (st.seg.step !== this.lastSeg) {
        this.lastSeg = st.seg.step;
        this.onStep(st.seg.step, now);
      }
      if (st.seg.step !== 3 && G.rest.visible) { G.rest.visible = false; G.restShadow.visible = false; }
    }
    if (G.rest && G.rest.visible) {
      const t = (now - this.restT) / 1000, dir = G.rest.userData.dir || new THREE.Vector3(0, 0, 1);
      const hop = REDUCED ? 0 : 0.32 * Math.exp(-5 * t) * Math.abs(Math.sin(9 * t));
      G.rest.position.y = 0.075 + hop;
      const lie = new THREE.Vector3(dir.x, -0.5 - 1.5 * Math.exp(-6 * t), dir.z).normalize();
      G.rest.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), lie);
    }
    // ripples spreading out on the mat
    this.ripples.forEach((r) => {
      const k = (now - r.t0) / 750;
      r.m.visible = k >= 0 && k < 1;
      if (r.m.visible) { r.m.scale.setScalar(r.size * (0.15 + 1.2 * (1 - Math.pow(1 - k, 2)))); r.m.material.opacity = 0.85 * (1 - k); }
    });
    // target "thwack": squash on drop, then spring back
    if (this.squashT && G.target) {
      const k = (now - this.squashT) / 520;
      if (k >= 1 || REDUCED) { G.target.scale.set(1, 1, 1); this.squashT = 0; }
      else { const a = 0.38 * Math.exp(-5 * k) * Math.cos(16 * k); G.target.scale.set(1 + a, 1, 1 + a); }
    }
    // a player dropped somewhere new does a little hop
    if (this.hopKey) {
      const k = (now - this.hopT) / 600, fig = (this.hopKey === "A" ? G.A : G.B).userData.fig;
      if (k >= 1 || REDUCED || !fig) { if (fig) fig.position.y = 0; this.hopKey = null; }
      else fig.position.y = 0.28 * Math.exp(-4 * k) * Math.abs(Math.sin(10 * k));
    }
  },
};

init();
