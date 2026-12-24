// Your Badminton Coach v6 - photo analysis and the Playground (ES module, no build step).
// Photo mode draws the advice straight onto the user's own frame and lets them drag the target on it.
// The 3D court with the figures is only used by the Playground. The "Match video" mode lives in video.js.
import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";
import { levelSlider, levelText, debounce } from "./levels.js?v=6.0";

const $ = (id) => document.getElementById(id);
// one palette for the whole product: shuttle yellow = your shot, red = opponent, blue = you, mat green = brand
const C = { shuttle: 0xf2c230, opp: 0xc8372d, you: 0x1f5fbf, line: 0xffffff, mat: 0x1f7a56, ink: 0x16231c };
const CSS = { shuttle: "#f2c230", shuttleLight: "#fff3c4", opp: "#c8372d", oppLight: "#ff6a5c", you: "#1f5fbf", ink: "#16231c", soft: "#5d6b63", rule: "#dfe4e0" };
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const FONT = '"Schibsted Grotesk", "Helvetica Neue", Arial, sans-serif';
const pct = (p) => (p == null || isNaN(p) ? "--" : `${Math.round(100 * p)}%`);
const in100 = (p) => Math.round(100 * p);
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const zone = (z) => (z || "").replace("-", " ");
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const TARGET_BOX = { x0: 0.3, x1: 5.8, y0: 0.05, y1: 6.6 }; // the opponent's half, where your shot can land

const S = {
  meta: null, mode: "photo", plan: null, planMode: null, vision: null, img: null, scale: 1,
  shot: null, chosen: null, reply: null, recovery: null, view: "3d", swap: false, file: null, sampleId: null,
  dragT: null, picked: false, arcT0: 0, dirty: true, H: null, Hinv: null,
  play: { a: [3.0, 10.6], b: [3.4, 2.4], landing: [1.6, 12.4], type: "clear" },
  // skill levels, 0 = beginner .. 3 = professional; opp = null means "our estimate from their stance"
  levels: { you: 2.0, opp: null }, lv: { you: null, opp: null }, analyzeSeq: 0,
};

// ------------------------------------------------------------------ API
let planSeq = 0, whatSeq = 0;
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch (e) { /* not json */ }
    throw new Error(typeof m === "string" ? m : JSON.stringify(m));
  }
  return r.json();
}
const settings = () => ({ you_level: S.levels.you, opp_level: S.levels.opp });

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
  initLevels();
  S.meta.incoming_types.forEach((t) => $("in-type").add(new Option(S.meta.shot_labels[t] || t, t, t === "clear", t === "clear")));
  buildShotPick();
  initThree();
  wireUI();
  wirePhotoDrag();
  wireFlatCourt();
  requestAnimationFrame(loop);
  window.__rallySetMode = setMode;
  document.dispatchEvent(new CustomEvent("rally:ready"));
}

function wireUI() {
  $("tab-photo").onclick = () => setMode("photo");
  $("tab-play").onclick = () => setMode("play");
  $("tab-video").onclick = () => setMode("video");
  $("file").onchange = (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) loadFile(f); };
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, () => drop.classList.remove("over")));
  drop.addEventListener("drop", (e) => { e.preventDefault(); if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
  // dropping a new file on the analysed photo replaces it
  const st = $("photo"); let n = 0;
  const off = () => { n = 0; st.classList.remove("dragging"); };
  st.addEventListener("dragenter", (e) => { if (S.mode !== "photo" || !e.dataTransfer.types.includes("Files")) return; n++; st.classList.add("dragging"); });
  st.addEventListener("dragleave", () => { n = Math.max(0, n - 1); if (!n) st.classList.remove("dragging"); });
  st.addEventListener("dragover", (e) => e.preventDefault());
  st.addEventListener("drop", (e) => { e.preventDefault(); off(); if (S.mode === "photo" && e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]); });
  window.addEventListener("dragend", off);
  // a file dropped anywhere else on the page works too (photo or video, picked by type)
  window.addEventListener("dragover", (e) => { if (e.dataTransfer && [...(e.dataTransfer.types || [])].includes("Files")) e.preventDefault(); });
  window.addEventListener("drop", (e) => {
    if (e.defaultPrevented || !e.dataTransfer || !e.dataTransfer.files[0]) return;
    e.preventDefault(); off();
    loadFile(e.dataTransfer.files[0]);
  });
  $("v-3d").onclick = () => setView("3d");
  $("v-top").onclick = () => setView("top");
  $("replay").onclick = () => { anim.t0 = performance.now(); };
  $("in-type").onchange = () => { S.play.type = $("in-type").value; replan(); };
  const side = (far) => {
    if (S.swap === far) return;
    S.swap = far;
    [["side-near", !far], ["side-far", far]].forEach(([id, on]) => { $(id).classList.toggle("on", on); $(id).setAttribute("aria-pressed", String(on)); });
    if (S.file || S.sampleId) analyze();
  };
  $("side-near").onclick = () => side(false);
  $("side-far").onclick = () => side(true);
  window.addEventListener("resize", () => { S.dirty = true; resize3d(); });
}

// ------------------------------------------------------------------ skill levels: two number lines, live advice
function initLevels() {
  const live = debounce(() => levelsChanged(), 260);
  S.lv.you = levelSlider($("lvl-you"), {
    id: "in-you", label: "Your level", hideLabel: true, who: "you", value: S.levels.you,
    onInput: (v) => { S.levels.you = v; live(); },
  });
  S.lv.you.setNote("How fast you move, how accurately you hit, and which demanding shots we suggest.");
  S.lv.opp = levelSlider($("lvl-opp"), {
    id: "in-opp", label: "Opponent's level", hideLabel: true, who: "opp", value: 2,
    onInput: (v) => { S.levels.opp = v; live(); },
    onReset: () => { S.levels.opp = null; levelsChanged(); },
  });
}
function levelsChanged() {
  if (S.mode === "play") return playgroundPlan();
  if (S.mode !== "photo" || !S.plan) return;
  // the photo is analysed again with the new levels (the server caches the vision step, so only the planning runs)
  analyze({ quiet: true });
}
function syncLevels() {
  const L = S.plan && S.plan.levels;
  if (!L || !S.lv.opp) return;
  const photo = S.planMode === "photo";
  const est = L.opponent_estimate;
  const hasEst = photo && S.plan.skill && S.plan.skill.evidence && S.plan.skill.evidence !== "no evidence";
  S.lv.opp.setEstimate(hasEst ? est : null, hasEst
    ? `The mark is our estimate from their stance: ${levelText(est).toLowerCase()}.`
    : photo ? "We couldn't read their stance, so it starts at advanced." : "Set how good the opponent is.");
  if (S.levels.opp == null) S.lv.opp.set(L.opponent);
  S.lv.you.set(L.you);
}

function setMode(m) {
  const prev = S.mode;
  S.mode = m;
  document.body.classList.toggle("play", m === "play");
  document.body.classList.toggle("video", m === "video");
  ["photo", "play", "video"].forEach((k) => {
    const t = $(`tab-${k}`);
    t.classList.toggle("on", m === k);
    t.setAttribute("aria-selected", String(m === k));
  });
  // the video mode is a separate module; never let it break the photo mode or the Playground
  try {
    if (m === "video") window.RallyVideo && window.RallyVideo.show();
    else if (prev === "video") window.RallyVideo && window.RallyVideo.hide();
  } catch (e) { console.warn("video mode", e); }
  if (m === "video") return;
  if (m === "play" && S.planMode !== "play") { S.plan = null; S.planMode = null; }
  syncHero();
  if (m === "play") playgroundPlan();
  else {
    // back to the photo: restore its own analysis (the Playground replaced S.plan)
    if (S.photoPlan) { S.planMode = "photo"; setPlan(S.photoPlan, true); }
    else { S.plan = null; renderEmpty(); }
  }
}

// which hero is showing: the drop zone, the photo, or the 3D court
function syncHero() {
  const play = S.mode === "play";
  const hasPhoto = !!S.img;
  $("drop").classList.toggle("hidden", play || hasPhoto);
  $("photo").classList.toggle("hidden", !play && !hasPhoto);
  $("up-photo-label").textContent = hasPhoto ? "Upload another photo" : "Upload a photo";
  if (!S.plan || play) $("drag-hint").textContent = play ? "Drag the players, the red landing mark or the yellow ring." : "Drag the yellow ring to try another spot.";
  document.body.classList.toggle("no-plan", !S.plan);
  requestAnimationFrame(() => { resize3d(); S.dirty = true; });
}
function renderEmpty() {
  document.body.classList.add("no-plan");
  syncHero();
}

function buildShotPick() {
  const box = $("shot-pick");
  box.innerHTML = "";
  const mk = (id, label) => {
    const b = document.createElement("button");
    b.type = "button"; b.textContent = label; b.dataset.shot = id || "";
    b.setAttribute("aria-pressed", String(!id));
    b.onclick = () => pickShot(id);
    box.appendChild(b);
    return b;
  };
  mk(null, "Any").classList.add("on");
  S.meta.shot_types.forEach((s) => mk(s, S.meta.shot_labels[s].replace(" (rush)", "").replace(" / lob", "")));
}
function pickShot(id, target) {
  S.shot = id;
  S.picked = !!id || !!target;
  [...$("shot-pick").children].forEach((c) => { const on = (c.dataset.shot || null) === (id || null); c.classList.toggle("on", on); c.setAttribute("aria-pressed", String(on)); });
  if (!S.plan) return;
  if (target) return whatif(target);
  if (!id) { S.picked = false; S.chosen = S.plan.chosen; S.reply = S.plan.reply; S.recovery = S.plan.recovery; startArc(); renderAll(); return; }
  // best spot for that shot type, from the plan's per-type grid
  const g = S.plan.grid, arr = g.per_type[id];
  let best = null;
  if (arr) arr.forEach((p, i) => { if (p != null && (!best || p > best.p)) best = { p, i }; });
  const t = best ? [g.x[best.i % g.x.length], g.y[Math.floor(best.i / g.x.length)]] : S.chosen.target;
  whatif(t, true);
}
function refreshShotPick() {
  const per = (S.plan && S.plan.grid.per_type) || {};
  const wait = isWait();
  [...$("shot-pick").children].forEach((b) => { b.disabled = wait || (b.dataset.shot ? !per[b.dataset.shot] : false); });
}

// ------------------------------------------------------------------ photo flow
function setImage(src) {
  return new Promise((res, rej) => { const im = new Image(); im.onload = () => { S.img = im; res(im); }; im.onerror = rej; im.src = src; });
}
const VIDEO_RE = /\.(mp4|mov|m4v|webm|mkv|avi)$/i;
const IMAGE_RE = /\.(jpe?g|png|webp|heic|heif|avif|gif|bmp|tiff?)$/i;
function photoError(msg) {
  const el = $("drop-err");
  if (el) { el.textContent = msg; el.classList.toggle("hidden", !msg); }
  // a photo is already showing (the drop zone is hidden): say it on the photo instead
  if (msg && S.img && S.mode === "photo") {
    const rj = $("reject");
    rj.innerHTML = `<h2>We couldn't open that file</h2><p>${msg.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" }[c]))}</p><label class="btn" for="file">Choose another photo</label>`;
    rj.classList.remove("hidden");
  }
}
// Anything the browser can decode (HEIC on Safari, AVIF, WebP, GIF, BMP, TIFF on Safari) is drawn to a
// canvas and sent as a JPEG, so the server only ever sees formats OpenCV reads. JPEG and PNG go as they are.
async function toUploadable(f, im) {
  if (/^image\/(jpeg|png)$/i.test(f.type) || (!f.type && /\.(jpe?g|png)$/i.test(f.name))) return f;
  const c = document.createElement("canvas");
  c.width = im.naturalWidth; c.height = im.naturalHeight;
  c.getContext("2d").drawImage(im, 0, 0);
  const blob = await new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
  if (!blob) throw new Error("encode");
  return new File([blob], (f.name || "photo").replace(/\.[^.]+$/, "") + ".jpg", { type: "image/jpeg" });
}
async function loadFile(f) {
  photoError("");
  if ((f.type && f.type.startsWith("video/")) || VIDEO_RE.test(f.name || "")) { setMode("video"); try { window.RallyVideo && window.RallyVideo.upload(f); } catch (e) { console.warn(e); } return; }
  if (!(f.type && f.type.startsWith("image/")) && !IMAGE_RE.test(f.name || "")) {
    if (S.mode !== "photo") setMode("photo");
    photoError(`"${f.name}" isn't a photo or a video we can read. Use a JPEG, PNG, HEIC, WebP or AVIF image.`);
    return;
  }
  if (S.mode !== "photo") setMode("photo");
  const prevImg = S.img;
  let im;
  try { im = await setImage(URL.createObjectURL(f)); }
  catch (e) {
    S.img = prevImg; syncHero();
    photoError(`This browser can't open "${f.name}". ${/\.(heic|heif)$/i.test(f.name || "") ? "HEIC photos open in Safari; in other browsers, export the photo as JPEG first." : "Save it as a JPEG or PNG and try again."}`);
    return;
  }
  try { S.file = await toUploadable(f, im); }
  catch (e) { S.file = f; }
  S.sampleId = null; S.photoPlan = null;
  S.plan = null; S.vision = null; S.H = null;
  S.levels.opp = null;
  $("photo").style.setProperty("--ar", (S.img.naturalWidth / S.img.naturalHeight).toFixed(4));
  $("reject").classList.add("hidden");
  syncHero();
  analyze();
}

async function analyze(opt = {}) {
  const fd = new FormData();
  if (S.file) fd.append("file", S.file); else fd.append("sample_id", S.sampleId);
  fd.append("swap", S.swap ? "true" : "false");
  fd.append("you_level", String(S.levels.you));
  if (S.levels.opp != null) fd.append("opp_level", String(S.levels.opp));
  const seq = ++S.analyzeSeq;
  window.__ybcPhotoSeq = seq;
  if (opt.quiet) {
    // levels changed: keep everything on screen, swap in the new advice when it arrives
    document.body.classList.add("updating");
    try {
      const out = await api("/api/analyze", { method: "POST", body: fd });
      if (seq !== S.analyzeSeq || S.mode !== "photo" || !out.plan) return;
      S.photoPlan = out.plan;
      S.planMode = "photo";
      setPlan(out.plan, true);
    } catch (e) { console.error(e); }
    finally { if (seq === S.analyzeSeq) document.body.classList.remove("updating"); window.__ybcPhotoDone = seq; }
    return;
  }
  S.vision = null; S.plan = null; S.photoPlan = null; S.H = null; S.dirty = true;
  document.body.classList.add("no-plan");
  $("reject").classList.add("hidden");
  $("scan").classList.remove("hidden");
  $("verdict").classList.add("hidden"); $("alts").classList.add("hidden");
  try {
    const out = await api("/api/analyze", { method: "POST", body: fd });
    if (seq !== S.analyzeSeq) return;
    S.vision = out.vision;
    S.scale = out.vision.scale || 1;
    setHomography();
    if (!out.plan) { showReject(out.vision.gate); return; }
    S.planMode = "photo";
    S.photoPlan = out.plan;
    S.shot = null; S.picked = false;
    [...$("shot-pick").children].forEach((c) => c.classList.toggle("on", !c.dataset.shot));
    setPlan(out.plan);
  } catch (e) {
    showReject({ message: "We couldn't analyse this image", reasons: [String(e.message || e)] });
  } finally {
    $("scan").classList.add("hidden");
    window.__ybcPhotoDone = seq;   // test hook: the last finished analysis
  }
}

function showReject(g) {
  S.plan = null;
  document.body.classList.add("no-plan");
  $("verdict").classList.add("hidden"); $("alts").classList.add("hidden");
  const r = $("reject");
  const reasons = (g.reasons || []).map((x) => `<li>${esc(cap(x))}</li>`).join("");
  r.innerHTML = `<h2>${esc(g.message || "This doesn't look like a badminton rally")}</h2>${reasons ? `<ul>${reasons}</ul>` : ""}
    <p class="small">Use a frame that shows the whole court and both players, like a TV broadcast or a phone filming from behind the baseline.</p>
    <label class="btn" for="file">Choose another photo</label>`;
  r.classList.remove("hidden");
  S.dirty = true;
}

// ------------------------------------------------------------------ planning
// one Playground plan in flight at a time; a drag queues only the latest positions
let planBusy = false, planAgain = false;
async function playgroundPlan() {
  if (planBusy) { planAgain = true; return; }
  planBusy = true; planAgain = false;
  try { await playgroundPlanOnce(); } finally {
    planBusy = false;
    if (planAgain && S.mode === "play") playgroundPlan();
  }
}
async function playgroundPlanOnce() {
  const p = S.play;
  const seq = ++planSeq;
  try {
    const plan = await api("/api/plan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a_pos: p.a, b_pos: p.b, incoming: { type: p.type, landing: p.landing }, ...settings() }),
    });
    if (seq !== planSeq || S.mode !== "play") return;
    const again = !!S.plan && S.planMode === "play";
    S.planMode = "play";
    setPlan(plan, again);
  } catch (e) { console.error(e); }
}
async function replanFromState(a, b, landing) {
  // photo mode after a settings change: keep the detected positions
  const seq = ++planSeq;
  const inc = S.plan.incoming;
  try {
    const plan = await api("/api/plan", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ a_pos: a, b_pos: b, incoming: { type: inc.type in S.meta.shot_labels ? inc.type : null, landing },
        b_stance: S.plan.state.b_stance, ...settings() }),
    });
    if (seq !== planSeq) return;
    S.planMode = "photo";
    S.photoPlan = plan;
    setPlan(plan, true);
  } catch (e) { console.error(e); }
}
function replan() {
  if (S.mode === "play") return playgroundPlan();
  if (!S.plan) return;
  replanFromState(S.plan.a_pos, S.plan.b_pos, S.plan.incoming.landing);
}
const replanThrottled = throttle((a, b, l) => (S.mode === "play" ? playgroundPlan() : replanFromState(a, b, l)), 260);

async function whatif(target, arc = false) {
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
    S.picked = true;
    if (arc) startArc();
    updateDynamic();
    renderAll();
  } catch (e) { console.error(e); }
}
const whatifThrottled = throttle(whatif, 110);

function setPlan(plan, quiet = false) {
  S.plan = plan;
  S.chosen = plan.chosen; S.reply = plan.reply; S.recovery = plan.recovery;
  S.picked = false;
  if (S.shot && plan.grid.per_type[S.shot]) pickShot(S.shot);
  document.body.classList.remove("no-plan");
  $("verdict").classList.remove("hidden"); $("alts").classList.toggle("hidden", isWait());
  refreshShotPick();
  syncLevels();
  updateScene();
  renderAll();
  if (!quiet) { anim.t0 = performance.now(); startArc(); }
  syncHero();
}
function startArc() { S.arcT0 = performance.now(); S.dirty = true; }

// ------------------------------------------------------------------ words: the call, like a coach would say it
const VERB = { smash: "Smash it", clear: "Clear it", drop: "Drop it", lift: "Lift it", net_shot: "Play a net shot", net_kill: "Kill it at the net", drive: "Drive it", push: "Push it" };
const WHERE = {
  "front-left": "short to the left", "front-centre": "short down the middle", "front-right": "short to the right",
  "mid-left": "to the left side", "mid-centre": "into the middle", "mid-right": "to the right side",
  "rear-left": "deep to the left corner", "rear-centre": "deep down the middle", "rear-right": "deep to the right corner",
};
const lc = (s) => (s || "").toLowerCase().replace(" / lob", "").replace(" (rush)", "");
const article = (w) => (/^[aeiou]/i.test(w) ? "an" : "a");
function coachSentence(c, P) {
  const verb = VERB[c.shot] || cap(lc(c.label));
  const where = WHERE[c.zone_name] || `to the ${zone(c.zone_name)}`;
  const d = Math.hypot(c.target[0] - P.b_pos[0], c.target[1] - P.b_pos[1]);
  const tail = d >= 2.6 ? ", away from them" : d <= 1.1 && (c.shot === "smash" || c.shot === "drive") ? ", straight at their body" : "";
  return `${verb} ${where}${tail}.`;
}
const isWait = () => !!(S.plan && S.plan.verdict && S.plan.verdict.kind === "wait" && S.plan.wait && S.planMode === "photo");
function waitWords() {
  const P = S.plan, w = P.wait, sh = w.their_shots || [], top = sh[0];
  const list = sh.map((o, i) => `${i ? "" : ""}${article(lc(o.label))} ${lc(o.label)} to your ${zone(o.zone_name)} (${in100(o.prob)} in 100)`);
  const said = list.length > 1 ? `${list.slice(0, -1).join(", ")} or ${list[list.length - 1]}` : list[0] || "";
  const unclear = P.phase && P.phase.phase === "unclear";
  return {
    warn: false, wait: true, kickerCard: "Opponent to play", call: "Get ready in the middle",
    head: P.verdict.headline,
    kicker: unclear ? "We couldn't find the shuttle in this photo, so we won't guess where it's going." : "The shuttle is on their side: they haven't played their shot yet.",
    sub: `${said ? `From there they most often play ${said}. ` : ""}The dashed ring is where pros stand when the opponent strikes from that spot.`,
    p: top ? top.prob : null, pLabel: top ? `${lc(top.label)} next` : "", meter: top ? `Chance their next shot is ${article(lc(top.label))} ${lc(top.label)}` : "",
  };
}
function verdictWords() {
  if (isWait()) return waitWords();
  const P = S.plan, v = P.verdict, c = S.chosen, inc = P.incoming, R = P.reach;
  if (v.kind === "net") return { warn: true, call: "Leave it", head: "Leave it. Their shot is going into the net.", sub: "Stay ready; there's no need to play it.", kicker: "", p: R.p_reach, pLabel: "reach chance" };
  if (v.kind === "leave") return { warn: true, call: "Let it go", head: "Let it go. It's likely to land out.", sub: `The predicted landing is outside the singles lines: about ${in100(inc.p_out)} in 100 of shots like this land out.`, kicker: "", p: R.p_reach, pLabel: "reach chance" };
  if (v.kind === "unreachable") return { warn: true, call: "Defend it", head: "You can't reach this cleanly, so defend.", sub: `You'd be about ${Math.abs(R.margin).toFixed(2)} s late even at full pro speed. Get the racket to it and play it high.`, kicker: "", p: R.p_reach, pLabel: "reach chance" };
  const label = lc(c.label);
  const kicker = `${cap(article(lc(inc.label)))} ${lc(inc.label)} is coming to you. You can reach it about ${P.contact[2].toFixed(1)} m up, with ${Math.max(0, R.margin).toFixed(1)} s to spare.`;
  const others = P.options.filter((o) => o.shot !== c.shot);
  const second = others[0];
  let sub = `From here, pros who played that shot won the rally <strong>${in100(c.p_win)} times in 100</strong>.`;
  if (S.picked && c.shot !== P.chosen.shot) sub += ` Our pick was ${article(lc(P.chosen.label))} ${lc(P.chosen.label)} to the ${zone(P.chosen.zone_name)}, at ${in100(P.chosen.p_win)} in 100.`;
  else if (S.picked) sub += ` Our pick in that spot was ${in100(P.chosen.p_win)} in 100.`;
  else if (second && P.chosen.p_win - second.p_win <= 0.06) {
    // several shots are about as good: say so rather than pushing one
    const third = others[1] && P.chosen.p_win - others[1].p_win <= 0.06 ? others[1] : null;
    const list = [P.chosen, second, third].filter(Boolean).map((o) => `${lc(o.label)} (${in100(o.p_win)}%)`);
    sub = `Several good options here: ${list.slice(0, -1).join(", ")} or ${list[list.length - 1]}. Pros who played the ${label} from here won the rally <strong>${in100(c.p_win)} times in 100</strong>.`;
  } else if (second) sub += ` ${cap(article(lc(second.label)))} ${lc(second.label)} to the ${zone(second.zone_name)} is the next best choice, at ${in100(second.p_win)}.`;
  if (c.p_out > 0.15) sub += ` Careful: about ${in100(c.p_out)} in 100 of your attempts would land out.`;
  return {
    warn: false, call: `${c.label.replace(" / lob", "")} to the ${zone(c.zone_name)}`, head: coachSentence(c, P), sub, kicker,
    p: c.p_win, pLabel: "win chance",
    meter: S.picked ? `Win chance for ${article(label)} ${label} to the spot you picked` : `Win chance for the recommended ${label}`,
  };
}

function setGauge(p) {
  $("g-val").textContent = p == null ? "--" : pct(p);
  $("g-fg").style.width = `${p == null ? 0 : (100 * p).toFixed(1)}%`;
}

function renderAll() {
  const P = S.plan;
  if (!P) return;
  const w = verdictWords();
  $("verdict").classList.toggle("warn", w.warn);
  $("verdict").classList.toggle("wait", !!w.wait);
  $("cc-kicker").textContent = w.wait ? w.kickerCard : w.warn ? "The call" : S.picked ? "Your pick" : "Your best shot";
  const dn = S.planMode === "photo" && P.doubles_note;
  $("drag-hint").textContent = dn ? P.doubles_note : w.wait ? "No shot for you yet: let it come to your side." : (S.mode === "play" ? "Drag the players, the red landing mark or the yellow ring." : "Drag the yellow ring to try another spot.");
  $("drag-hint").classList.toggle("note", !!dn);
  document.body.classList.toggle("photo-wait", !!w.wait);
  const eh = document.querySelector(".explore h2.photo-only");
  if (eh) eh.textContent = w.wait ? "Where their shot will probably go" : "Try another spot";
  $("cc-call").textContent = w.call;
  $("cc-pct-label").textContent = w.pLabel;
  $("v-kicker").textContent = w.kicker;
  $("v-kicker").hidden = !w.kicker;
  $("v-head").textContent = w.head;
  $("v-sub").innerHTML = w.sub;
  $("meter-label").textContent = w.meter || "Chance you get to it in time";
  setGauge(w.p);
  renderOptions();
  renderReply();
  renderRecovery();
  renderDetails();
  drawFlatCourt();
  S.dirty = true;
}

function renderOptions() {
  const P = S.plan, c = S.chosen;
  if (isWait()) {
    const sh = P.wait.their_shots || [];
    $("options").innerHTML = sh.map((o) => `<tr class="theirs"><td>Their ${esc(lc(o.label))}, <span class="zone">to your ${esc(zone(o.zone_name))}</span></td><td class="p">${pct(o.prob)}</td></tr>`).join("");
    $("alt-list").innerHTML = "";
    $("alts").classList.add("hidden");
    return;
  }
  const rows = P.options.slice(0, 5);
  $("options").innerHTML = rows.map((o, i) => `<tr class="${o.shot === c.shot ? "best" : ""}" data-i="${i}" tabindex="0" role="button" aria-label="${esc(o.label)} to the ${esc(zone(o.zone_name))}, ${pct(o.p_win)} win chance">
    <td>${esc(o.label.replace(" / lob", ""))}, <span class="zone">${esc(zone(o.zone_name))}</span></td><td class="p">${pct(o.p_win)}</td></tr>`).join("");
  $("options").querySelectorAll("tr").forEach((tr) => {
    const o = rows[Number(tr.dataset.i)];
    const go = () => pickShot(o.shot, o.target);
    tr.onclick = go;
    tr.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); go(); } };
  });
  const alts = P.options.slice(0, 4);
  $("alt-list").innerHTML = alts.map((o, i) => `<button type="button" data-i="${i}" class="${o.shot === c.shot ? "best" : ""}"><span>${esc(o.label.replace(" / lob", ""))}</span><span>${pct(o.p_win)}</span></button>`).join("");
  $("alt-list").querySelectorAll("button").forEach((b) => { const o = alts[Number(b.dataset.i)]; b.onclick = () => pickShot(o.shot, o.target); });
}

function renderReply() {
  if (isWait()) {
    $("reply-text").textContent = "Nothing yet: wait for their shot. The likely ones are drawn on the photo as soft red zones.";
    drawMiniCourt();
    return;
  }
  const r = S.reply;
  const top = (r && r.top) || [];
  let t = "";
  if (top[0]) t = `${cap(article(lc(top[0].label)))} ${lc(top[0].label)} to your ${zone(top[0].zone_name)} is most likely (${pct(top[0].prob)})`;
  if (top[1]) t += `, then ${article(lc(top[1].label))} ${lc(top[1].label)} to your ${zone(top[1].zone_name)} (${pct(top[1].prob)})`;
  t = t ? `${t}.` : "We can't tell what comes back from here.";
  if (r && r.no_return > 0.12) t += ` About ${in100(r.no_return)} times in 100 they won't get it back at all.`;
  $("reply-text").textContent = t;
  drawMiniCourt();
}

function renderRecovery() {
  const rec = isWait() ? { point: S.plan.wait.ready } : S.recovery;
  if (!rec) return;
  const [x, y] = rec.point;
  const dx = x - 3.05, dy = y - 10.05;
  const side = Math.abs(dx) < 0.35 ? "" : `${Math.abs(dx).toFixed(1)} m ${dx < 0 ? "left" : "right"} of the centre line`;
  const depth = Math.abs(dy) < 0.35 ? "" : dy < 0 ? `${Math.abs(dy).toFixed(1)} m in front of your base` : `${Math.abs(dy).toFixed(1)} m behind your base`;
  const where = side && depth ? `${side}, ${depth}` : side || depth || "your base, in the middle of your half";
  if (isWait()) {
    $("rec-text").textContent = `Be ready at ${where}, balanced, racket up.`;
    $("rec-note").textContent = "That's where pros stand when the opponent strikes from that position.";
    return;
  }
  const top = S.reply && S.reply.top && S.reply.top[0];
  $("rec-text").textContent = `Recover to ${where}${top ? `, so you're ready for their ${lc(top.label)}` : ""}.`;
  $("rec-note").textContent = rec.expected_distance_to_reply_m != null
    ? `From that spot, their reply lands about ${rec.expected_distance_to_reply_m} m away from you on average.` : "";
}

function renderDetails() {
  const P = S.plan, R = P.reach;
  if (isWait()) $("reach").innerHTML = `<dt>Can you get there?</dt><dd>Not yet: they haven't played</dd><dt>Shuttle</dt><dd>${P.phase && P.phase.phase === "unclear" ? "Not found" : "On their side"}</dd>`;
  else $("reach").innerHTML = `<dt>Can you get there?</dt><dd>${R.reachable ? "Yes" : "No"}, ${pct(R.p_reach)}</dd>
    <dt>Time to spare</dt><dd>${R.margin > -5 ? R.margin.toFixed(2) + " s" : "-"}</dd>
    <dt>Contact height</dt><dd>${P.contact[2].toFixed(2)} m</dd>
    <dt>Distance to run</dt><dd>${R.move_m != null ? R.move_m.toFixed(1) + " m" : "-"}</dd>
    <dt>Incoming lands</dt><dd>${P.incoming.landing_in === false || R.landing_in === false ? "Out" : "In"}, ±${Math.max(...P.incoming.landing_sd).toFixed(1)} m</dd>`;
}

// ------------------------------------------------------------------ flat top-down diagrams (SVG)
const FC = { s: 26, ox: 21, oy: 21 }; // flat court: 26 px per metre
const fx = (x) => FC.ox + x * FC.s, fy = (y) => FC.oy + y * FC.s;
const COURT_LINES = [[0, 0, 6.1, 0], [0, 13.4, 6.1, 13.4], [0, 0, 0, 13.4], [6.1, 0, 6.1, 13.4], [0.46, 0, 0.46, 13.4], [5.64, 0, 5.64, 13.4],
  [0, 4.72, 6.1, 4.72], [0, 8.68, 6.1, 8.68], [0, 0.76, 6.1, 0.76], [0, 12.64, 6.1, 12.64], [3.05, 0, 3.05, 4.72], [3.05, 8.68, 3.05, 13.4]];
function courtSVG(X, Y, stroke = "#a9bab0", netW = 1.6) {
  return `<rect x="${X(0)}" y="${Y(0)}" width="${X(6.1) - X(0)}" height="${Y(13.4) - Y(0)}" fill="#f2f7f4"/>` +
    COURT_LINES.map(([a, b, c, d]) => `<line x1="${X(a)}" y1="${Y(b)}" x2="${X(c)}" y2="${Y(d)}" stroke="${stroke}" stroke-width="1"/>`).join("") +
    `<line x1="${X(-0.15)}" y1="${Y(6.7)}" x2="${X(6.25)}" y2="${Y(6.7)}" stroke="${CSS.ink}" stroke-width="${netW}"/>`;
}
function drawFlatCourt() {
  const svg = $("flat-court");
  if (!svg || !S.plan || S.mode === "play") return;
  if (isWait()) {
    const P = S.plan, w = P.wait, rd = w.ready;
    const zones = (w.their_shots || []).map((o) => `<circle cx="${fx(o.landing[0])}" cy="${fy(o.landing[1])}" r="${(o.spread_m * FC.s).toFixed(1)}" fill="${CSS.opp}" fill-opacity="${(0.1 + 0.35 * o.prob).toFixed(2)}"/>` +
      `<text x="${fx(o.landing[0])}" y="${fy(o.landing[1]) + 4}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${CSS.ink}" font-family='${FONT}'>${esc(lc(o.label))}</text>`).join("");
    svg.innerHTML = courtSVG(fx, fy) + zones +
      `<circle cx="${fx(rd[0])}" cy="${fy(rd[1])}" r="12" fill="none" stroke="${CSS.ink}" stroke-width="1.6" stroke-dasharray="3.5 3"/>` +
      `<circle cx="${fx(P.b_pos[0])}" cy="${fy(P.b_pos[1])}" r="5" fill="${CSS.opp}" stroke="#fff" stroke-width="2"/>` +
      `<circle cx="${fx(P.a_pos[0])}" cy="${fy(P.a_pos[1])}" r="5" fill="${CSS.you}" stroke="#fff" stroke-width="2"/>` +
      `<text x="${fx(3.05)}" y="12" text-anchor="middle" font-size="11" fill="${CSS.soft}" font-family='${FONT}'>Opponent</text>` +
      `<text x="${fx(3.05)}" y="${fy(13.4) + 16}" text-anchor="middle" font-size="11" fill="${CSS.soft}" font-family='${FONT}'>You</text>`;
    svg.setAttribute("viewBox", `0 0 ${fx(6.1) + FC.ox} ${fy(13.4) + FC.oy + 4}`);
    return;
  }
  const P = S.plan, c = S.chosen, t = S.dragT || c.target;
  const g = P.grid, arr = gridArray();
  let heat = "";
  const nx = g.x.length, ny = g.y.length;
  const dx = (g.x[1] - g.x[0]) || 0.35, dy = (g.y[1] - g.y[0]) || 0.33;
  for (let iy = 0; iy < ny; iy++) for (let ix = 0; ix < nx; ix++) {
    const p = arr[iy * nx + ix];
    if (p == null) continue;
    const a = Math.pow(clamp((p - 0.35) / 0.4, 0, 1), 1.5) * 0.55;
    if (a < 0.03) continue;
    heat += `<rect x="${fx(g.x[ix] - dx / 2).toFixed(1)}" y="${fy(g.y[iy] - dy / 2).toFixed(1)}" width="${(dx * FC.s + 0.4).toFixed(1)}" height="${(dy * FC.s + 0.4).toFixed(1)}" fill="${CSS.shuttle}" fill-opacity="${a.toFixed(3)}"/>`;
  }
  const rec = S.recovery && S.recovery.point;
  const body = P.reach.body_xy || P.a_pos;
  svg.innerHTML = `<defs><filter id="heatblur" x="-10%" y="-10%" width="120%" height="120%"><feGaussianBlur stdDeviation="3.5"/></filter>` +
    `<clipPath id="farhalf"><rect x="${fx(0)}" y="${fy(0)}" width="${6.1 * FC.s}" height="${6.7 * FC.s}"/></clipPath></defs>` +
    `<rect class="hit" x="${fx(TARGET_BOX.x0 - 0.3)}" y="${fy(-0.6)}" width="${(TARGET_BOX.x1 - TARGET_BOX.x0 + 0.6) * FC.s}" height="${7.3 * FC.s}" fill="transparent"/>` +
    courtSVG(fx, fy) + `<g pointer-events="none"><g clip-path="url(#farhalf)"><g filter="url(#heatblur)">${heat}</g></g>` +
    `<line x1="${fx(body[0])}" y1="${fy(body[1])}" x2="${fx(t[0])}" y2="${fy(t[1])}" stroke="#c9a017" stroke-width="1.4" stroke-dasharray="3 3"/>` +
    (rec ? `<circle cx="${fx(rec[0])}" cy="${fy(rec[1])}" r="8" fill="none" stroke="${CSS.you}" stroke-width="1.5" stroke-dasharray="3 2.4"/>` : "") +
    `<circle cx="${fx(P.b_pos[0])}" cy="${fy(P.b_pos[1])}" r="5" fill="${CSS.opp}" stroke="#fff" stroke-width="2"/>` +
    `<circle cx="${fx(body[0])}" cy="${fy(body[1])}" r="5" fill="${CSS.you}" stroke="#fff" stroke-width="2"/>` +
    `<text x="${fx(3.05)}" y="12" text-anchor="middle" font-size="11" fill="${CSS.soft}" font-family='${FONT}'>Opponent</text>` +
    `<text x="${fx(3.05)}" y="${fy(13.4) + 16}" text-anchor="middle" font-size="11" fill="${CSS.soft}" font-family='${FONT}'>You</text></g>` +
    `<g class="tgt"><circle cx="${fx(t[0])}" cy="${fy(t[1])}" r="18" fill="transparent"/>` +
    `<circle cx="${fx(t[0])}" cy="${fy(t[1])}" r="9" fill="${CSS.shuttle}" fill-opacity=".4" stroke="#b98d0c" stroke-width="2"/>` +
    `<circle cx="${fx(t[0])}" cy="${fy(t[1])}" r="2.2" fill="#8a6a07"/></g>`;
  svg.setAttribute("viewBox", `0 0 ${fx(6.1) + FC.ox} ${fy(13.4) + FC.oy + 4}`);
}
function wireFlatCourt() {
  const svg = $("flat-court");
  let drag = false;
  const toCourt = (e) => {
    const pt = svg.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const q = pt.matrixTransform(svg.getScreenCTM().inverse());
    return [(q.x - FC.ox) / FC.s, (q.y - FC.oy) / FC.s];
  };
  svg.addEventListener("pointerdown", (e) => {
    if (!S.plan) return;
    const [x, y] = toCourt(e);
    if (y > 7.2) return;
    drag = true; svg.setPointerCapture(e.pointerId); svg.classList.add("grabbing");
    moveTarget([x, y]);
    e.preventDefault();
  });
  svg.addEventListener("pointermove", (e) => { if (drag) moveTarget(toCourt(e)); });
  const end = () => { if (!drag) return; drag = false; svg.classList.remove("grabbing"); endTarget(); };
  svg.addEventListener("pointerup", end);
  svg.addEventListener("pointercancel", end);
}
function drawMiniCourt() {
  const svg = $("reply-court");
  const s = 4.5, o = 4, X = (x) => o + x * s, Y = (y) => o + y * s;
  const r = isWait() ? null : S.reply;
  let dots = "";
  if (isWait()) (S.plan.wait.their_shots || []).forEach((o) => { dots += `<circle cx="${X(o.landing[0]).toFixed(1)}" cy="${Y(o.landing[1]).toFixed(1)}" r="${(2.5 + 7 * Math.sqrt(o.prob)).toFixed(1)}" fill="${CSS.opp}" fill-opacity="${(0.2 + 0.5 * o.prob).toFixed(2)}"/>`; });
  if (r) r.zone_probs.forEach((p, z) => {
    const xy = r.zone_xy && r.zone_xy[z];
    if (!xy || !Number.isFinite(xy[0]) || p < 0.03) return;
    dots += `<circle cx="${X(xy[0]).toFixed(1)}" cy="${Y(xy[1]).toFixed(1)}" r="${(2.5 + 7 * Math.sqrt(p)).toFixed(1)}" fill="${CSS.opp}" fill-opacity="${(0.15 + 0.45 * Math.min(1, p * 1.8)).toFixed(2)}"/>`;
  });
  svg.setAttribute("viewBox", `0 0 ${X(6.1) + o} ${Y(13.4) + o}`);
  svg.innerHTML = courtSVG(X, Y, "#a9bab0", 1.4) + dots;
}

// ------------------------------------------------------------------ dragging the target (photo and flat court)
function moveTarget(g) {
  if (!S.plan) return;
  const t = [clamp(g[0], TARGET_BOX.x0, TARGET_BOX.x1), clamp(g[1], TARGET_BOX.y0, TARGET_BOX.y1)];
  S.dragT = t;
  const p = lookup(t);
  if (p != null) setGauge(p);
  if (S.mode === "play") G.target.position.copy(W(t[0], t[1]));
  S.dirty = true;
  drawFlatCourt();
  whatifThrottled(t);
}
function endTarget() {
  const t = S.dragT;
  if (!t) return;
  whatif(t).then(() => { S.dragT = null; S.dirty = true; drawFlatCourt(); });
}

// court plane homography from the photo's camera: court (x, y, 1) -> image px
function setHomography() {
  const cam = S.vision && S.vision.camera;
  if (!cam || !cam.P) { S.H = S.Hinv = null; return; }
  const P = cam.P;
  const H = [[P[0][0], P[0][1], P[0][3]], [P[1][0], P[1][1], P[1][3]], [P[2][0], P[2][1], P[2][3]]];
  S.H = H; S.Hinv = inv3(H);
}
function inv3(m) {
  const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2];
  const A = e * i - f * h, B = -(d * i - f * g), Cc = d * h - e * g;
  const det = a * A + b * B + c * Cc;
  if (Math.abs(det) < 1e-12) return null;
  return [[A / det, -(b * i - c * h) / det, (b * f - c * e) / det], [B / det, (a * i - c * g) / det, -(a * f - c * d) / det], [Cc / det, -(a * h - b * g) / det, (a * e - b * d) / det]];
}
// photo pixel (natural image px) -> court metres on the ground plane
function imgToCourt(u, v) {
  const M = S.Hinv;
  if (!M) return null;
  const U = u * S.scale, V = v * S.scale;
  const x = M[0][0] * U + M[0][1] * V + M[0][2], y = M[1][0] * U + M[1][1] * V + M[1][2], w = M[2][0] * U + M[2][1] * V + M[2][2];
  if (Math.abs(w) < 1e-9) return null;
  return [x / w, y / w];
}
function wirePhotoDrag() {
  const cv = $("photo-canvas");
  let drag = false;
  const at = (e) => {
    const r = cv.getBoundingClientRect();
    return { u: (e.clientX - r.left) / r.width * S.img.naturalWidth, v: (e.clientY - r.top) / r.height * S.img.naturalHeight, k: r.width / S.img.naturalWidth };
  };
  const nearTarget = (p) => {
    if (!S.chosen || !S.vision) return false;
    const t = S.dragT || S.chosen.target, q = proj(S.vision.camera.P, t[0], t[1], 0);
    return Math.hypot(q[0] - p.u, q[1] - p.v) * p.k < 34;
  };
  const onOppHalf = (g) => g && g[1] > -0.8 && g[1] < 6.75 && g[0] > -0.6 && g[0] < 6.7;
  cv.addEventListener("pointerdown", (e) => {
    if (S.mode !== "photo" || !S.plan || !S.Hinv || S.plan.verdict.kind !== "play") return;
    const p = at(e), g = imgToCourt(p.u, p.v);
    if (!nearTarget(p) && !onOppHalf(g)) return;
    drag = true; cv.setPointerCapture(e.pointerId); cv.className = "grabbing";
    if (!nearTarget(p)) moveTarget(g);
    e.preventDefault();
  });
  cv.addEventListener("pointermove", (e) => {
    if (S.mode !== "photo" || !S.plan || !S.Hinv) return;
    const p = at(e);
    if (drag) { const g = imgToCourt(p.u, p.v); if (g) moveTarget(g); return; }
    if (S.plan.verdict.kind !== "play") { cv.className = ""; return; }
    cv.className = nearTarget(p) ? "grab" : onOppHalf(imgToCourt(p.u, p.v)) ? "aim" : "";
  });
  const end = () => { if (!drag) return; drag = false; cv.className = "grab"; endTarget(); };
  cv.addEventListener("pointerup", end);
  cv.addEventListener("pointercancel", end);
}

// ------------------------------------------------------------------ the photo with the analysis drawn on it
function proj(P, x, y, z) {
  const u = P[0][0] * x + P[0][1] * y + P[0][2] * z + P[0][3];
  const v = P[1][0] * x + P[1][1] * y + P[1][2] * z + P[1][3];
  const w = P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3];
  return [u / w / S.scale, v / w / S.scale];
}
function shiftedPath(path, from, to) {
  // while dragging, bend the last known flight towards the new target until the server answers
  const n = path.length - 1, dx = to[0] - from[0], dy = to[1] - from[1];
  return path.map((p, i) => [p[0] + dx * (i / n), p[1] + dy * (i / n), p[2]]);
}
function drawPhoto(now) {
  const cv = $("photo-canvas");
  const box = cv.getBoundingClientRect();
  if (!S.img || !box.width) return false;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const W2 = Math.round(box.width * dpr), H2 = Math.round(box.height * dpr);
  if (cv.width !== W2 || cv.height !== H2) { cv.width = W2; cv.height = H2; }
  const ctx = cv.getContext("2d");
  const k = W2 / S.img.naturalWidth; // natural image px -> canvas px
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.drawImage(S.img, 0, 0, W2, H2);
  const V = S.vision, plan = S.plan;
  if (!V || !V.camera || !plan || S.planMode === "play" || !S.chosen) return false;
  const u = dpr * clamp(box.width / 1200, 0.8, 1.25); // one css "unit" in canvas px
  const P = V.camera.P;
  const pr = (x, y, z = 0) => { const q = proj(P, x, y, z); return [q[0] * k, q[1] * k]; };
  const ground = (cx, cy, r, n = 48) => { const pts = []; for (let i = 0; i <= n; i++) { const a = (i / n) * Math.PI * 2; pts.push(pr(cx + r * Math.cos(a), cy + r * Math.sin(a))); } return pts; };
  const poly = (pts) => { ctx.beginPath(); pts.forEach((q, i) => (i ? ctx.lineTo(q[0], q[1]) : ctx.moveTo(q[0], q[1]))); };
  // a high flight (a lift or clear) from a close camera can leave the top of the frame: squash its height above
  // the straight line between its ends until it fits (the shape stays a plausible arc to the same target)
  const fitView = (path) => {
    if (!path || path.length < 3) return path;
    const n = path.length - 1;
    const ends = [pr(path[0][0], path[0][1], path[0][2])[1], pr(path[n][0], path[n][1], path[n][2])[1]];
    const top = Math.max(0.04 * H2, Math.min(...ends) - 0.1 * H2);   // never more than 10% of the height above its ends
    const at = (f) => path.map((p, i) => { const base = path[0][2] + (path[n][2] - path[0][2]) * (i / n); return [p[0], p[1], base + f * (p[2] - base)]; });
    const ok = (q) => Math.min(...q.map((p) => pr(p[0], p[1], p[2])[1])) >= top;
    if (ok(path)) return path;
    let lo = 0, hi = 1;
    for (let k = 0; k < 16; k++) { const m = (lo + hi) / 2; if (ok(at(m))) lo = m; else hi = m; }
    return at(lo);
  };
  if (isWait()) return drawWait(ctx, pr, ground, poly, u, k, W2, H2, cv, dpr);
  const play = plan.verdict.kind === "play";
  const c = S.chosen, t = S.dragT || c.target;
  const arcF = REDUCED || S.dragT ? 1 : clamp((now - S.arcT0) / 750, 0, 1);
  const ease = 1 - Math.pow(1 - arcF, 3);
  const tags = [];

  // their likely reply: a thin dashed red line from your target to where it probably lands
  const top = S.reply && S.reply.top && S.reply.top[0];
  if (play && top && arcF >= 1 && !S.dragT) {
    const pts = fitView(replyArc(t, top.landing, top.shot)).map((p) => pr(p[0], p[1], p[2]));
    ctx.save(); ctx.strokeStyle = CSS.oppLight; ctx.lineWidth = 2 * u; ctx.setLineDash([7 * u, 6 * u]); ctx.lineCap = "round";
    ctx.shadowColor = "rgba(0,0,0,.45)"; ctx.shadowBlur = 3 * u;
    poly(pts); ctx.stroke(); ctx.restore();
    const e = pts[pts.length - 1];
    tags.push({ x: e[0], y: e[1] + 16 * u, text: "Likely reply", anchor: "top" });
  }
  // recovery: a dashed white ring on the court
  if (S.recovery && arcF >= 1) {
    const rp = S.recovery.point, ring = ground(rp[0], rp[1], 0.5);
    ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.4 * u; ctx.setLineDash([6 * u, 5 * u]);
    ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 4 * u;
    poly(ring); ctx.stroke(); ctx.restore();
    const lo = ring.reduce((a, q) => (q[1] > a[1] ? q : a), ring[0]);
    tags.push({ x: pr(rp[0], rp[1])[0], y: lo[1] + 6 * u, text: "Recover", anchor: "top" });
  }
  if (play) {
    // landing: a soft ellipse on the court, then the glowing arc of your shot
    const path = fitView(S.dragT ? shiftedPath(c.path, c.target, t) : c.path);
    const n = Math.max(2, Math.round(path.length * ease));
    const pts = smooth(path.map((p) => pr(p[0], p[1], p[2]))).slice(0, n);
    // where you take it: a small ring at the contact point with a dotted drop line to the court
    const c0 = path[0], top0 = pr(c0[0], c0[1], c0[2]), foot0 = pr(c0[0], c0[1], 0);
    ctx.save(); ctx.strokeStyle = "rgba(255,255,255,0.85)"; ctx.lineWidth = 1.6 * u; ctx.setLineDash([2 * u, 4 * u]); ctx.lineCap = "round";
    ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 3 * u;
    ctx.beginPath(); ctx.moveTo(top0[0], top0[1]); ctx.lineTo(foot0[0], foot0[1]); ctx.stroke();
    ctx.setLineDash([]); ctx.lineWidth = 2 * u; ctx.beginPath(); ctx.arc(top0[0], top0[1], 5 * u, 0, Math.PI * 2); ctx.stroke(); ctx.restore();
    if (arcF >= 0.85 || S.dragT) {
      const ell = ground(t[0], t[1], 0.42);
      ctx.save(); ctx.globalAlpha = S.dragT ? 1 : clamp((arcF - 0.85) / 0.15, 0, 1);
      ctx.fillStyle = "rgba(242,194,48,0.34)"; poly(ell); ctx.fill();
      ctx.strokeStyle = CSS.shuttle; ctx.lineWidth = 2.6 * u; ctx.stroke(); ctx.restore();
    }
    ctx.save(); ctx.lineCap = "round"; ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(242,194,48,0.42)"; ctx.lineWidth = 9 * u; ctx.shadowColor = "rgba(242,194,48,0.9)"; ctx.shadowBlur = 14 * u;
    poly(pts); ctx.stroke();
    ctx.shadowBlur = 0; ctx.strokeStyle = CSS.shuttleLight; ctx.lineWidth = 3.4 * u;
    poly(pts); ctx.stroke(); ctx.restore();
    if (arcF >= 1) {
      const e = pr(t[0], t[1]);
      tags.push({ x: e[0], y: e[1] - 18 * u, text: "Aim here", anchor: "bottom", strong: true });
    }
  }
  // small white text tags
  ctx.save();
  const fs = Math.round(13 * u);
  ctx.font = `700 ${fs}px ${FONT}`;
  ctx.textBaseline = "middle";
  // keep the tags clear of the two white panels on the footage
  const cr = cv.getBoundingClientRect();
  const avoid = ["verdict", "alts"].map((id) => $(id)).filter((e) => e && !e.classList.contains("hidden") && getComputedStyle(e).position === "absolute")
    .map((e) => { const b = e.getBoundingClientRect(); return { x0: (b.left - cr.left) * dpr, y0: (b.top - cr.top) * dpr, x1: (b.right - cr.left) * dpr, y1: (b.bottom - cr.top) * dpr }; });
  tags.forEach((g) => {
    const w = ctx.measureText(g.text).width + 14 * u, h = fs + 10 * u;
    const x = clamp(g.x - w / 2, 6 * u, W2 - w - 6 * u);
    let y = clamp(g.anchor === "bottom" ? g.y - h : g.y, 6 * u, H2 - h - 6 * u);
    avoid.forEach((a) => { if (x < a.x1 && x + w > a.x0 && y < a.y1 && y + h > a.y0) y = a.y0 - h - 6 * u; });
    ctx.shadowColor = "rgba(0,0,0,.35)"; ctx.shadowBlur = 6 * u;
    ctx.fillStyle = "#ffffff"; roundRect(ctx, x, y, w, h, 3 * u); ctx.fill();
    ctx.shadowBlur = 0; ctx.fillStyle = CSS.ink; ctx.fillText(g.text, x + 7 * u, y + h / 2 + 0.5 * u);
  });
  ctx.restore();
  return arcF < 1;
}
// the opponent is about to play: their likely shots as soft red zones on your half, and where to be ready
function drawWait(ctx, pr, ground, poly, u, k, W2, H2, cv, dpr) {
  const w = S.plan.wait, tags = [];
  (w.their_shots || []).forEach((o, i) => {
    const z = ground(o.landing[0], o.landing[1], o.spread_m);
    ctx.save(); ctx.fillStyle = `rgba(200,55,45,${(0.12 + 0.3 * o.prob).toFixed(3)})`; poly(z); ctx.fill();
    ctx.strokeStyle = "rgba(255,106,92,0.85)"; ctx.lineWidth = 1.6 * u; ctx.setLineDash([5 * u, 5 * u]); ctx.stroke(); ctx.restore();
    const c = pr(o.landing[0], o.landing[1]);
    tags.push({ x: c[0], y: c[1] - 10 * u - i * 0, text: `Their ${lc(o.label)}, ${pct(o.prob)}`, anchor: "bottom" });
  });
  const rd = w.ready, ring = ground(rd[0], rd[1], 0.5);
  ctx.save(); ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2.6 * u; ctx.setLineDash([6 * u, 5 * u]);
  ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 4 * u; poly(ring); ctx.stroke(); ctx.restore();
  const lo = ring.reduce((a, q) => (q[1] > a[1] ? q : a), ring[0]);
  tags.push({ x: pr(rd[0], rd[1])[0], y: lo[1] + 6 * u, text: "Be ready here", anchor: "top" });
  ctx.save();
  const fs = Math.round(13 * u);
  ctx.font = `700 ${fs}px ${FONT}`;
  ctx.textBaseline = "middle";
  const cr = cv.getBoundingClientRect();
  const avoid = ["verdict"].map((id) => $(id)).filter((e) => e && !e.classList.contains("hidden") && getComputedStyle(e).position === "absolute")
    .map((e) => { const b = e.getBoundingClientRect(); return { x0: (b.left - cr.left) * dpr, y0: (b.top - cr.top) * dpr, x1: (b.right - cr.left) * dpr, y1: (b.bottom - cr.top) * dpr }; });
  const placed = [];
  tags.forEach((g) => {
    const tw = ctx.measureText(g.text).width + 14 * u, h = fs + 10 * u;
    const x = clamp(g.x - tw / 2, 6 * u, W2 - tw - 6 * u);
    let y = clamp(g.anchor === "bottom" ? g.y - h : g.y, 6 * u, H2 - h - 6 * u);
    avoid.forEach((a) => { if (x < a.x1 && x + tw > a.x0 && y < a.y1 && y + h > a.y0) y = a.y0 - h - 6 * u; });
    placed.forEach((p) => { if (x < p.x1 && x + tw > p.x0 && y < p.y1 && y + h > p.y0) y = p.y0 - h - 4 * u; });
    placed.push({ x0: x, y0: y, x1: x + tw, y1: y + h });
    ctx.shadowColor = "rgba(0,0,0,.35)"; ctx.shadowBlur = 6 * u;
    ctx.fillStyle = "#ffffff"; roundRect(ctx, x, y, tw, h, 3 * u); ctx.fill();
    ctx.shadowBlur = 0; ctx.fillStyle = CSS.ink; ctx.fillText(g.text, x + 7 * u, y + h / 2 + 0.5 * u);
  });
  ctx.restore();
  void k;
  return false;
}
// a camera fitted from a single frame can add a small wobble to projected heights, so the drawn arc is
// a least-squares parabola through the projected flight (x(t) and y(t) each of degree 2), pinned near both ends
function smooth(pts) {
  const n = pts.length;
  if (n < 6) return pts;
  const fit = (k) => {
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
    pts.forEach((p, i) => {
      const t = i / (n - 1), w = i === 0 || i === n - 1 ? 40 : 1, r = [1, t, t * t];
      for (let a = 0; a < 3; a++) { b[a] += w * r[a] * p[k]; for (let c = 0; c < 3; c++) A[a][c] += w * r[a] * r[c]; }
    });
    const M = inv3(A);
    if (!M) return null;
    return [0, 1, 2].map((a) => M[a][0] * b[0] + M[a][1] * b[1] + M[a][2] * b[2]);
  };
  const cx = fit(0), cy = fit(1);
  if (!cx || !cy) return pts;
  return pts.map((_, i) => { const t = i / (n - 1); return [cx[0] + cx[1] * t + cx[2] * t * t, cy[0] + cy[1] * t + cy[2] * t * t]; });
}
function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath(); ctx.moveTo(x + r, y); ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r); ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h); ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r); ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y); ctx.closePath();
}

// test hooks used by the screenshot scripts: screen positions of the target on the photo and on the flat court
window.__debugPhotoTarget = () => {
  if (!S.chosen || !S.vision) return null;
  const r = $("photo-canvas").getBoundingClientRect(), t = S.chosen.target, q = proj(S.vision.camera.P, t[0], t[1], 0);
  return { x: r.left + q[0] / S.img.naturalWidth * r.width, y: r.top + q[1] / S.img.naturalHeight * r.height };
};
window.__debugPhotoPoint = (x, y) => {
  if (!S.vision) return null;
  const r = $("photo-canvas").getBoundingClientRect(), q = proj(S.vision.camera.P, x, y, 0);
  return { x: r.left + q[0] / S.img.naturalWidth * r.width, y: r.top + q[1] / S.img.naturalHeight * r.height };
};

// ------------------------------------------------------------------ three.js scene (Playground only)
const W = (x, y, z = 0) => new THREE.Vector3(x - 3.05, z, y - 6.7);
let renderer, scene, cam3, camTop, controls, ray, groundPlane;
const G = {};
const anim = { t0: 0, segs: [] };

function initThree() {
  const host = $("three");
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(2, devicePixelRatio));
  host.appendChild(renderer.domElement);
  scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe7eae8);
  scene.fog = new THREE.Fog(0xe7eae8, 26, 60);
  cam3 = new THREE.PerspectiveCamera(40, 1, 0.1, 200);
  cam3.position.set(0, 10, 15.5);
  camTop = new THREE.OrthographicCamera(-5, 5, 8, -8, 0.1, 100);
  camTop.position.set(0, 30, 0);
  camTop.up.set(0, 0, -1);
  camTop.lookAt(0, 0, 0);
  controls = new OrbitControls(cam3, renderer.domElement);
  controls.target.set(0, 0, -0.6);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.47;
  controls.minDistance = 6; controls.maxDistance = 32;
  ray = new THREE.Raycaster();
  groundPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

  // even, neutral hall light
  scene.add(new THREE.HemisphereLight(0xffffff, 0xb9bfbb, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.2);
  key.position.set(4, 14, 8);
  scene.add(key);
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(80, 80), new THREE.MeshStandardMaterial({ color: 0xd9dcda, roughness: 0.95 }));
  floor.rotation.x = -Math.PI / 2; floor.position.y = -0.012; scene.add(floor);
  const surround = new THREE.Mesh(new THREE.PlaneGeometry(10.6, 19.4), new THREE.MeshStandardMaterial({ color: 0xa9b0ac, roughness: 0.9 }));
  surround.rotation.x = -Math.PI / 2; surround.position.y = -0.009; scene.add(surround);
  const mat = new THREE.Mesh(new THREE.PlaneGeometry(7.3, 15.2), new THREE.MeshStandardMaterial({ color: C.mat, roughness: 0.85 }));
  mat.rotation.x = -Math.PI / 2; mat.position.y = -0.005; scene.add(mat);
  const lineMat = new THREE.MeshBasicMaterial({ color: C.line });
  S.meta.court.lines.forEach(([a, b]) => {
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    const g = new THREE.Mesh(new THREE.PlaneGeometry(a[0] === b[0] ? 0.04 : len + 0.04, a[0] === b[0] ? len + 0.04 : 0.04), lineMat);
    g.rotation.x = -Math.PI / 2;
    g.position.copy(W((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0.004));
    scene.add(g);
  });
  const netMat = new THREE.MeshBasicMaterial({ color: 0x2a3330, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false });
  try { netMat.map = netTexture(); netMat.color.set(0xffffff); netMat.opacity = 0.9; netMat.alphaTest = 0.05; } catch (e) { /* plain net */ }
  const net = new THREE.Mesh(new THREE.PlaneGeometry(6.3, 0.76), netMat);
  net.position.copy(W(3.05, 6.7, 1.17)); scene.add(net);
  const tape = new THREE.Mesh(new THREE.BoxGeometry(6.3, 0.06, 0.03), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.6 }));
  tape.position.copy(W(3.05, 6.7, 1.52)); scene.add(tape);
  const postMat = new THREE.MeshStandardMaterial({ color: 0x3b4541, roughness: 0.6 });
  [-0.1, 6.2].forEach((x) => {
    const post = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 1.55, 12), postMat);
    post.position.copy(W(x, 6.7, 0.775)); scene.add(post);
    const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.24, 0.07, 20), postMat);
    foot.position.copy(W(x, 6.7, 0.035)); scene.add(foot);
  });

  // win chance on their half (yellow) and their likely reply on yours (red), as canvas textures
  G.heatCanvas = Object.assign(document.createElement("canvas"), { width: 16, height: 20 });
  G.heatTex = new THREE.CanvasTexture(G.heatCanvas);
  G.heatTex.magFilter = THREE.LinearFilter; G.heatTex.minFilter = THREE.LinearFilter;
  G.heat = new THREE.Mesh(new THREE.PlaneGeometry(5.18, 6.7), new THREE.MeshBasicMaterial({ map: G.heatTex, transparent: true, depthWrite: false }));
  G.heat.rotation.x = -Math.PI / 2; G.heat.position.copy(W(3.05, 3.35, 0.008)); scene.add(G.heat);
  G.repCanvas = Object.assign(document.createElement("canvas"), { width: 160, height: 200 });
  G.repTex = new THREE.CanvasTexture(G.repCanvas);
  G.rep = new THREE.Mesh(new THREE.PlaneGeometry(6.1, 6.7), new THREE.MeshBasicMaterial({ map: G.repTex, transparent: true, depthWrite: false }));
  G.rep.rotation.x = -Math.PI / 2; G.rep.position.copy(W(3.05, 10.05, 0.009)); scene.add(G.rep);

  G.A = player(C.you, "You", true); G.B = player(C.opp, "Opponent", false); scene.add(G.A, G.B);
  G.target = ring(C.shuttle, 0.32, "target"); G.landing = ring(C.opp, 0.26, "landing"); G.recov = ring(0xffffff, 0.3, "recover");
  scene.add(G.target, G.landing, G.recov);
  G.ellipse = new THREE.Mesh(new THREE.CircleGeometry(1, 48), new THREE.MeshBasicMaterial({ color: C.opp, transparent: true, opacity: 0.14, depthWrite: false }));
  G.ellipse.rotation.x = -Math.PI / 2; scene.add(G.ellipse);
  G.inLine = line(C.opp, 0.9); G.shotLine = line(C.shuttle, 1); G.repLine = line(C.opp, 0.85, true); G.recLine = line(0xffffff, 0.9, true);
  scene.add(G.inLine, G.shotLine, G.repLine, G.recLine);
  G.contact = new THREE.Mesh(new THREE.SphereGeometry(0.08), new THREE.MeshBasicMaterial({ color: C.shuttle }));
  G.contactStem = line(C.shuttle, 0.5, true);
  scene.add(G.contact, G.contactStem);
  G.shuttle = shuttleMesh(); scene.add(G.shuttle);
  G.trailN = 40;
  const tg = new THREE.BufferGeometry();
  tg.setAttribute("position", new THREE.Float32BufferAttribute(new Float32Array(G.trailN * 3), 3));
  G.trail = new THREE.Line(tg, new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.7 }));
  G.trailPts = [];
  scene.add(G.trail);
  bindDrag();
  resize3d();
}

// simple figure: legs, shorts, shirt in the kit colour, head, racket; faces the net
function player(color, tag, near) {
  const g = new THREE.Group(), fig = new THREE.Group();
  const kit = new THREE.MeshStandardMaterial({ color, roughness: 0.6 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2b3430, roughness: 0.8 });
  const skin = new THREE.MeshStandardMaterial({ color: 0xc99a78, roughness: 0.75 });
  const white = new THREE.MeshStandardMaterial({ color: 0xf4f4f2, roughness: 0.6 });
  const leg = new THREE.CylinderGeometry(0.065, 0.055, 0.8, 10);
  [-1, 1].forEach((sd) => {
    const l = new THREE.Mesh(leg, skin); l.position.set(0.13 * sd, 0.42, 0); l.rotation.z = -0.13 * sd;
    const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.07, 0.25), white); shoe.position.set(0.18 * sd, 0.035, 0.04);
    fig.add(l, shoe);
  });
  const shorts = new THREE.Mesh(new THREE.CylinderGeometry(0.2, 0.23, 0.26, 16), dark); shorts.position.y = 0.88;
  const torso = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.18, 0.56, 16), kit); torso.position.y = 1.28;
  const head = new THREE.Mesh(new THREE.SphereGeometry(0.13, 20, 14), skin); head.position.y = 1.72;
  const armGeo = new THREE.CylinderGeometry(0.045, 0.04, 0.56, 8);
  const armL = new THREE.Mesh(armGeo, skin); armL.position.set(-0.29, 1.27, 0.06); armL.rotation.set(0.35, 0, 0.3);
  const armR = new THREE.Mesh(armGeo, skin); armR.position.set(0.34, 1.7, 0); armR.rotation.z = -0.42;
  const racket = new THREE.Group();
  const shaft = new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.016, 0.42, 6), dark); shaft.position.y = 0.21;
  const frame = new THREE.Mesh(new THREE.TorusGeometry(0.1, 0.013, 6, 28), dark);
  frame.scale.set(0.82, 1.15, 1); frame.position.y = 0.52;
  racket.add(shaft, frame);
  racket.position.set(0.45, 1.94, 0); racket.rotation.z = -0.3;
  fig.add(shorts, torso, head, armL, armR, racket);
  fig.rotation.y = near ? Math.PI : 0;
  const base = new THREE.Mesh(new THREE.RingGeometry(0.36, 0.42, 40), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.85, side: THREE.DoubleSide }));
  base.rotation.x = -Math.PI / 2; base.position.y = 0.012;
  g.add(fig, base);
  try { g.add(tagSprite(tag, color)); } catch (e) { /* label is optional */ }
  return g;
}
function ring(color, r, kind = "target") {
  const g = new THREE.Group();
  const mk = (geo, opacity = 1) => {
    const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, transparent: true, opacity, depthWrite: false }));
    m.rotation.x = -Math.PI / 2; m.position.y = 0.02; g.add(m); return m;
  };
  if (kind === "recover") {
    for (let i = 0; i < 10; i++) mk(new THREE.RingGeometry(r * 0.84, r, 8, 1, (i / 10) * Math.PI * 2, Math.PI * 0.12));
  } else if (kind === "landing") {
    mk(new THREE.RingGeometry(r * 0.8, r, 48));
    [Math.PI / 4, -Math.PI / 4].forEach((a) => { const x = mk(new THREE.PlaneGeometry(r * 1.05, r * 0.13)); x.rotation.z = a; });
  } else {
    mk(new THREE.CircleGeometry(r, 48), 0.35);
    mk(new THREE.RingGeometry(r * 0.86, r, 56));
  }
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
function shuttleMesh() {
  const g = new THREE.Group();
  const cork = new THREE.Mesh(new THREE.SphereGeometry(0.05, 16, 10, 0, Math.PI * 2, 0, Math.PI / 2), new THREE.MeshStandardMaterial({ color: 0xe9e4da, roughness: 0.8 }));
  cork.position.y = 0.012;
  const skirt = new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.11, 0.18, 16, 1, true), new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.7, side: THREE.DoubleSide }));
  skirt.position.y = -0.1;
  g.add(cork, skirt);
  g.scale.setScalar(1.25);
  return g;
}
function canvasTex(w, h, draw) {
  const cv = Object.assign(document.createElement("canvas"), { width: w, height: h });
  draw(cv.getContext("2d"), w, h);
  const t = new THREE.CanvasTexture(cv);
  if (THREE.SRGBColorSpace) t.colorSpace = THREE.SRGBColorSpace;
  return t;
}
function netTexture() {
  const t = canvasTex(32, 32, (x, w, h) => {
    x.clearRect(0, 0, w, h);
    x.strokeStyle = "rgba(30,36,33,0.9)"; x.lineWidth = 3;
    x.strokeRect(0, 0, w, h);
  });
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(126, 15);
  return t;
}
function tagSprite(text, color) {
  const hex = "#" + new THREE.Color(color).getHexString();
  const tex = canvasTex(256, 72, (x) => {
    x.font = `700 34px ${FONT}`;
    const w = Math.min(244, x.measureText(text).width + 36);
    x.fillStyle = hex;
    roundRect(x, (256 - w) / 2, 8, w, 52, 8); x.fill();
    x.fillStyle = "#ffffff"; x.textAlign = "center"; x.textBaseline = "middle"; x.fillText(text, 128, 35);
  });
  const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, depthWrite: false }));
  sp.scale.set(1.15, 0.33, 1); sp.position.y = 2.45;
  return sp;
}

function resize3d() {
  if (!renderer) return;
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
    ctx.fillStyle = CSS.shuttle;
    ctx.globalAlpha = 0.4 * Math.pow(clamp((p - 0.3) / 0.5, 0, 1), 1.6);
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
    gr.addColorStop(0, `rgba(200,55,45,${Math.min(0.8, p * 2)})`);
    gr.addColorStop(1, "rgba(200,55,45,0)");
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
  if (!dragging || dragging.key !== "A") G.A.position.copy(W(...P.a_pos));
  if (!dragging || dragging.key !== "B") G.B.position.copy(W(...P.b_pos));
  const inc = P.incoming;
  setLine(G.inLine, arcPts(inc.traj));
  if (!dragging || dragging.key !== "landing") G.landing.position.copy(W(inc.landing[0], inc.landing[1]));
  const cov = inc.landing_cov;
  const sx = Math.sqrt(Math.max(cov[0][0], 0.01)), sy = Math.sqrt(Math.max(cov[1][1], 0.01));
  G.ellipse.scale.set(Math.min(3, 1.5 * sx), Math.min(4, 1.5 * sy), 1);
  const lm = inc.landing_mean || inc.landing;
  G.ellipse.position.copy(W(lm[0], lm[1], 0.012));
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
// the rally replay in the Playground: incoming flight -> your shot -> their reply -> a pause
function buildTimeline() {
  const P = S.plan, inc = P.incoming;
  const dt = inc.traj_dt || 0.05;
  const k = P.reach.index != null ? Math.min(inc.traj.length - 1, Math.round(P.reach.t / dt)) : inc.traj.length - 1;
  const start = Math.min(Math.round((inc.t_now || 0) / dt), k);
  const seg1 = inc.traj.slice(start, k + 1);
  const shotT = { smash: 0.45, net_kill: 0.4, drive: 0.6, push: 0.7, drop: 1.0, net_shot: 1.0, clear: 1.6, lift: 1.7 }[S.chosen.shot] || 1;
  anim.segs = [
    { pts: seg1.length > 1 ? seg1 : inc.traj, dur: Math.max(0.5, (seg1.length - 1) * dt) * 1.25, step: 0 },
    { pts: S.chosen.path, dur: shotT * 1.25, step: 1 },
    { pts: S.replyPath.length ? S.replyPath : S.chosen.path, dur: 1.5, step: 2 },
    { pts: null, dur: 1.4, step: 3 },
  ];
}
function samplePath(pts, f) {
  const n = pts.length - 1;
  const x = clamp(f * n, 0, n), i = Math.floor(x), t = x - i, a = pts[i], b = pts[Math.min(n, i + 1)];
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}
function animState(now) {
  if (!anim.segs.length) return null;
  const total = anim.segs.reduce((s, g) => s + g.dur, 0);
  const t = REDUCED ? total - 0.01 : ((now - anim.t0) / 1000) % total;
  let r = t;
  for (const g of anim.segs) { if (r <= g.dur) return { seg: g, f: r / g.dur }; r -= g.dur; }
  return null;
}

function loop(now) {
  requestAnimationFrame(loop);
  if (S.mode === "photo") {
    if (S.dirty || (now - S.arcT0 < 900)) { S.dirty = false; drawPhoto(now); }
    return;
  }
  if (S.mode !== "play" || !renderer) return;
  const has = !!S.plan && S.planMode === "play";
  [G.A, G.B, G.target, G.landing, G.recov, G.ellipse, G.contact, G.shuttle, G.trail, G.inLine, G.shotLine, G.repLine, G.recLine, G.contactStem, G.heat, G.rep].forEach((o) => { o.visible = has; });
  const st = has ? animState(now) : null;
  if (st) {
    if (st.seg.pts) {
      const p = samplePath(st.seg.pts, st.f);
      G.shuttle.visible = true;
      G.shuttle.position.copy(W(...p));
      const q = samplePath(st.seg.pts, Math.min(1, st.f + 0.02));
      const d = W(...q).sub(W(...p));
      if (d.lengthSq() > 1e-8) G.shuttle.quaternion.setFromUnitVectors(new THREE.Vector3(0, -1, 0), d.normalize().negate());
      G.trailPts.push(W(...p));
      if (G.trailPts.length > G.trailN) G.trailPts.shift();
      const P = S.plan, body = P.reach.body_xy || P.a_pos, rec = S.recovery.point;
      let ax = P.a_pos;
      if (st.seg.step === 0) ax = [P.a_pos[0] + (body[0] - P.a_pos[0]) * st.f, P.a_pos[1] + (body[1] - P.a_pos[1]) * st.f];
      else { const f = st.seg.step === 1 ? st.f : 1; ax = [body[0] + (rec[0] - body[0]) * f, body[1] + (rec[1] - body[1]) * f]; }
      if (!dragging || dragging.key !== "A") G.A.position.copy(W(ax[0], ax[1]));
    } else { G.shuttle.visible = false; G.trailPts.length = 0; }
    const pos = G.trail.geometry.attributes.position;
    for (let i = 0; i < G.trailN; i++) {
      const v = G.trailPts[Math.max(0, G.trailPts.length - G.trailN + i)] || G.shuttle.position;
      pos.setXYZ(i, v.x, v.y, v.z);
    }
    pos.needsUpdate = true;
  }
  if (S.view === "3d") controls.update();
  renderer.render(scene, activeCam());
}

// ------------------------------------------------------------------ dragging & hover on the 3D court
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
    if (!S.plan || S.mode !== "play") return;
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
  });
  el.addEventListener("pointermove", (ev) => {
    if (S.mode !== "play") return;
    const g = groundAt(ev);
    if (!g || !S.plan) return;
    if (!dragging) return hover(ev, g);
    $("tip").classList.add("hidden");
    const P = S.plan;
    if (dragging.key === "target") moveTarget(g);
    else if (dragging.key === "landing") {
      const l = [clamp(g[0], -0.5, 6.6), clamp(g[1], 6.9, 14.6)];
      G.landing.position.copy(W(l[0], l[1]));
      S.play.landing = l;
      replanThrottled(P.a_pos, P.b_pos, l);
    } else {
      const xy = dragging.key === "A" ? [clamp(g[0], -0.3, 6.4), clamp(g[1], 6.95, 14.2)] : [clamp(g[0], -0.3, 6.4), clamp(g[1], -0.8, 6.45)];
      (dragging.key === "A" ? G.A : G.B).position.copy(W(...xy));
      S.play[dragging.key === "A" ? "a" : "b"] = xy;
      replanThrottled(dragging.key === "A" ? xy : P.a_pos, dragging.key === "B" ? xy : P.b_pos, P.incoming.landing);
    }
  });
  const end = () => {
    if (!dragging) return;
    if (dragging.key === "target") endTarget();
    dragging = null; controls.enabled = S.view === "3d";
  };
  el.addEventListener("pointerup", end);
  el.addEventListener("pointerleave", () => $("tip").classList.add("hidden"));
}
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
      const wr = $("photo").getBoundingClientRect();
      tip.style.left = `${ev.clientX - wr.left}px`; tip.style.top = `${ev.clientY - wr.top}px`;
      tip.textContent = `${S.shot ? S.meta.shot_labels[S.shot] : "Best shot"} here: ${pct(p)}`;
      tip.classList.remove("hidden");
      return;
    }
  }
  tip.classList.add("hidden");
}
// test hook: screen position of the draggable target in the Playground
window.__debugTarget = () => {
  if (!S.chosen) return null;
  const v = W(S.chosen.target[0], S.chosen.target[1]).project(activeCam());
  const r = renderer.domElement.getBoundingClientRect();
  return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height };
};
window.__debugPlayer = (k) => {
  if (!S.plan) return null;
  const xy = k === "A" ? S.plan.a_pos : S.plan.b_pos, v = W(xy[0], xy[1]).project(activeCam());
  const r = renderer.domElement.getBoundingClientRect();
  return { x: r.left + (v.x + 1) / 2 * r.width, y: r.top + (1 - v.y) / 2 * r.height, xy };
};

init();
