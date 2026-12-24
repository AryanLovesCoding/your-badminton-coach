// Your Badminton Coach v6 - "Match video" mode: upload, progress, the report, the player with phase overlays and shot clips.
// A separate ES module: if anything in here fails, the photo mode and the Playground (app.js) keep working.
// v6: shots are rated GOOD / OK / FIX and only FIX shots get the full guidance; point winners carry their evidence
// (scoreboard > line judge > where the shuttle landed > too close to call); both skill levels are sliders that
// re-run the coaching step on the server (never the vision step).
"use strict";
import { levelSlider, levelText, levelShort, debounce } from "./levels.js?v=6.0";

const $ = (id) => document.getElementById(id);
const REDUCED = matchMedia("(prefers-reduced-motion: reduce)").matches;
const FONT = '"Schibsted Grotesk", "Helvetica Neue", Arial, sans-serif';
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pc = (p) => (p == null || isNaN(p) ? "--" : `${Math.round(100 * p)}%`);
const fmtT = (s) => { s = Math.max(0, s || 0); const m = Math.floor(s / 60); return `${m}:${String(Math.floor(s % 60)).padStart(2, "0")}`; };
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const zone = (z) => (z || "").replace("-", " ");
const lc = (s) => (s || "").toLowerCase();
const article = (w) => (/^[aeiou]/i.test(w) ? "an" : "a");
const plural = (t) => String(t || "").replace(/\b(smash|push)s\b/gi, "$1es");
const COL = { you: "#1f5fbf", opp: "#c8372d", oppLight: "#ff6a5c", youLight: "#8db4ff", shuttle: "#f2c230", shuttleLight: "#fff3c4", ink: "#16231c", soft: "#5d6b63", rule: "#dfe4e0", unc: "#b8c1bc" };
const SHOT = { net_shot: "Net shot", net_kill: "Net kill", push: "Push", drive: "Drive", drop: "Drop", smash: "Smash", clear: "Clear", lift: "Lift", serve: "Serve", unknown: "Hit", shot: "Hit" };
const HOW = { out: "Out", net: "Into the net", winner: "Clean winner", forced_error: "Forced error", unclear: "Unclear", close: "Too close to call" };
const SRC = { scoreboard: "From the scoreboard", officials: "Called by the line judge", landing: "From where the shuttle landed", unclear: "Too close to call" };
const srcLabel = (o) => (o && (o.source_label || SRC[o.source])) || (o && o.winner ? SRC.landing : SRC.unclear);
const ratingOf = (s) => (s && s.rating ? s.rating.rating : null);

const V = {
  job: null, report: null, caps: null, rally: 0, poll: null, xhr: null, shotIdx: -1, stopAt: null, map: "ends",
  shown: false, loopOn: false, pendingSeek: null, calloutKey: "", clip: null, clipSlow: false,
  lv: { you: null, opp: null }, lvBusy: false, lvSeq: 0,
};

// ------------------------------------------------------------------ API helpers
async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  if (!r.ok) {
    let m = r.statusText;
    try { m = (await r.json()).detail || m; } catch (e) { /* not json */ }
    const err = new Error(typeof m === "string" ? m : JSON.stringify(m));
    err.status = r.status;
    throw err;
  }
  return r.json();
}

// ------------------------------------------------------------------ mode + routing
function setHash(h) { try { history.replaceState(null, "", h); } catch (e) { location.hash = h; } }
function enterVideoMode() {
  if (window.__rallySetMode) window.__rallySetMode("video");
  else show(); // app.js didn't start: run on our own
}
function show() {
  V.shown = true;
  $("vmode").hidden = false;
  document.body.classList.add("video");
  if (!window.__rallySetMode) {
    ["photo", "play", "video"].forEach((k) => { const t = $(`tab-${k}`); if (t) { t.classList.toggle("on", k === "video"); t.setAttribute("aria-selected", String(k === "video")); } });
  }
  if (!V.job) {
    const m = location.hash.match(/^#video\/([0-9a-f]{6,32})(?:\/r(\d+))?/);
    if (m) resume(m[1], m[2] ? Number(m[2]) - 1 : 0);
    else if (!location.hash.startsWith("#video")) setHash("#video");
  } else setHash(`#video/${V.job}${V.report ? `/r${V.rally + 1}` : ""}`);
  startLoop();
}
function hide() {
  V.shown = false;
  $("vmode").hidden = true;
  document.body.classList.remove("video", "v-rallymode");
  const v = $("vc-video");
  if (v && !v.paused) v.pause();
  if (location.hash.startsWith("#video")) setHash(location.pathname);
}
function view(name) {
  $("v-drop-stage").classList.toggle("hidden", name !== "drop");
  $("v-progress").classList.toggle("hidden", name !== "progress");
  $("v-report").classList.toggle("hidden", name !== "report");
}

// ------------------------------------------------------------------ upload + progress
function preset() { const r = document.querySelector('input[name="v-preset"]:checked'); return r ? r.value : "fast"; }
function upload(file) {
  if (!file) return;
  if (!(file.type.startsWith("video/") || /\.(mp4|mov|m4v|webm|mkv|avi)$/i.test(file.name))) {
    failed({ error: `"${file.name}" isn't a video. Upload an MP4, MOV or WebM file.` });
    return;
  }
  if (!V.shown) enterVideoMode();
  stopPolling();
  V.job = null; V.report = null;
  const vid = $("vc-video");
  if (vid) { vid.pause(); vid.removeAttribute("src"); vid.load(); }
  view("progress");
  $("vp-failed").classList.add("hidden");
  $("vp-cancel").classList.remove("hidden");
  $("vp-file").textContent = file.name;
  setProgress({ stage: "upload", label: "Uploading…", progress: 0 });
  $("vp-sub").textContent = "Keep this tab open while it uploads. Once it's in, you can refresh or come back later: the analysis keeps running.";
  const xhr = new XMLHttpRequest();
  V.xhr = xhr;
  xhr.open("POST", `/api/video?filename=${encodeURIComponent(file.name)}&preset=${preset()}`);
  xhr.setRequestHeader("Content-Type", "application/octet-stream");
  xhr.upload.onprogress = (e) => { if (e.lengthComputable) setProgress({ stage: "upload", label: "Uploading…", progress: e.loaded / e.total, upload: true, loaded: e.loaded, total: e.total }); };
  xhr.onload = () => {
    V.xhr = null;
    let d = null;
    try { d = JSON.parse(xhr.responseText); } catch (e) { /* noop */ }
    if (xhr.status >= 200 && xhr.status < 300 && d && d.job_id) { V.job = d.job_id; setHash(`#video/${V.job}`); poll(); }
    else failed({ error: (d && d.detail) || `The upload failed (${xhr.status}).` });
  };
  xhr.onerror = () => { V.xhr = null; failed({ error: "The upload was interrupted. Check the server is still running and try again." }); };
  xhr.send(file);
}

const STAGE_ORDER = ["upload", "scan", "track", "lines", "coach"];
function setProgress(s) {
  const p = Math.max(0, Math.min(1, s.progress || 0));
  $("vp-bar").style.width = `${(100 * p).toFixed(1)}%`;
  $("vp-pct").textContent = `${Math.floor(100 * p)}%`;
  let st = s.stage || "scan";
  if (st === "players") st = "track";
  if (st === "probe" || st === "queue") st = "scan";
  if (st === "done") st = "coach";
  const k = STAGE_ORDER.indexOf(st);
  document.querySelectorAll("#vp-order li").forEach((li, i) => { li.classList.toggle("done", i < k || s.stage === "done"); li.classList.toggle("now", i === k && s.stage !== "done"); });
  $("vp-stage").textContent = s.label || "Working…";
  const bits = [];
  if (s.upload && s.total) bits.push(`${(s.loaded / 1048576).toFixed(0)} of ${(s.total / 1048576).toFixed(0)} MB uploaded.`);
  else if (s.eta != null && isFinite(s.eta)) bits.push(s.eta < 50 ? "Less than a minute to go." : `About ${Math.round(s.eta / 60)} min to go.`);
  if (s.rally && s.n_candidates) bits.push(`Rally ${Math.min(s.rally, s.n_candidates)} of about ${s.n_candidates}.`);
  if (s.elapsed) bits.push(`${fmtT(s.elapsed)} so far.`);
  $("vp-eta").textContent = bits.join(" ");
  if (!s.upload && s.stage !== "queue") $("vp-sub").textContent = "You can refresh or close this tab: the job keeps running and this page picks it up again.";
}
function stopPolling() { clearTimeout(V.poll); V.poll = null; }
async function poll() {
  stopPolling();
  if (!V.job) return;
  let s;
  try { s = await api(`/api/video/${V.job}/status`); }
  catch (e) {
    if (e.status === 404) { failed({ error: e.message }); return; }
    V.poll = setTimeout(poll, 2500);
    return;
  }
  if (s.filename) $("vp-file").textContent = s.filename;
  if (s.state === "done") { setProgress({ ...s, progress: 1, stage: "done", label: "Done" }); loadReport(0); return; }
  if (s.state === "failed" || s.state === "cancelled") { failed(s); return; }
  setProgress(s);
  V.poll = setTimeout(poll, 1000);
}
function failed(s) {
  stopPolling();
  view("progress");
  const f = $("vp-failed");
  f.innerHTML = `<h3>${s.state === "cancelled" ? "Analysis stopped" : "We couldn't analyse that video"}</h3><p>${esc(s.error || "Something went wrong on the server.")}</p><label class="btn" for="vfile">Choose another video</label>`;
  f.classList.remove("hidden");
  $("vp-stage").textContent = s.state === "cancelled" ? "Stopped" : "Analysis failed";
  $("vp-sub").textContent = "";
  $("vp-eta").textContent = "";
  $("vp-cancel").classList.add("hidden");
  document.querySelectorAll("#vp-order li").forEach((li) => li.classList.remove("now"));
}
async function resume(id, rally) {
  V.job = id;
  view("progress");
  $("vp-file").textContent = "Your video";
  $("vp-cancel").classList.remove("hidden");
  try {
    const s = await api(`/api/video/${id}/status`);
    if (s.filename) $("vp-file").textContent = s.filename;
    if (s.state === "done") return loadReport(rally || 0);
    if (s.state === "failed" || s.state === "cancelled") return failed(s);
    setProgress(s);
    poll();
  } catch (e) {
    V.job = null;
    view("drop");
    setHash("#video");
  }
}

// ------------------------------------------------------------------ report
async function loadReport(rally) {
  let rep;
  try { rep = await api(`/api/video/${V.job}/report`); }
  catch (e) { failed({ error: e.message }); return; }
  V.report = rep;
  view("report");
  try { renderReport(rally); } catch (e) { console.warn("report render", e); }
}
function kind() { return V.report.video_type.kind; }
function isRallyMode() { return kind() === "rally" || V.report.rallies.length <= 1; }

function matchHeadline(R) {
  const sm = R.summary || {}, pts = sm.points || { won: 0, lost: 0 };
  const lh = sm.lost_how || {}, L = pts.lost || 0;
  if (!R.rallies.length) return "We could see the court, but not a rally.";
  if (!L) return pts.won ? "You won every point we could call." : "We couldn't call who won any of the points.";
  const out = lh.your_out || 0, net = lh.your_net || 0, err = out + net, win = lh.opp_winner || 0, forced = lh.forced || 0;
  if (err >= win && err >= forced && err > 0) {
    const detail = out >= net ? `${out} of them landed out` : `${net} of them went into the net`;
    return `Most of the points you lost were your own errors: ${err} of ${L}, and ${detail}.`;
  }
  if (win >= forced && win > 0) {
    const z = sm.opp_winner_zones || [], names = sm.zone_names || [];
    let k = -1; z.forEach((v, i) => { if (v && (k < 0 || v > z[k])) k = i; });
    const where = k >= 0 && z[k] > 1 ? `, most often to your ${zone(names[k])}` : "";
    return `Your opponent's winners cost you the most: ${win} of the ${L} points you lost${where}.`;
  }
  if (forced) return `Most points you lost came from being forced into errors: ${forced} of ${L}.`;
  return `You lost ${L} points, but we couldn't see clearly how most of them ended.`;
}
const RALLY_HEAD = {
  won: { winner: "You won the rally with a clean winner.", out: "You won the rally: their shot landed out.", net: "You won the rally: their shot went into the net.", forced_error: "You won the rally by forcing an error." },
  lost: { winner: "You lost the rally to a clean winner.", out: "You lost the rally on a shot that landed out.", net: "You lost the rally on a shot into the net.", forced_error: "You lost the rally to a forced error." },
};
function rallyHeadline(r) {
  const o = r.outcome || {};
  if (!o.winner) return o.close_call ? "Too close to call: we haven't counted this rally." : "We couldn't see how this rally ended, so we haven't counted it.";
  const res = o.winner === "near" ? "won" : "lost";
  return RALLY_HEAD[res][o.how] || (res === "won" ? "You won this rally." : "You lost this rally.");
}

function renderReport(rally = 0, keep = false) {
  const R = V.report, sm = R.summary || {};
  const rallyMode = isRallyMode();
  document.body.classList.toggle("v-rallymode", rallyMode);
  const pts = sm.points || { won: 0, lost: 0, unclear: 0, total: 0 };
  $("vs-you").textContent = String(pts.won);
  $("vs-opp").textContent = String(pts.lost);
  $("vs-you").dataset.v = pts.won; $("vs-opp").dataset.v = pts.lost;
  $("v-score").setAttribute("aria-label", `Points: you ${pts.won}, opponent ${pts.lost}`);
  const n = R.rallies.length;
  $("v-kicker-video").textContent = rallyMode ? `One rally, ${fmtT(R.video.duration)} of video` : `${n} ${n === 1 ? "rally" : "rallies"} from ${fmtT(R.video.duration)} of video`;
  if (rallyMode) {
    const r = R.rallies[0];
    $("v-headline").textContent = r ? rallyHeadline(r) : matchHeadline(R);
    $("vs-source").textContent = r ? plural((r.outcome || {}).reason || "") : "Try a clip where the shuttle is in play.";
  } else {
    $("v-headline").textContent = matchHeadline(R);
    const sb = R.scoreboard && R.scoreboard.used ? ` We read the point winners of ${R.scoreboard.rallies_with_score} rallies from the broadcast scoreboard; the rest come from the line judges or from where the shuttle landed.` : " Point winners come from the line judges, or from where the shuttle landed when it's clear of the lines.";
    const fsb = R.final_score && R.final_score.scoreboard;
    const sbNote = fsb && !(R.scoreboard && R.scoreboard.used) ? ` The broadcast scoreboard reads ${fsb[0]}-${fsb[1]} but didn't change during the video.` : "";
    const unc = pts.unclear ? ` ${pts.unclear} ${pts.unclear === 1 ? "was" : "were"} too close to call and ${pts.unclear === 1 ? "isn't" : "aren't"} counted for either of you.` : "";
    const decided = (pts.won || 0) + (pts.lost || 0);
    const wonTxt = decided === 1 ? (pts.won ? "You won the one point we could call." : "You lost the one point we could call.")
      : decided ? `You won ${pts.won} of the ${decided} points we could call.` : "We couldn't call any of the points.";
    $("vs-source").textContent = `${wonTxt}${unc}${sb}${sbNote}`;
  }
  document.querySelectorAll(".v-kind button").forEach((b) => {
    b.classList.toggle("on", b.dataset.kind === kind());
    b.title = R.video_type.kind_detected && b.dataset.kind === R.video_type.kind_detected ? "What we detected" : "";
  });
  $("v-note").textContent = "The advice is for the near-side player, nearest the camera. After an end change it follows whoever is on the near side.";
  const exp = $("v-exp");
  if (R.mode === "doubles") { exp.innerHTML = `<b>Doubles is experimental.</b>${esc(R.doubles_note || "")}`; exp.classList.remove("hidden"); }
  else exp.classList.add("hidden");
  try { renderLevels(); } catch (e) { console.warn("levels", e); }
  renderNotes(rallyMode);
  renderTimeline();
  try { renderDecided(); } catch (e) { console.warn("decided", e); }
  try { renderFixes(); } catch (e) { console.warn("shots to fix", e); }
  if (!rallyMode) { try { renderStats(); } catch (e) { console.warn("stats", e); } }
  const vid = $("vc-video");
  const src = `/api/video/${V.job}/media`;
  if (vid.getAttribute("src") !== src) { vid.setAttribute("src", src); vid.load(); }
  if (!R.rallies.length) {
    $("vc-title").textContent = "No rallies";
    $("vc-result").textContent = "";
    $("v-shotlist").innerHTML = '<li class="end">We could see the court but no rally. Try a clip where the shuttle is in play.</li>';
    return;
  }
  if (keep) { reselectRally(Math.min(Math.max(0, rally), R.rallies.length - 1)); return; }
  selectRally(Math.min(Math.max(0, rally), R.rallies.length - 1), false);
}
// after the levels changed: refresh the rally's panels without moving the playhead
function reselectRally(k) {
  const R = V.report, r = R.rallies[k];
  V.rally = k; V.calloutKey = "";
  r._phases = null;
  resultBadge(r);
  renderStrip(r); renderShotList(r);
  try { renderWinTimeline(r); } catch (e) { /* optional */ }
  if (isRallyMode()) renderNotes(true);
  renderRallyNote(r);
  document.querySelectorAll("#v-timeline button").forEach((b) => b.classList.toggle("cur", Number(b.dataset.r) === k));
}
function resultBadge(r) {
  const res = $("vc-result"), o = r.outcome || {};
  res.className = `v-result ${r.result}`;
  const what = r.result === "won" ? "Your point" : r.result === "lost" ? "Their point" : "Too close to call";
  res.innerHTML = `${esc(what)}<span class="v-src">${esc(r.result === "unclear" ? (o.close_call ? "not counted" : "not counted: we couldn't see the end") : srcLabel(o))}</span>`;
  res.title = o.reason || "";
}

function renderNotes(rallyMode) {
  const R = V.report, sm = R.summary || {};
  let notes = sm.takeaways || [];
  if (rallyMode && R.rallies.length) notes = rallyTakeaways(R.rallies[V.rally] || R.rallies[0]);
  const nn = Math.min(3, notes.length);
  $("vn-sub").textContent = rallyMode ? "From this rally, most important first." : nn === 1 ? `The one thing that cost you the most across ${R.rallies.length} rallies.` : `The ${nn} things that cost you the most across ${R.rallies.length} rallies, most important first.`;
  $("v-takeaways").innerHTML = notes.slice(0, 3).map((t) => `<li><h3>${esc(plural(t.title))}</h3><p>${esc(plural(t.text))}</p></li>`).join("")
    || "<li><h3>Nothing to note yet</h3><p>We need at least one rally with tracked shots.</p></li>";
  const well = rallyMode && R.rallies.length ? rallyWell(R.rallies[V.rally] || R.rallies[0]) : sm.did_well;
  $("v-well").classList.toggle("hidden", !well);
  if (well) $("v-well-text").textContent = plural(well.text);
  const keys = (sm.key_moments || []).slice(0, 8);
  $("v-keys").innerHTML = keys.map((k) => {
    const r = R.rallies[k.rally]; if (!r) return "";
    const why = (k.why || []).filter((w) => !/^(lost|won) point$/i.test(w)).slice(0, 2).map((w, i) => (i ? lc(w.charAt(0)) + w.slice(1) : w)).join(", ");
    const res = r.result === "won" ? "Your point" : r.result === "lost" ? "Their point" : "Not counted";
    return `<li><button type="button" data-r="${k.rally}"><b>Rally ${k.rally + 1}</b><span class="why">${esc(plural(why) || "A close rally")}</span><span class="r"><i class="key ${r.result === "won" ? "you" : r.result === "lost" ? "opp" : ""}"></i>${res}, <span class="tm">${fmtT(r.t0)}</span></span></button></li>`;
  }).join("") || '<li class="small" style="padding:12px 0">No rally stood out.</li>';
  $("v-keys").querySelectorAll("button").forEach((b) => (b.onclick = () => {
    selectRally(Number(b.dataset.r), true);
    $("v-player").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" });
  }));
}

function rallyTakeaways(r) {
  const out = [];
  const o = r.outcome || {};
  if (r.biggest_miss) {
    const bm = r.biggest_miss;
    out.push({ title: "The shot to change", text: bm.same_shot
      ? `At ${fmtT(bm.t)} your ${lc(bm.played)} was the right stroke. Placed to the ${bm.best_zone}, it would have been worth about ${Math.round(100 * bm.delta)} more points in 100.`
      : `At ${fmtT(bm.t)} you played ${article(lc(bm.played))} ${lc(bm.played)}. ${cap(article(lc(bm.best)))} ${lc(bm.best)} was worth about ${Math.round(100 * bm.delta)} more points in 100.` });
  }
  if (r.turning_point) out.push({ title: "The turning point", text: `Your chance of winning the rally dropped by ${Math.round(-100 * r.turning_point.drop)} points at ${fmtT(r.turning_point.t)}, after ${r.turning_point.side === "near" ? "your" : "their"} shot.` });
  const recs = r.shots.filter((s) => s.side === "near" && s.feedback && s.feedback.recovery && s.feedback.recovery.distance_m != null);
  if (recs.length) {
    const late = recs.filter((s) => s.feedback.recovery.late).length;
    const avg = recs.reduce((a, s) => a + s.feedback.recovery.distance_m, 0) / recs.length;
    out.push({ title: late ? "Get back sooner" : "Good recovery", text: `${late} of your ${recs.length} recoveries were late. On average you were ${avg.toFixed(1)} m from the ideal spot when they hit.` });
  }
  if (out.length < 3) out.push({ title: o.winner ? (o.winner === "near" ? "How you won it" : "How it ended") : "How it ended", text: o.reason || "We couldn't see how this rally ended." });
  return out.slice(0, 3);
}

// the best of your GOOD shots in one rally, for the rally view's "What you did well"
function rallyWell(r) {
  const good = r.shots.filter((s) => s.side === "near" && ratingOf(s) === "good");
  const rated = r.shots.filter((s) => s.side === "near" && ratingOf(s));
  if (!good.length) return null;
  const best = good.find((s) => s.rating.why === "won_point") || good[0];
  return { text: `${best.rating.note}. ${good.length} of your ${rated.length} rated shots in this rally were good.` };
}
// how each point was decided, and the points we didn't count
function renderDecided() {
  const R = V.report, src = R.outcome_sources || {};
  const parts = [["scoreboard", "from the scoreboard"], ["officials", "called by the line judge"], ["landing", "from where the shuttle landed"], ["unclear", "too close to call"]]
    .filter(([k]) => src[k]).map(([k, w]) => `${src[k]} ${w}`);
  const off = R.officials_summary || {};
  let txt = parts.length ? `How the points were decided: ${parts.join(", ")}.` : "";
  if (off.rallies && !off.judges_visible) txt += " No line judges were in view after the rallies.";
  else if (off.rallies) txt += ` Line judges were in view after ${off.judges_visible} of ${off.rallies} rallies${off.signal_read ? `, and we read a clear signal ${off.signal_read === 1 ? "once" : `${off.signal_read} times`}` : ", but none signalled clearly while the camera was on the court"}.`;
  $("v-decided").textContent = txt;
  const unc = R.rallies.map((r, i) => ({ r, i })).filter((x) => x.r.result === "unclear");
  const wrap = $("v-unclear-wrap");
  wrap.classList.toggle("hidden", !unc.length || isRallyMode());
  $("v-unclear").innerHTML = unc.map(({ r, i }) => `<li><button type="button" data-r="${i}"><b>Rally ${i + 1}</b> <span class="tm">${fmtT(r.t0)}</span><span class="why">${esc((r.outcome || {}).reason || "We couldn't see how it ended.")}</span></button></li>`).join("");
  $("v-unclear").querySelectorAll("button").forEach((b) => (b.onclick = () => { selectRally(Number(b.dataset.r), true); $("v-player").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" }); }));
}
// two sliders: changing a level re-runs the coaching step on the server (a few seconds), never the vision step
function renderLevels() {
  const R = V.report, L = R.levels || {}, wrap = $("v-levels");
  wrap.classList.toggle("hidden", R.mode === "doubles");
  if (R.mode === "doubles") return;
  const send = debounce(() => sendLevels(), 650);
  if (!V.lv.you) {
    V.lv.you = levelSlider($("v-lvl-you"), { id: "v-you", label: "Your level", who: "you", value: L.you != null ? L.you : 2,
      onInput: () => { V.lvDirty = true; send(); } });
    V.lv.opp = levelSlider($("v-lvl-opp"), { id: "v-opp", label: "Opponent's level", who: "opp", value: L.opponent != null ? L.opponent : 2,
      onInput: () => { V.lvDirty = true; V.oppSet = true; send(); }, onReset: () => { V.oppSet = false; sendLevels(); } });
  }
  if (!V.lvBusy) {
    V.lv.you.set(L.you != null ? L.you : 2);
    V.lv.opp.set(L.opponent != null ? L.opponent : 2);
    V.oppSet = L.opponent_source === "set";
  }
  V.lv.you.setNote("Sets your movement and accuracy, and which shots count as realistic for you.");
  const est = L.opponent_estimate;
  V.lv.opp.setEstimate(est ? est.level : null, est
    ? `The mark is our estimate from their stance over ${est.n_poses} poses: ${levelText(est.level).toLowerCase()}.`
    : "We couldn't read their stance, so it starts at advanced.");
}
async function sendLevels() {
  if (!V.job || !V.lv.you) return;
  const body = { you_level: V.lv.you.value(), opp_level: V.oppSet ? V.lv.opp.value() : null };
  V.lvBusy = true;
  levelsState("Updating the coaching…");
  try {
    const r = await api(`/api/video/${V.job}/levels`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    V.lvSeq = r.seq;
    pollLevels();
  } catch (e) { V.lvBusy = false; levelsState(`Couldn't update: ${e.message}`); }
}
function levelsState(t) {
  $("v-lvl-state").textContent = t || "";
  $("v-levels").classList.toggle("busy", !!V.lvBusy);
  [V.lv.you, V.lv.opp].forEach((x) => x && x.setBusy(!!V.lvBusy));
}
async function pollLevels() {
  clearTimeout(V.lvPoll);
  let s;
  try { s = await api(`/api/video/${V.job}/status`); } catch (e) { V.lvPoll = setTimeout(pollLevels, 1200); return; }
  const rc = s.recoach || {};
  if (rc.state === "failed") { V.lvBusy = false; levelsState(`Couldn't update the coaching${rc.error ? `: ${rc.error}` : "."}`); return; }
  if (rc.state === "done" && (rc.done_seq || 0) >= V.lvSeq) {
    const keepT = $("vc-video").currentTime, keepR = V.rally;
    let rep;
    try { rep = await api(`/api/video/${V.job}/report`); } catch (e) { V.lvPoll = setTimeout(pollLevels, 1000); return; }
    V.report = rep;
    V.lvBusy = false;
    try { renderReport(keepR, true); } catch (e) { console.warn(e); }
    try { if (!isNaN(keepT)) $("vc-video").currentTime = keepT; } catch (e) { /* noop */ }
    levelsState(`Updated: you ${levelShort(rep.levels.you).toLowerCase()}, your opponent ${levelShort(rep.levels.opponent).toLowerCase()}.`);
    return;
  }
  V.lvPoll = setTimeout(pollLevels, 700);
}

function renderTimeline() {
  const R = V.report, tl = $("v-timeline");
  const keys = new Set(((R.summary || {}).key_moments || []).map((k) => k.rally));
  const maxN = Math.max(4, ...R.rallies.map((r) => r.n_shots || 1));
  const word = { won: "your point", lost: "their point", unclear: "too close to call, not counted" };
  tl.innerHTML = R.rallies.map((r, i) => `<button type="button" role="listitem" class="${r.result}${keys.has(i) ? " key" : ""}" data-r="${i}" aria-label="Rally ${i + 1}: ${word[r.result] || r.result}, ${r.n_shots} shots"><i style="height:${(18 + 82 * (r.n_shots || 1) / maxN).toFixed(1)}%"></i></button>`).join("");
  try { renderRallyMenu(); } catch (e) { console.warn("rally menu", e); }
  tl.querySelectorAll("button").forEach((b) => {
    b.onclick = () => selectRally(Number(b.dataset.r), true);
    const r = R.rallies[Number(b.dataset.r)];
    tipOn(b, () => `Rally ${Number(b.dataset.r) + 1}: ${word[r.result] || r.result} (${lc(srcLabel(r.outcome))}), ${r.n_shots} shots, at ${fmtT(r.t0)}`);
  });
}

// ------------------------------------------------------------------ the player
function rallyObj() { return V.report && V.report.rallies[V.rally]; }
function renderRallyMenu() {
  const R = V.report, nav = $("vc-rallynav"), sel = $("vc-rsel");
  if (!R || !nav || !sel) return;
  const many = R.rallies.length > 1;
  nav.hidden = !many;
  if (!many) return;
  const word = { won: "your point", lost: "their point", unclear: "too close to call" };
  sel.innerHTML = R.rallies.map((r, i) => `<option value="${i}">Rally ${i + 1} of ${R.rallies.length}, ${fmtT(r.t0)}, ${word[r.result] || r.result}</option>`).join("");
  sel.value = String(V.rally || 0);
}
function syncRallyNav() {
  const R = V.report; if (!R) return;
  const n = R.rallies.length, k = V.rally;
  const sel = $("vc-rsel"); if (sel) sel.value = String(k);
  const p = $("vc-rprev"), nx = $("vc-rnext");
  if (p) p.disabled = k <= 0;
  if (nx) nx.disabled = k >= n - 1;
}
function gotoRally(d) {
  const R = V.report; if (!R) return;
  const k = Math.max(0, Math.min(R.rallies.length - 1, V.rally + d));
  if (k !== V.rally) selectRally(k, true);
}
function selectRally(k, play) {
  const R = V.report; if (!R || !R.rallies[k]) return;
  endClip();
  V.rally = k; V.shotIdx = -1; V.calloutKey = "";
  const r = R.rallies[k];
  setHash(`#video/${V.job}/r${k + 1}`);
  $("vc-title").textContent = R.rallies.length > 1 ? `Rally ${k + 1} of ${R.rallies.length}` : "The rally";
  try { syncRallyNav(); } catch (e) { /* nav is optional */ }
  resultBadge(r);
  document.querySelectorAll("#v-timeline button").forEach((b) => b.classList.toggle("cur", Number(b.dataset.r) === k));
  document.querySelectorAll("#v-keys button").forEach((b) => b.classList.toggle("cur", Number(b.dataset.r) === k));
  const dl = $("vc-dl");
  if (V.caps && V.caps.ffmpeg) { dl.hidden = false; dl.href = `/api/video/${V.job}/clip/${k}`; } else dl.hidden = true;
  renderStrip(r);
  renderShotList(r);
  try { renderWinTimeline(r); } catch (e) { console.warn("win timeline", e); }
  if (isRallyMode()) renderNotes(true);
  renderRallyNote(r);
  seek(r.t0 - 0.3, play);
  if (play) V.stopAt = r.t1 + 1.0;
}
function renderRallyNote(r) {
  const mine = r.shots.filter((x) => x.side === "near" && x.feedback);
  const recs = mine.filter((x) => x.feedback.recovery && x.feedback.recovery.distance_m != null);
  const late = recs.filter((x) => x.feedback.recovery.late).length;
  const given = mine.length ? mine.reduce((a, x) => a + Math.max(0, x.feedback.delta), 0) / mine.length : null;
  const q = r.quality || {};
  const o = r.outcome || {};
  const how = !o.winner ? (o.close_call ? "Too close to call" : "Couldn't see the end") : `${HOW[o.how] || "Point"}${o.call && o.call !== "CLOSE" && o.how !== "net" ? `, ${lc(o.call)}` : ""}`;
  const rows = r.mode === "doubles" ? [
    ["Length", `${(r.t1 - r.t0).toFixed(1)} s, ${r.shots.length} hits`],
    ["Starts at", fmtT(r.t0)],
    ["Your pair front and back", r.formation ? `${Math.round(100 * r.formation.near.attack)}% of the rally` : "-"],
    ["Your pair side by side", r.formation ? `${Math.round(100 * r.formation.near.defence)}% of the rally` : "-"],
    ["Gap where it landed", r.coverage_gap && r.coverage_gap.landing_to_nearest_m != null ? `${r.coverage_gap.landing_to_nearest_m.toFixed(1)} m to the nearest player` : "-"],
    ["How it ended", how],
    ["Shuttle seen", q.shuttle_obs != null ? `${Math.round(100 * q.shuttle_obs)}% of frames` : "-"],
  ] : [
    ["Length", `${(r.t1 - r.t0).toFixed(1)} s, ${r.shots.length} ${r.shots.length === 1 ? "shot" : "shots"}`],
    ["Starts at", fmtT(r.t0)],
    ["Your shots we compared", String(mine.length)],
    ["Win chance given away", given == null ? "-" : `${Math.round(100 * given)}% a shot`],
    ["Late recoveries", recs.length ? `${late} of ${recs.length}` : "-"],
    ["How it ended", how],
    ["Decided by", srcLabel(o)],
    ["Your shots: good, fine, to fix", r.ratings ? `${r.ratings.good}, ${r.ratings.ok}, ${r.ratings.fix}` : "-"],
    ["Shuttle seen", q.shuttle_obs != null ? `${Math.round(100 * q.shuttle_obs)}% of frames` : "-"],
  ];
  const html = `<h2>${V.report.rallies.length > 1 ? `Rally ${V.rally + 1} in numbers` : "This rally in numbers"}</h2><dl class="kv">${rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join("")}</dl>`;
  $("v-rallynote").innerHTML = html;
  $("v-rallynote").classList.remove("hidden");
  $("v-rallynote-m").innerHTML = html;
}
// one line: your chance of winning the rally after each shot (2 px line, dots with a white ring, 50% reference)
function renderWinTimeline(r) {
  const el = $("v-wintl"), wrap = $("v-wintl-wrap");
  V.wintlRally = r;
  const pts = (r.win_timeline || []).filter((q) => q && q.p_you != null);
  if (pts.length < 2) { wrap.classList.add("hidden"); return; }
  wrap.classList.remove("hidden");
  const W = chartW(el), H = 190, l = 40, rgt = 12, top = 10, bot = 26;
  const t0 = r.t0, t1 = Math.max(r.t1, pts[pts.length - 1].t);
  const X = (t) => l + (W - l - rgt) * (t - t0) / Math.max(0.1, t1 - t0), Y = (p) => top + (H - top - bot) * (1 - p);
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Your chance of winning the rally after each shot: ${esc(pts.map((q) => `${fmtT(q.t)} ${Math.round(100 * q.p_you)}%`).join(", "))}">`;
  [0, 0.25, 0.75, 1].forEach((g) => { s += `<line x1="${l}" x2="${W - rgt}" y1="${Y(g)}" y2="${Y(g)}" stroke="${COL.rule}" stroke-width="1"/><text x="${l - 8}" y="${Y(g) + 4}" text-anchor="end">${Math.round(100 * g)}%</text>`; });
  s += `<line x1="${l}" x2="${W - rgt}" y1="${Y(0.5)}" y2="${Y(0.5)}" stroke="${COL.soft}" stroke-width="1.5" stroke-dasharray="6 4"/><text x="${l - 8}" y="${Y(0.5) + 4}" text-anchor="end">50%</text>`;
  s += `<text x="${l}" y="${H - 6}">${fmtT(t0)}</text><text x="${W - rgt}" y="${H - 6}" text-anchor="end">${fmtT(t1)}</text>`;
  s += `<path d="${pts.map((q, i) => `${i ? "L" : "M"}${X(q.t).toFixed(1)} ${Y(q.p_you).toFixed(1)}`).join("")}" fill="none" stroke="${COL.you}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>`;
  pts.forEach((q) => {
    s += `<g data-tip="${fmtT(q.t)}, after ${q.side === "near" ? "your" : "their"} shot: ${Math.round(100 * q.p_you)}%"><circle cx="${X(q.t).toFixed(1)}" cy="${Y(q.p_you).toFixed(1)}" r="10" fill="transparent"/><circle cx="${X(q.t).toFixed(1)}" cy="${Y(q.p_you).toFixed(1)}" r="4" fill="${q.side === "near" ? COL.you : "#fff"}" stroke="${q.side === "near" ? "#fff" : COL.you}" stroke-width="2"/></g>`;
  });
  el.innerHTML = s + "</svg>" + `<p class="small" style="margin-top:8px">Filled dots follow your shots, open dots follow theirs.</p>`;
  bindTips(el);
}
function renderStrip(r) {
  const st = $("vc-strip"), span = Math.max(0.5, r.t1 - r.t0 + 0.6);
  st.innerHTML = '<i class="head" id="vc-head"></i>' + r.shots.map((s, i) => {
    const rt = s.side === "near" ? ratingOf(s) : null;
    const bad = rt ? rt === "fix" : (s.side === "near" && s.feedback && s.feedback.delta > 0.08);
    return `<button type="button" class="${s.side}${bad ? " bad" : ""}${rt === "good" ? " good" : ""}" data-i="${i}" style="left:${(100 * (s.t - r.t0 + 0.3) / span).toFixed(2)}%" aria-label="Hit ${i + 1}: ${s.side === "near" ? "you" : "opponent"}, ${lc(SHOT[s.type] || s.type)}">${i + 1}</button>`;
  }).join("");
  st.querySelectorAll("button").forEach((b) => {
    const s = r.shots[Number(b.dataset.i)];
    b.onclick = () => gotoShot(Number(b.dataset.i));
    tipOn(b, () => `${s.side === "near" ? "You" : "Opponent"}: ${SHOT[s.type] || s.type}${s.feedback ? `, ${pc(s.feedback.played.p_win)} win chance` : ""}${ratingOf(s) === "good" ? ". Well played" : ratingOf(s) === "fix" ? ". One to fix" : ""}`);
  });
}
function shotLine(s) {
  const fb = s.feedback;
  const name = SHOT[s.type] || s.type;
  if (s.type === "serve") return { what: "<b>Serve</b>", sub: "" };
  if (s.mode === "doubles" || s.type === "shot") return { what: "<b>Hit</b>", sub: "" };
  if (!fb) {
    if (s.side === "near" && ratingOf(s) === "good") return { what: `<b>${esc(name)}</b> <span class="good-note">${esc(s.rating.note)}</span>`, sub: "" };
    return { what: `<b>${esc(name)}</b>`, sub: s.side === "near" ? (ratingOf(s) === "fix" ? "The shot that ended the rally." : "The last shot: nothing to compare.") : "" };
  }
  const p = fb.played, b = fb.best, d = Math.round(100 * fb.delta);
  let what;
  if (s.side === "near") {
    const rt = ratingOf(s);
    if (rt === "good") what = `<b>${esc(p.label)}</b> <span class="good-note">${esc(s.rating.note)}</span>`;
    else if (rt === "ok") what = `<b>${esc(p.label)}</b> (${pc(p.p_win)}), fine choice`;
    else if (fb.delta > 0.03) what = p.shot === b.shot
      ? `<b>${esc(p.label)}</b> (${pc(p.p_win)}). Better placed to the ${esc(zone(b.zone))}: <span class="delta">+${d}%</span>`
      : `<b>${esc(p.label)}</b> (${pc(p.p_win)}). Better: ${article(lc(b.label))} ${esc(lc(b.label))} to the ${esc(zone(b.zone))}, <span class="delta">+${d}%</span>`;
    else what = rt === "fix" ? `<b>${esc(p.label)}</b> (${pc(p.p_win)})` : `<b>${esc(p.label)}</b> (${pc(p.p_win)}), a good choice`;
  } else {
    if (fb.delta > 0.03) what = p.shot === b.shot
      ? `<b>${esc(p.label)}</b>. Better for them to the ${esc(zone(b.zone))}, +${d}%`
      : `<b>${esc(p.label)}</b>. Their best was ${article(lc(b.label))} ${esc(lc(b.label))}, +${d}% for them`;
    else what = `<b>${esc(p.label)}</b>, their best option`;
  }
  let sub = "";
  if (s.side === "near" && fb.recovery && fb.recovery.distance_m != null && (ratingOf(s) !== "good" || fb.recovery.late)) {
    const rc = fb.recovery;
    sub = rc.late ? `<span class="late">Late recovery:</span> ${rc.distance_m.toFixed(1)} m from the ideal spot when they hit.` : `Recovered to within ${rc.distance_m.toFixed(1)} m of the ideal spot.`;
    if (rc.reply) sub += ` Expect ${article(lc(rc.reply))} ${esc(lc(rc.reply))}.`;
  } else if (s.side === "far" && fb.options) {
    sub = "Their options: " + fb.options.slice(0, 3).map((o) => `${esc(lc(o.label))} ${pc(o.p_win)}`).join(", ") + ".";
  }
  return { what, sub };
}
function renderShotList(r) {
  const ol = $("v-shotlist");
  const rows = r.shots.map((s, i) => {
    const l = shotLine(s);
    const rt = s.side === "near" ? ratingOf(s) : null;
    return `<li data-i="${i}"${rt ? ` class="r-${rt}"` : ""}><span class="tm">${fmtT(s.t)}</span><span class="who ${s.side}">${s.side === "near" ? "You" : "Opponent"}</span><span class="what">${l.what}</span>${l.sub ? `<span class="sub">${l.sub}</span>` : ""}</li>`;
  });
  const o = r.outcome || {};
  const why = r.why ? `<span class="why-title">${esc(r.why.title)}.</span> ${esc(plural(r.why.text))}` : esc(plural(o.reason || ""));
  rows.push(`<li class="end"><b>${o.winner ? (o.winner === "near" ? "Point to you." : "Point to them.") : "Too close to call: not counted."}</b>${o.winner ? ` <span class="v-src">${esc(srcLabel(o))}.</span>` : ""} ${why}</li>`);
  ol.innerHTML = rows.join("");
  ol.querySelectorAll("li[data-i]").forEach((li) => (li.onclick = () => gotoShot(Number(li.dataset.i))));
  // your worst shots in this rally: a small "Watch this shot" link on the row
  (r.shot_clips || []).forEach((c) => {
    const li = ol.querySelector(`li[data-i="${c.shot}"]`);
    if (!li) return;
    li.classList.add("fix");
    const b = document.createElement("button");
    b.type = "button"; b.className = "textbtn watch"; b.textContent = "Watch this shot";
    b.onclick = (e) => { e.stopPropagation(); playClip(c); $("v-player").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" }); };
    (li.querySelector(".sub") || li).appendChild(b);
  });
  const n = r.shots.filter((s) => s.side === "near" && s.feedback).length;
  $("vs-shots-title").textContent = V.report.rallies.length > 1 ? `Rally ${V.rally + 1}, shot by shot` : "Shot by shot";
  const rc = r.ratings || {};
  const nm = (rc.good || 0) + (rc.ok || 0) + (rc.fix || 0);
  $("vs-shots-note").textContent = r.mode === "doubles" ? "Doubles: hits and outcome only." : `${r.shots.length} ${r.shots.length === 1 ? "shot" : "shots"}.${nm ? ` Of yours: ${rc.good || 0} good, ${rc.ok || 0} fine, ${rc.fix || 0} to fix.` : ""}`;
}
function gotoShot(i) {
  const r = rallyObj(); if (!r || !r.shots[i]) return;
  V.shotIdx = i;
  V.stopAt = null;
  endClip();
  $("vc-video").pause();
  seek(r.shots[i].t + 0.05, false);
  markShot(i);
}
function step(d) {
  const r = rallyObj(); if (!r || !r.shots.length) return;
  const t = $("vc-video").currentTime;
  let i = currentShot(r, t);
  i = d > 0 ? (i < 0 ? 0 : Math.min(r.shots.length - 1, i + 1)) : Math.max(0, (t - r.shots[Math.max(0, i)].t > 0.4 ? i : i - 1));
  gotoShot(i);
}
function markShot(i) {
  document.querySelectorAll("#v-shotlist li[data-i]").forEach((li) => li.classList.toggle("cur", Number(li.dataset.i) === i));
  document.querySelectorAll("#vc-strip button").forEach((b) => b.classList.toggle("cur", Number(b.dataset.i) === i));
}
function seek(t, play) {
  const vid = $("vc-video");
  t = Math.max(0, t);
  const go = () => {
    try { vid.currentTime = t; } catch (e) { /* not seekable yet */ }
    if (play) { const p = vid.play(); if (p && p.catch) p.catch(() => {}); }
  };
  if (vid.readyState >= 1) go();
  else { V.pendingSeek = [t, play]; vid.addEventListener("loadedmetadata", () => { if (V.pendingSeek) { const [a, b] = V.pendingSeek; V.pendingSeek = null; t = a; play = b; go(); } }, { once: true }); }
}
function currentShot(r, t) {
  let k = -1;
  r.shots.forEach((s, i) => { if (s.t <= t + 0.02) k = i; });
  return k;
}
function togglePlay() {
  const vid = $("vc-video"), r = rallyObj(); if (!r) return;
  if (!vid.paused) { vid.pause(); return; }
  if (V.clip) {
    if (V.clip.frozen || V.clip.pass >= 3) { playClip(V.clip.c); return; }
    const p0 = vid.play(); if (p0 && p0.catch) p0.catch(() => {});
    return;
  }
  const t = vid.currentTime;
  if (t < r.t0 - 0.8 || t > r.t1 + 0.6) { try { vid.currentTime = Math.max(0, r.t0 - 0.3); } catch (e) { /* noop */ } }
  V.stopAt = r.t1 + 1.0;
  const p = vid.play(); if (p && p.catch) p.catch(() => {});
}

// ------------------------------------------------------------------ overlays, synced to the video's clock
function startLoop() {
  if (V.loopOn) return;
  V.loopOn = true;
  const tick = () => {
    if (!V.shown) { V.loopOn = false; return; }
    requestAnimationFrame(tick);
    try { frame(); } catch (e) { /* the overlay must never throw from the loop */ }
  };
  requestAnimationFrame(tick);
}
function projector(r, vr) {
  // court metres -> canvas px, via the rally's camera (geom.P projects into a geom.w x geom.h image)
  const g = r.geom;
  if (!g || !g.P) return null;
  const P = g.P;
  return (x, y, z = 0) => {
    const w = P[2][0] * x + P[2][1] * y + P[2][2] * z + P[2][3];
    const u = (P[0][0] * x + P[0][1] * y + P[0][2] * z + P[0][3]) / w / g.w, v = (P[1][0] * x + P[1][1] * y + P[1][2] * z + P[1][3]) / w / g.h;
    return [vr.x + u * vr.w, vr.y + v * vr.h];
  };
}
// ------------------------------------------------------------------ phases (from the hit times)
// incoming: from the opponent's hit to YOUR contact -> your recommendation (it never shows after your contact)
// outgoing: from your contact to their next hit -> nothing recommended on the footage
const REPLY_LEAD = 0.4;
function phasesOf(r) {
  if (r._phases) return r._phases;
  let ph = r.phases;
  if (!ph) { // reports from before v2: same rule as video/advice.py phase_windows
    ph = [];
    r.shots.forEach((s, k) => {
      if (s.side !== "near") return;
      if (k > 0 && r.shots[k - 1].side !== "near") ph.push({ kind: "incoming", shot: k, t0: r.shots[k - 1].t, t1: s.t, reply_from: Math.max(r.shots[k - 1].t, s.t - REPLY_LEAD) });
      const nx = k + 1 < r.shots.length ? r.shots[k + 1].t : r.t1;
      ph.push({ kind: "outgoing", shot: k, t0: s.t, t1: Math.max(s.t, nx) });
    });
  }
  r._phases = ph;
  return ph;
}
function phaseAt(r, t) {
  for (const p of phasesOf(r)) if (t >= p.t0 && t < p.t1) return p;
  if (r.end && r.end.t != null && t >= r.end.t) return { kind: "end" };
  return { kind: "none" };
}
// what to draw for your contact k: the v2 `advice`, or (older reports) the same recommendation stored in `feedback`
function adviceOf(r, k) {
  const s = r.shots[k];
  if (!s) return null;
  if (s.advice) return s.advice;
  const fb = s.feedback;
  if (!fb || !fb.best || !fb.best.target_court) return null;
  return { best: fb.best, reply: null, recovery: fb.recovery && fb.recovery.ideal ? { point: fb.recovery.ideal } : null, draw: { ok: true }, legacy: true };
}
// draw on the footage only if the ring lands inside the detected court and the flight stays in the frame
function drawable(r, a, pr) {
  if (!a || !a.draw || !a.draw.ok || !pr || !r.geom || !r.geom.corners_n) return false;
  const c = r.geom.corners_n.map(([x, y]) => [x * 1000, y * 1000]);
  const g = r.geom;
  const tc = a.best.target_court;
  const P = g.P, inside = (u, v) => inPoly([u * 1000, v * 1000], c);
  for (let i = 0; i < 24; i++) {
    const ang = (i / 24) * Math.PI * 2, x = tc[0] + 0.42 * Math.cos(ang), y = tc[1] + 0.42 * Math.sin(ang);
    const w = P[2][0] * x + P[2][1] * y + P[2][3];
    const u = (P[0][0] * x + P[0][1] * y + P[0][3]) / w / g.w, v = (P[1][0] * x + P[1][1] * y + P[1][3]) / w / g.h;
    if (!inside(u, v)) return false;
  }
  const path = a.best.path_px || [];
  return !path.some((q) => q[0] < -0.02 || q[0] > 1.02 || q[1] < -0.02 || q[1] > 1.02);
}
function inPoly(p, poly) {
  let ins = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > p[1]) !== (yj > p[1]) && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi + 1e-12) + xi) ins = !ins;
  }
  return ins;
}
// the rally whose camera matches the playback time (the stitched match mixes cameras and venues)
function rallyAt(t) {
  const R = V.report; if (!R) return null;
  if (V.clip) return R.rallies[V.clip.c.rally];
  const cur = R.rallies[V.rally];
  if (cur && t >= cur.t0 - 1 && t <= cur.t1 + 2.5) return cur;
  return R.rallies.find((r) => t >= r.t0 - 0.5 && t <= r.t1 + 1.0) || null;
}
function strokePath(g, pts, color, width, dash) {
  g.save(); g.lineCap = "round"; g.lineJoin = "round"; g.strokeStyle = color; g.lineWidth = width;
  if (dash) g.setLineDash(dash);
  poly(g, pts); g.stroke(); g.restore();
}
function drawRing(g, pts, u, alpha = 1) {
  g.save(); g.globalAlpha = alpha; g.fillStyle = "rgba(242,194,48,0.30)"; poly(g, pts); g.fill();
  g.strokeStyle = COL.shuttle; g.lineWidth = 2.4 * u; g.stroke(); g.restore();
}
function drawRecovery(g, pts, u, alpha = 1) {
  g.save(); g.globalAlpha = alpha; g.strokeStyle = "#fff"; g.lineWidth = 2.4 * u; g.setLineDash([6 * u, 5 * u]);
  g.shadowColor = "rgba(0,0,0,.5)"; g.shadowBlur = 4 * u; poly(g, pts); g.stroke(); g.restore();
}
function drawReply(g, pts, u, alpha = 1) {
  g.save(); g.globalAlpha = alpha; g.strokeStyle = COL.oppLight; g.lineWidth = 2 * u; g.setLineDash([7 * u, 6 * u]); g.lineCap = "round";
  g.shadowColor = "rgba(0,0,0,.45)"; g.shadowBlur = 3 * u; poly(g, pts); g.stroke(); g.restore();
}
function frame() {
  const vid = $("vc-video"), cv = $("vc-canvas");
  if (!vid || !cv || !V.report || $("v-report").classList.contains("hidden")) return;
  const t = vid.currentTime;
  const sel = rallyObj();
  if (sel && V.stopAt != null && t >= V.stopAt && !vid.paused && !V.clip) {
    V.stopAt = null;
    const auto = $("vc-auto");
    if (auto && auto.checked && !isRallyMode() && V.rally < V.report.rallies.length - 1) selectRally(V.rally + 1, true);
    else vid.pause();
  }
  if (V.clip) clipTick(vid, t);
  const btn = $("vc-play");
  btn.classList.toggle("playing", !vid.paused);
  const lbl = vid.paused ? (V.clip ? "Play shot" : "Play rally") : "Pause";
  if (btn.querySelector("span").textContent !== lbl) btn.querySelector("span").textContent = lbl;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const cw = cv.clientWidth, ch = cv.clientHeight;
  if (cv.width !== Math.round(cw * dpr) || cv.height !== Math.round(ch * dpr)) { cv.width = Math.round(cw * dpr); cv.height = Math.round(ch * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, cw, ch);
  const dbg = { t: +t.toFixed(3), rally: null, kind: "none", shot: null, ring: false, reply: false, recovery: false, ringPts: null, courtPoly: null, frozen: !!(V.clip && V.clip.frozen), fallback: false, rating: null };
  window.__ybcPhase = dbg;
  const r = rallyAt(t);
  if (sel) { const head = $("vc-head"); if (head) { const span = Math.max(0.5, sel.t1 - sel.t0 + 0.6); head.style.left = `${Math.max(0, Math.min(100, 100 * (t - sel.t0 + 0.3) / span))}%`; } }
  if (!r) { setCallout(null); return; }
  const ri = V.report.rallies.indexOf(r);
  dbg.rally = ri;
  const vr = { x: 0, y: 0, w: cw, h: ch };
  const P = (p) => [vr.x + p[0] * vr.w, vr.y + p[1] * vr.h];
  const u = Math.max(0.8, Math.min(1.25, vr.w / 1200));
  const pr = projector(r, vr);
  dbg.courtPoly = (r.geom && r.geom.corners_n) || null;
  if (r === sel) {
    const si = currentShot(r, t);
    if (si !== V.shotIdx && !vid.paused) { V.shotIdx = si; markShot(si); }
  }
  const tags = [];
  const ph = V.clip && V.clip.frozen ? { kind: "frozen", shot: V.clip.c.shot } : phaseAt(r, t);
  dbg.kind = ph.kind; dbg.shot = ph.shot != null ? ph.shot : null;
  if (ph.kind === "frozen") drawIllustration(g, r, ph.shot, pr, P, u, tags, dbg);
  else if (ph.kind === "incoming") {
    const a = adviceOf(r, ph.shot);
    const ok = drawable(r, a, pr);
    // only shots that need fixing get the full guidance; a GOOD or OK shot leaves the footage clean
    // (reports from before v6 have no ratings: full guidance as before)
    const sk = r.shots[ph.shot], rt = ratingOf(sk), full = !rt || rt === "fix";
    const poorRec = !!(sk && sk.feedback && sk.feedback.recovery && sk.feedback.recovery.late);
    dbg.rating = rt;
    dbg.fallback = !!a && !ok && full;
    if (a && ok && !full && poorRec && t >= ph.reply_from && a.recovery && a.recovery.point) {
      // a fine shot followed by a late recovery: just the recovery ring
      const f2 = REDUCED ? 1 : Math.max(0, Math.min(1, (t - ph.reply_from) / 0.15));
      const rp = ring(pr, a.recovery.point[0], a.recovery.point[1], 0.5);
      drawRecovery(g, rp, u, f2); dbg.recovery = true;
      const lo = rp.reduce((m, q) => (q[1] > m[1] ? q : m), rp[0]);
      tags.push({ x: rp.reduce((m, q) => m + q[0], 0) / rp.length, y: lo[1] + 6 * u, text: "Get back here sooner", anchor: "top" });
    }
    if (a && ok && full) {
      const fade = REDUCED ? 1 : Math.max(0, Math.min(1, (t - ph.t0) / 0.25));
      const tc = a.best.target_court;
      const ringPts = ring(pr, tc[0], tc[1], 0.42);
      // a faint arc from where you'll take it to the target, then the ring
      if ((a.best.path_px || []).length > 1) {
        g.save(); g.globalAlpha = 0.55 * fade; strokePath(g, smoothArc(a.best.path_px.map(P)), COL.shuttleLight, 2 * u, [2 * u, 5 * u]); g.restore();
      }
      drawRing(g, ringPts, u, fade);
      dbg.ring = true;
      dbg.ringPts = ringPts.map((q) => [+(q[0] / cw).toFixed(4), +(q[1] / ch).toFixed(4)]);
      const s = r.shots[ph.shot];
      if (s && s.px) { // where you'll take it
        const [x, y] = P(s.px);
        g.save(); g.globalAlpha = fade; g.strokeStyle = "#fff"; g.lineWidth = 2 * u; g.shadowColor = "rgba(0,0,0,.5)"; g.shadowBlur = 3 * u;
        g.beginPath(); g.arc(x, y, 7 * u, 0, Math.PI * 2); g.stroke(); g.restore();
      }
      const end = pr(tc[0], tc[1]);
      tags.push({ x: end[0], y: end[1] - 16 * u, text: "Aim here", anchor: "bottom" });
      if (t >= ph.reply_from) {
        const f2 = REDUCED ? 1 : Math.max(0, Math.min(1, (t - ph.reply_from) / 0.15));
        if (a.reply && (a.reply.path_px || []).length > 1) { drawReply(g, smoothArc(a.reply.path_px.map(P)), u, f2); dbg.reply = true; }
        if (a.recovery && a.recovery.point) {
          const rp = ring(pr, a.recovery.point[0], a.recovery.point[1], 0.5);
          drawRecovery(g, rp, u, f2); dbg.recovery = true;
          const lo = rp.reduce((m, q) => (q[1] > m[1] ? q : m), rp[0]);
          tags.push({ x: rp.reduce((m, q) => m + q[0], 0) / rp.length, y: lo[1] + 6 * u, text: "Then recover here", anchor: "top" });
        }
      }
    }
  }
  // a thin ring under your feet
  const near = (r.players || {}).near || [];
  if (near.length) {
    const q = sampleAt(near, t);
    if (q) { const [x, y] = P(q); g.save(); g.strokeStyle = COL.youLight; g.lineWidth = 2 * u; g.beginPath(); g.ellipse(x, y, 16 * u, 5.5 * u, 0, 0, Math.PI * 2); g.stroke(); g.restore(); }
  }
  // the shuttle's last 0.5 s
  const tr = r.track || [];
  let lastPt = null;
  g.save(); g.lineCap = "round";
  for (let i = 1; i < tr.length; i++) {
    const a = tr[i - 1], b = tr[i];
    if (b[0] > t + 0.02) break;
    if (b[0] < t - 0.5 || b[0] - a[0] > 0.35) continue;
    const age = (t - b[0]) / 0.5;
    const [x0, y0] = P([a[1], a[2]]), [x1, y1] = P([b[1], b[2]]);
    g.strokeStyle = `rgba(255,255,255,${(0.9 * (1 - age)).toFixed(3)})`;
    g.lineWidth = (3 * u) * (1 - 0.6 * age);
    g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    lastPt = b;
  }
  g.restore();
  if (lastPt && t - lastPt[0] < 0.2) {
    const [x, y] = P([lastPt[1], lastPt[2]]);
    g.fillStyle = "#fff"; g.strokeStyle = COL.ink; g.lineWidth = 1.5;
    g.beginPath(); g.arc(x, y, 4 * u, 0, Math.PI * 2); g.fill(); g.stroke();
  }
  // each hit: a small dot in the hitter's colour for half a second
  r.shots.forEach((h) => {
    const dt = t - h.t;
    if (dt < 0 || dt > 0.5 || !h.px) return;
    const [x, y] = P(h.px);
    g.save(); g.globalAlpha = 1 - dt / 0.5; g.fillStyle = h.side === "near" ? COL.you : COL.opp; g.strokeStyle = "#fff"; g.lineWidth = 2;
    g.beginPath(); g.arc(x, y, 5 * u, 0, Math.PI * 2); g.fill(); g.stroke(); g.restore();
  });
  // the line call where the rally ended
  const o = r.outcome || {};
  if (r.end && r.end.px && r.end.t != null && t >= r.end.t && ph.kind !== "frozen") {
    const [x, y] = P(r.end.px);
    const txt = o.how === "net" ? "Net" : o.call === "CLOSE" || o.close_call ? "Close call" : o.call ? cap(lc(o.call)) : o.winner ? "In" : "Not counted";
    g.save(); g.strokeStyle = "#fff"; g.lineWidth = 2.2 * u; g.shadowColor = "rgba(0,0,0,.5)"; g.shadowBlur = 3 * u;
    g.beginPath(); g.moveTo(x - 6 * u, y - 6 * u); g.lineTo(x + 6 * u, y + 6 * u); g.moveTo(x + 6 * u, y - 6 * u); g.lineTo(x - 6 * u, y + 6 * u); g.stroke(); g.restore();
    tags.push({ x, y: y - 14 * u, text: txt, anchor: "bottom" });
  }
  drawTags(g, tags, u, cw, ch);
  // the white call panel follows the phase
  if (ph.kind === "frozen") setCallout(null);
  else if (ph.kind === "incoming" || ph.kind === "outgoing") setCallout({ r, ri, ph, fallback: dbg.fallback });
  else if (ph.kind === "end" || (r.end && t >= (r.end.t || r.t1))) setCallout({ r, ri, end: true });
  else setCallout(null);
}
// the frozen frame of a shot clip: what you played (blue), the better shot (yellow), their likely reply to it (red
// dashed) and where to recover (white dashed)
function drawIllustration(g, r, k, pr, P, u, tags, dbg) {
  const s = r.shots[k]; if (!s) return;
  const a = adviceOf(r, k), fb = s.feedback;
  if (!drawable(r, a, pr)) { dbg.fallback = true; return; }
  // what you played: a solid blue line on the floor from where you were to where it went (their contact or the
  // landing), measured from the tracks rather than the flight fit
  const went = fb && fb.played && fb.played.landing;
  if (went && s.hitter_xy) {
    const a0 = pr(s.hitter_xy[0], s.hitter_xy[1]), b0 = pr(went[0], went[1]);
    g.save(); g.shadowColor = "rgba(0,0,0,.45)"; g.shadowBlur = 4 * u; strokePath(g, [a0, b0], COL.you, 3.2 * u); g.restore();
    strokePath(g, [a0, b0], COL.youLight, 1.2 * u);
    g.save(); g.fillStyle = COL.you; g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.arc(b0[0], b0[1], 5 * u, 0, Math.PI * 2); g.fill(); g.stroke(); g.restore();
    tags.push({ x: b0[0], y: b0[1] + 12 * u, text: "What you played", anchor: "top" });
  } else if ((s.path_px || []).length > 1) {
    const pts = smoothArc(s.path_px.map(P));
    strokePath(g, pts, COL.you, 3 * u);
    const e = pts[pts.length - 1];
    tags.push({ x: e[0], y: e[1] + 12 * u, text: "What you played", anchor: "top" });
  }
  const tc = a.best.target_court, rp = ring(pr, tc[0], tc[1], 0.42);
  if ((a.best.path_px || []).length > 1) {
    const pts = smoothArc(a.best.path_px.map(P));
    g.save(); g.lineCap = "round"; g.strokeStyle = "rgba(242,194,48,0.42)"; g.lineWidth = 8 * u; g.shadowColor = "rgba(242,194,48,0.9)"; g.shadowBlur = 12 * u;
    poly(g, pts); g.stroke(); g.restore();
    strokePath(g, pts, COL.shuttleLight, 3 * u);
  }
  drawRing(g, rp, u);
  dbg.ring = true; dbg.ringPts = rp.map((q) => [+(q[0] / g.canvas.clientWidth).toFixed(4), +(q[1] / g.canvas.clientHeight).toFixed(4)]);
  const e = pr(tc[0], tc[1]);
  tags.push({ x: e[0], y: e[1] - 16 * u, text: fb && fb.best && fb.best.shot === (fb.played || {}).shot ? "Better placed" : "Better", anchor: "bottom" });
  if (a.reply && (a.reply.path_px || []).length > 1) { drawReply(g, smoothArc(a.reply.path_px.map(P)), u); dbg.reply = true; }
  if (a.recovery && a.recovery.point) { drawRecovery(g, ring(pr, a.recovery.point[0], a.recovery.point[1], 0.5), u); dbg.recovery = true; }
}
// a least-squares parabola through the projected flight (x and y each of degree 2 in t), pinned at both ends:
// the per-rally camera is fitted from video, so projected heights can wobble a little
function smoothArc(pts) {
  const n = pts.length;
  if (n < 6) return pts;
  const fit = (k) => {
    const A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], b = [0, 0, 0];
    pts.forEach((p, i) => {
      const t = i / (n - 1), w = i === 0 || i === n - 1 ? 40 : 1, r = [1, t, t * t];
      for (let a = 0; a < 3; a++) { b[a] += w * r[a] * p[k]; for (let c = 0; c < 3; c++) A[a][c] += w * r[a] * r[c]; }
    });
    const [[a1, b1, c1], [d1, e1, f1], [g1, h1, i1]] = A;
    const det = a1 * (e1 * i1 - f1 * h1) - b1 * (d1 * i1 - f1 * g1) + c1 * (d1 * h1 - e1 * g1);
    if (Math.abs(det) < 1e-12) return null;
    const M = [[e1 * i1 - f1 * h1, c1 * h1 - b1 * i1, b1 * f1 - c1 * e1], [f1 * g1 - d1 * i1, a1 * i1 - c1 * g1, c1 * d1 - a1 * f1], [d1 * h1 - e1 * g1, b1 * g1 - a1 * h1, a1 * e1 - b1 * d1]];
    return [0, 1, 2].map((r) => (M[r][0] * b[0] + M[r][1] * b[1] + M[r][2] * b[2]) / det);
  };
  const cx = fit(0), cy = fit(1);
  if (!cx || !cy) return pts;
  return pts.map((_, i) => { const t = i / (n - 1); return [cx[0] + cx[1] * t + cx[2] * t * t, cy[0] + cy[1] * t + cy[2] * t * t]; });
}
function ring(pr, cx, cy, rad) { const pts = []; for (let i = 0; i <= 48; i++) { const a = (i / 48) * Math.PI * 2; pts.push(pr(cx + rad * Math.cos(a), cy + rad * Math.sin(a))); } return pts; }
function poly(g, pts) { g.beginPath(); pts.forEach((q, i) => (i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1]))); }
function drawTags(g, tags, u, cw, ch) {
  g.save();
  const fs = Math.round(13 * u);
  g.font = `700 ${fs}px ${FONT}`;
  g.textBaseline = "middle";
  const placed = [];
  tags.forEach((tg) => {
    const w = g.measureText(tg.text).width + 14 * u, h = fs + 10 * u;
    const x = Math.min(Math.max(6, tg.x - w / 2), cw - w - 6);
    let y = Math.min(Math.max(6, tg.anchor === "bottom" ? tg.y - h : tg.y), ch - h - 6);
    // keep labels from sitting on top of each other: move down (or up near the bottom edge)
    for (let k = 0; k < 4; k++) {
      const hit = placed.find((p) => x < p.x1 && x + w > p.x0 && y < p.y1 && y + h > p.y0);
      if (!hit) break;
      y = hit.y1 + 4 * u + h > ch - 6 ? hit.y0 - h - 4 * u : hit.y1 + 4 * u;
    }
    placed.push({ x0: x, y0: y, x1: x + w, y1: y + h });
    g.shadowColor = "rgba(0,0,0,.35)"; g.shadowBlur = 6 * u;
    g.fillStyle = "#fff"; rrect(g, x, y, w, h, 3 * u); g.fill();
    g.shadowBlur = 0; g.fillStyle = COL.ink; g.fillText(tg.text, x + 7 * u, y + h / 2 + 0.5);
  });
  g.restore();
}
function rrect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.lineTo(x + w - r, y); g.quadraticCurveTo(x + w, y, x + w, y + r); g.lineTo(x + w, y + h - r);
  g.quadraticCurveTo(x + w, y + h, x + w - r, y + h); g.lineTo(x + r, y + h); g.quadraticCurveTo(x, y + h, x, y + h - r); g.lineTo(x, y + r); g.quadraticCurveTo(x, y, x + r, y); g.closePath();
}
function setCallout(state) {
  const co = $("vc-callout");
  const key = !state ? "none" : state.end ? `end-${state.ri}` : `${state.ri}-${state.ph.kind}-${state.ph.shot}-${state.fallback ? 1 : 0}`;
  if (key === V.calloutKey) return;
  V.calloutKey = key;
  if (!state) { co.className = "callcard v-callout hidden"; window.__ybcCallout = null; return; }
  const r = state.r;
  let cls = "you", small = "", big = "", pctTxt = "", pctLbl = "", hint = "", extra = "";
  if (state.end) {
    const o = r.outcome || {};
    cls = o.winner === "near" ? "you" : o.winner === "far" ? "opp" : "";
    small = o.winner ? `${r.why ? r.why.title : "End of the rally"} · ${srcLabel(o)}` : "Not counted for either of you";
    big = o.winner ? (o.winner === "near" ? "Your point" : "Their point") : "Too close to call";
    hint = o.winner ? (r.why ? r.why.text : plural(o.reason || "")) : plural(o.reason || "");
  } else if (state.ph.kind === "incoming" && ratingOf(r.shots[state.ph.shot]) && ratingOf(r.shots[state.ph.shot]) !== "fix") {
    co.className = "callcard v-callout hidden";       // a good or fine shot is coming: no advice, clean footage
    window.__ybcCallout = { kind: "incoming", hidden: true };
    return;
  } else if (state.ph.kind === "incoming") {
    const a = adviceOf(r, state.ph.shot);
    if (a) {
      cls = "good";
      small = "Your best shot here";
      big = `${a.best.label} to the ${zone(a.best.zone)}`;
      pctTxt = pc(a.best.p_win); pctLbl = "win chance";
      const rep = a.reply;
      hint = `Then recover to the white ring${rep ? `. Expect ${article(lc(rep.label))} ${lc(rep.label)} to your ${zone(rep.zone)}` : ""}.`;
      if (state.fallback) {
        hint = "View angle too uncertain to draw on the video, so here it is from above.";
        extra = `<div class="cc-mini">${topDown(r, state.ph.shot, { mini: true })}</div>`;
      }
    } else { cls = "you"; small = "Coming to you"; big = "Get ready"; }
  } else {
    const s = r.shots[state.ph.shot], fb = s && s.feedback, rt = ratingOf(s);
    cls = "opp";
    const name = lc(SHOT[s.type] || s.type);
    small = s.type === "serve" ? "You served" : `You played ${article(name)} ${name}${fb && rt !== "good" ? ` (${pc(fb.played.p_win)})` : ""}`;
    big = "Opponent to play";
    if (rt === "good") {
      // a quiet "well played", worded from the shot, where it went and what happened
      const note = s.rating.note || "Well played";
      const k = note.indexOf(":");
      cls = "well";
      big = k > 0 ? note.slice(0, k) : note;
      hint = k > 0 ? `${cap(note.slice(k + 1).trim())}.` : "";
    } else if (rt === "ok") {
      cls = "fine"; big = "Fine choice"; hint = "Opponent to play.";
    } else if (rt === "fix" && fb && fb.best && fb.delta > 0.03) {
      cls = "good";
      const b = fb.best;
      big = b.shot === fb.played.shot ? `Better to the ${zone(b.zone)}` : `Better: ${article(lc(b.label))} ${lc(b.label)} to the ${zone(b.zone)}`;
      pctTxt = `+${Math.round(100 * fb.delta)}%`; pctLbl = "win chance";
      hint = "Opponent to play.";
    }
  }
  co.className = `callcard v-callout ${cls}${extra ? " with-mini" : ""}`;
  window.__ybcCallout = { kind: state.end ? "end" : state.ph.kind, cls, small, big, hint, pct: pctTxt };
  co.innerHTML = `<div class="cc-head"><i class="cc-chip" aria-hidden="true"></i><div class="cc-call"><small>${esc(small)}</small><h2>${esc(big)}</h2></div>${pctTxt ? `<div class="cc-pct"><b>${esc(pctTxt)}</b><span>${esc(pctLbl)}</span></div>` : ""}</div>${hint ? `<p class="cc-hint">${esc(hint)}</p>` : ""}${extra}`;
}

// ------------------------------------------------------------------ a flat top-down court with the same elements
// you (blue), your actual shot (blue line to where it went), the better shot (yellow ring), their likely reply to it
// (red dashed) and the recovery spot (dashed ring)
function topDown(r, k, opts = {}) {
  const s = r.shots[k]; if (!s) return "";
  const a = adviceOf(r, k), fb = s.feedback;
  const sc = opts.mini ? 9 : 15, ox = opts.mini ? 8 : 14, oy = opts.mini ? 8 : 18;
  const X = (x) => (ox + x * sc).toFixed(1), Y = (y) => (oy + y * sc).toFixed(1);
  const W = 6.1 * sc + 2 * ox, H = 13.4 * sc + 2 * oy;
  const lines = [[0, 0, 6.1, 0], [0, 13.4, 6.1, 13.4], [0, 0, 0, 13.4], [6.1, 0, 6.1, 13.4], [0.46, 0, 0.46, 13.4], [5.64, 0, 5.64, 13.4], [0, 4.72, 6.1, 4.72], [0, 8.68, 6.1, 8.68], [0, 0.76, 6.1, 0.76], [0, 12.64, 6.1, 12.64], [3.05, 0, 3.05, 4.72], [3.05, 8.68, 3.05, 13.4]];
  let g = `<svg viewBox="0 0 ${W.toFixed(0)} ${H.toFixed(0)}" class="topdown" role="img" aria-label="Top-down court: what you played and the better shot">`;
  g += `<rect x="${X(0)}" y="${Y(0)}" width="${(6.1 * sc).toFixed(1)}" height="${(13.4 * sc).toFixed(1)}" fill="#f2f7f4"/>`;
  g += lines.map(([a1, b1, c1, d1]) => `<line x1="${X(a1)}" y1="${Y(b1)}" x2="${X(c1)}" y2="${Y(d1)}" stroke="#a9bab0" stroke-width="1"/>`).join("");
  g += `<line x1="${X(-0.2)}" y1="${Y(6.7)}" x2="${X(6.3)}" y2="${Y(6.7)}" stroke="${COL.ink}" stroke-width="1.6"/>`;
  const me = s.hitter_xy;
  if (fb && fb.played && fb.played.landing) g += `<line x1="${X(me[0])}" y1="${Y(me[1])}" x2="${X(fb.played.landing[0])}" y2="${Y(fb.played.landing[1])}" stroke="${COL.you}" stroke-width="2"/><circle cx="${X(fb.played.landing[0])}" cy="${Y(fb.played.landing[1])}" r="3.5" fill="${COL.you}"/>`;
  if (a) {
    const t = a.best.target_court;
    g += `<line x1="${X(me[0])}" y1="${Y(me[1])}" x2="${X(t[0])}" y2="${Y(t[1])}" stroke="#d9a91a" stroke-width="1.6" stroke-dasharray="3 3"/>`;
    g += `<circle cx="${X(t[0])}" cy="${Y(t[1])}" r="${(0.42 * sc).toFixed(1)}" fill="${COL.shuttle}" fill-opacity=".45" stroke="#c9970f" stroke-width="2"/>`;
    if (a.reply && a.reply.landing) g += `<line x1="${X(t[0])}" y1="${Y(t[1])}" x2="${X(a.reply.landing[0])}" y2="${Y(a.reply.landing[1])}" stroke="${COL.opp}" stroke-width="1.6" stroke-dasharray="4 3"/>`;
    if (a.recovery && a.recovery.point) g += `<circle cx="${X(a.recovery.point[0])}" cy="${Y(a.recovery.point[1])}" r="${(0.5 * sc).toFixed(1)}" fill="none" stroke="${COL.ink}" stroke-width="1.5" stroke-dasharray="3 2.5"/>`;
  }
  g += `<circle cx="${X(me[0])}" cy="${Y(me[1])}" r="${opts.mini ? 3.5 : 5}" fill="${COL.you}" stroke="#fff" stroke-width="2"/>`;
  if (!opts.mini) g += `<text x="${(W / 2).toFixed(0)}" y="12" text-anchor="middle" class="lbl">Opponent</text><text x="${(W / 2).toFixed(0)}" y="${(H - 4).toFixed(0)}" text-anchor="middle" class="lbl">You</text>`;
  return g + "</svg>";
}

// ------------------------------------------------------------------ shot clips: play one shot, slow it down, freeze at your contact
function clipsOf() {
  const R = V.report; if (!R) return [];
  if (R.shots_to_fix && R.shots_to_fix.length && !isRallyMode()) return R.shots_to_fix;
  if (R.shots_to_fix && R.shots_to_fix.length && isRallyMode()) return R.shots_to_fix.filter((c) => c.rally === 0);
  return R.rallies.flatMap((r) => r.shot_clips || []);
}
function thumbUrl(c) { return `/api/video/${V.job}/thumb/${c.rally}/${c.shot}`; }
function renderFixes() {
  const wrap = $("v-fix-wrap"), ol = $("v-fix");
  if (!wrap || !ol) return;
  const R = V.report;
  const list = R.mode === "doubles" ? [] : clipsOf();
  wrap.classList.toggle("hidden", !list.length);
  $("v-fix-sub").textContent = list.length
    ? `${list.length === 1 ? "The shot" : `The ${list.length} shots`} that really cost you${isRallyMode() ? " in this rally" : ""}: an error, or a much better shot that was on. Well-played shots aren't listed. Click one to watch it, slowed down if you like; it stops at your contact and shows what to do instead.`
    : "";
  ol.innerHTML = list.map((c, i) => `<li><button type="button" data-i="${i}"><img src="${thumbUrl(c)}" alt="" loading="lazy" width="128" height="72"><span class="fx-text"><span class="fx-meta">${R.rallies.length > 1 ? `Rally ${c.rally + 1}, ` : ""}<span class="tm">${fmtT(c.t)}</span></span><b>${esc(plural(c.verdict))}</b></span></button></li>`).join("");
  ol.querySelectorAll("button").forEach((b) => (b.onclick = () => { playClip(list[Number(b.dataset.i)]); $("v-player").scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "start" }); }));
}
function playClip(c) {
  const R = V.report; if (!R || !R.rallies[c.rally]) return;
  if (V.rally !== c.rally) selectRally(c.rally, false);
  V.clip = { c, frozen: false, pass: 1, slow: V.clipSlow || false };
  V.stopAt = null;
  const vid = $("vc-video");
  vid.playbackRate = V.clip.slow ? 0.5 : 1;
  renderClipPanel();
  seek(c.t0, true);
}
function clipTick(vid, t) {
  const C = V.clip;
  if (C.frozen) { if (!vid.paused) { C.frozen = false; C.pass = 2; } else return; }
  if (vid.paused) return;
  if (C.pass === 1 && t >= C.c.t1) { C.pass = 2; try { vid.currentTime = C.c.t0; } catch (e) { /* noop */ } return; }
  if (C.pass === 2 && t >= C.c.t - 0.005) {
    vid.pause();
    try { vid.currentTime = C.c.t; } catch (e) { /* noop */ }
    C.frozen = true; C.pass = 3;
    V.calloutKey = "";
  }
}
function endClip() {
  if (!V.clip) return;
  V.clip = null;
  const vid = $("vc-video"); vid.playbackRate = 1;
  $("v-clip").classList.add("hidden");
  V.calloutKey = "";
}
function renderClipPanel() {
  const el = $("v-clip"), C = V.clip;
  if (!el || !C) return;
  const R = V.report, c = C.c, r = R.rallies[c.rally];
  const a = adviceOf(r, c.shot), pr = projector(r, { x: 0, y: 0, w: 1000, h: 1000 });
  const onVideo = drawable(r, a, pr);
  el.innerHTML = `<div class="vc-diagram">${topDown(r, c.shot)}</div>
    <div class="vc-text">
      <p class="kicker">Shot to fix${R.rallies.length > 1 ? `, rally ${c.rally + 1}` : ""}, <span class="tm">${fmtT(c.t)}</span></p>
      <h2>${esc(plural(c.verdict))}</h2>
      <p class="vc-explain">${esc(plural(c.explanation))}</p>
      <p class="small vc-legend"><span><i class="lg you"></i>What you played</span><span><i class="lg better"></i>Better</span><span><i class="lg reply"></i>Their likely reply</span><span><i class="lg rec"></i>Recover here</span></p>
      ${onVideo ? "" : '<p class="small">View angle too uncertain to draw on the video: the court above shows it instead.</p>'}
      <div class="vc-actions">
        <button class="tbtn" type="button" id="vc-replay">Replay</button>
        <button class="tbtn${C.slow ? " on" : ""}" type="button" id="vc-slow" aria-pressed="${C.slow}">Slow motion</button>
        ${V.caps && V.caps.ffmpeg ? `<a class="textbtn" href="/api/video/${V.job}/shotclip/${c.rally}/${c.shot}" download>Download clip</a>` : ""}
        <button class="textbtn" type="button" id="vc-back">Back to the rally</button>
      </div>
    </div>`;
  el.classList.remove("hidden");
  $("vc-replay").onclick = () => playClip(c);
  $("vc-slow").onclick = () => {
    V.clipSlow = !C.slow; C.slow = V.clipSlow;
    $("vc-video").playbackRate = C.slow ? 0.5 : 1;
    const b = $("vc-slow"); b.classList.toggle("on", C.slow); b.setAttribute("aria-pressed", String(C.slow));
  };
  $("vc-back").onclick = () => { const k = V.rally; endClip(); selectRally(k, true); };
}

function sampleAt(rows, t) {
  // rows: [t, x_n, y_n, cx, cy]
  let a = null, b = null;
  for (const q of rows) { if (q[0] <= t) a = q; else { b = q; break; } }
  if (!a && !b) return null;
  if (!a) return b[0] - t < 0.5 ? [b[1], b[2]] : null;
  if (!b) return t - a[0] < 0.5 ? [a[1], a[2]] : null;
  const f = (t - a[0]) / Math.max(1e-3, b[0] - a[0]);
  return [a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])];
}

// ------------------------------------------------------------------ stats: quiet inline SVG charts
// thin horizontal bars (10 px), 4 px rounded data end, square at the baseline, value at the tip
// charts are drawn at the width of their column, so the text stays at its real size
function chartW(el) { return Math.max(260, Math.round((el.clientWidth || (el.parentElement && el.parentElement.clientWidth) || 360))); }
function barPath(x, y, w, h) {
  if (w <= 0) return "";
  const r = Math.min(4, w, h / 2);
  return `M${x} ${y}H${x + w - r}Q${x + w} ${y} ${x + w} ${y + r}V${y + h - r}Q${x + w} ${y + h} ${x + w - r} ${y + h}H${x}Z`;
}
function hbars(el, rows, opts = {}) {
  if (!rows.length) { el.innerHTML = `<p class="empty">${esc(opts.empty || "Not enough rallies yet.")}</p>`; return; }
  const W = chartW(el), lw = opts.labelW || 132, rh = 30, bh = 10, max = opts.max || Math.max(1e-9, ...rows.map((r) => r.value));
  const full = W - lw - 44, H = rows.length * rh;
  let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(opts.aria || "bar chart")}: ${esc(rows.map((r) => `${r.label} ${r.text != null ? r.text : r.value}`).join(", "))}">`;
  rows.forEach((r, i) => {
    const y = i * rh, bw = Math.max(r.value > 0 ? 3 : 0, full * r.value / max);
    s += `<g data-tip="${esc(r.tip || "")}"><rect x="0" y="${y}" width="${W}" height="${rh}" fill="transparent"/>`;
    s += `<text class="lbl" x="0" y="${y + rh / 2 + 4.5}">${esc(r.label)}</text>`;
    s += `<path d="${barPath(lw, y + (rh - bh) / 2, bw, bh)}" fill="${r.color}"/>`;
    s += `<text class="num" x="${lw + bw + 8}" y="${y + rh / 2 + 4.5}">${esc(r.text != null ? r.text : r.value)}</text></g>`;
  });
  el.innerHTML = s + "</svg>";
  bindTips(el);
}
function renderH2H() {
  const R = V.report, el = $("v-h2h");
  const pts = (R.summary || {}).points || { won: 0, lost: 0 };
  const c = { you: { win: 0, err: 0, forced: 0 }, opp: { win: 0, err: 0, forced: 0 } };
  let longest = 0, sumShots = 0;
  R.rallies.forEach((r) => {
    const o = r.outcome || {}, n = r.n_shots || r.shots.length;
    longest = Math.max(longest, n); sumShots += n;
    if (!o.winner) return;
    const w = o.winner === "near" ? "you" : "opp", l = w === "you" ? "opp" : "you";
    if (o.how === "winner") c[w].win++;
    else if (o.how === "out" || o.how === "net") c[l].err++;
    else if (o.how === "forced_error") c[l].forced++;
  });
  const rows = [["Points won", pts.won, pts.lost], ["Clean winners", c.you.win, c.opp.win], ["Errors (out or net)", c.you.err, c.opp.err], ["Forced errors", c.you.forced, c.opp.forced]];
  const avg = R.rallies.length ? (sumShots / R.rallies.length).toFixed(1) : "-";
  el.innerHTML = `<table class="h2h"><thead><tr><th></th><th>You</th><th>Opponent</th></tr></thead><tbody>${rows.map(([l, a, b]) => `<tr><td>${esc(l)}</td><td>${a}</td><td>${b}</td></tr>`).join("")}</tbody></table>
    <p class="small" style="margin-top:12px">Rallies averaged ${avg} shots; the longest had ${longest}.</p>`;
}
function renderStats() {
  try { renderH2H(); } catch (e) { console.warn("h2h", e); }
  const sm = V.report.summary || {};
  $("st-shots-title").textContent = "Win chance given away per shot";
  $("st-shots-sub").textContent = "Average across your shots of each type. Lower is better.";
  $("st-recovery-title").textContent = "Recovery";
  const lostHow = sm.lost_how || {}, labels = sm.lost_how_labels || {};
  const order = ["your_out", "your_net", "opp_winner", "forced", "unclear"];
  const total = Object.values(lostHow).reduce((a, b) => a + b, 0);
  hbars($("st-lost"), order.filter((k) => lostHow[k]).map((k) => ({ label: labels[k] || k, value: lostHow[k], color: k === "unclear" ? COL.unc : COL.opp, tip: `${lostHow[k]} of ${total} lost points` })),
    { empty: V.report.mode === "doubles" ? "See the formation chart." : "You didn't lose a point we could call.", aria: "How you lost points" });
  // rally length: one stacked bar per bucket, won (blue) then lost (red), 2 px gap between them
  const rl = (sm.rally_length || []).filter((b) => b.n > 0);
  const el = $("st-length");
  if (!rl.length) el.innerHTML = '<p class="empty">Not enough rallies yet.</p>';
  else {
    const W = chartW(el), lw = 86, rh = 30, bh = 10, top = 24, full = W - lw - 44, H = top + rl.length * rh;
    let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Points won by rally length: ${esc(rl.map((b) => `${b.label} shots, ${b.won} of ${b.n}`).join("; "))}">`;
    s += `<g><circle cx="${lw + 4}" cy="7" r="4" fill="${COL.you}"/><text class="lbl" x="${lw + 13}" y="11">won</text><circle cx="${lw + 58}" cy="7" r="4" fill="${COL.opp}"/><text class="lbl" x="${lw + 67}" y="11">lost</text></g>`;
    rl.forEach((b, i) => {
      const y = top + i * rh, ww = full * b.won / b.n, by = y + (rh - bh) / 2;
      s += `<g data-tip="${b.label} shots: won ${b.won}, lost ${b.n - b.won}"><rect x="0" y="${y}" width="${W}" height="${rh}" fill="transparent"/>`;
      s += `<text class="lbl" x="0" y="${y + rh / 2 + 4.5}">${esc(b.label)} shots</text>`;
      if (b.won) s += `<rect x="${lw}" y="${by}" width="${Math.max(0, ww - (b.won < b.n ? 1 : 0)).toFixed(1)}" height="${bh}" rx="0" fill="${COL.you}"/>`;
      if (b.won < b.n) s += `<path d="${barPath(lw + ww + (b.won ? 1 : 0), by, Math.max(0, full - ww - (b.won ? 1 : 0)), bh)}" fill="${COL.opp}"/>`;
      s += `<text class="num" x="${lw + full + 8}" y="${y + rh / 2 + 4.5}">${Math.round(100 * b.won / b.n)}%</text></g>`;
    });
    el.innerHTML = s + "</svg>";
    bindTips(el);
  }
  if (V.report.mode === "doubles") { renderDoublesStats(sm); renderCourt(); return; }
  const sq = Object.entries(sm.shot_quality || {}).filter(([, d]) => d.n >= 1).sort((a, b) => b[1].avg_missed - a[1].avg_missed);
  hbars($("st-shots"), sq.map(([, d]) => ({ label: `${d.label} (${d.n})`, value: Math.max(0, d.avg_missed), text: `${Math.round(100 * d.avg_missed)}%`, color: COL.you,
    tip: d.better_choice ? `Often better: ${lc(SHOT[d.better_choice] || d.better_choice)}` : d.better_zone ? `Better aimed to the ${d.better_zone}` : `Average win chance ${pc(d.avg_p_win)}` })), { labelW: 104, empty: "No compared shots yet.", aria: "Win chance given away per shot type" });
  const rc = sm.recovery || {};
  $("st-recovery").innerHTML = rc.n
    ? `<div class="big2"><div><b>${rc.avg_distance_m.toFixed(1)} m</b><span>from the ideal spot when they hit, on average</span></div><div><b class="${rc.late_pct >= 30 ? "bad" : ""}">${Math.round(rc.late_pct)}%</b><span>of recoveries were late (over 1.2 m off)</span></div></div>`
    : '<p class="empty">No recoveries measured yet.</p>';
  renderCourt();
}
function renderDoublesStats(sm) {
  const bf = sm.by_end_formation || {};
  const name = { attack: "Front and back", defence: "Side by side", unclear: "In between" };
  const rows = Object.entries(bf).filter(([, d]) => d.won + d.lost > 0).map(([k, d]) => ({
    label: name[k] || k, value: d.won / (d.won + d.lost), text: `${d.won}-${d.lost}`, color: COL.you, tip: `${d.won} won, ${d.lost} lost when the point ended in this formation` }));
  hbars($("st-shots"), rows, { max: 1, labelW: 120, empty: "No formations measured.", aria: "Points won by formation" });
  $("st-shots-title").textContent = "Your formation when points ended";
  $("st-shots-sub").textContent = "Points won and lost.";
  $("st-recovery-title").textContent = "Coverage";
  $("st-recovery").innerHTML = sm.coverage_gap_m != null || sm.attack_share != null
    ? `<div class="big2"><div><b>${sm.coverage_gap_m != null ? sm.coverage_gap_m.toFixed(1) + " m" : "-"}</b><span>from the shuttle to the nearer of you, on lost points</span></div><div><b>${sm.attack_share != null ? Math.round(100 * sm.attack_share) + "%" : "-"}</b><span>of the time front and back</span></div></div>`
    : '<p class="empty">Not measured.</p>';
}
function renderCourt() {
  const sm = V.report.summary || {};
  const el = $("st-court"), note = $("st-court-note");
  const s = 16, ox = 30, oy = 26, W = 6.1 * s + 2 * ox, H = 13.4 * s + 2 * oy;
  const X = (x) => ox + x * s, Y = (y) => oy + y * s;
  let g = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Court map" style="max-width:200px">`;
  g += `<rect x="${X(0)}" y="${Y(0)}" width="${6.1 * s}" height="${13.4 * s}" fill="#f2f7f4"/>`;
  let cells = "";
  if (V.map === "cover") {
    const grid = (sm.coverage || {}).grid || [];
    const mx = Math.max(1e-9, ...grid.flat());
    grid.forEach((row, i) => row.forEach((v, j) => {
      if (v <= 0) return;
      cells += `<rect data-tip="${Math.round(100 * v)}% of your time here" x="${X(j * 6.1 / 6)}" y="${Y(6.7 + i * 6.7 / 7)}" width="${6.1 / 6 * s}" height="${6.7 / 7 * s}" fill="${COL.you}" fill-opacity="${(0.1 + 0.75 * v / mx).toFixed(3)}"/>`;
    }));
    note.textContent = "Where you stood during rallies. Darker means more time.";
  } else if (V.map === "opp") {
    const z = sm.opp_winner_zones || [];
    const mx = Math.max(1, ...z);
    const SE = [0.46, 0.46 + 5.18 / 3, 0.46 + 2 * 5.18 / 3, 5.64], DE = [0, 2.2, 4.5, 6.7];
    z.forEach((v, k) => {
      const d = Math.floor(k / 3), sd = k % 3;
      if (!v) return;
      cells += `<rect data-tip="${v} winner${v > 1 ? "s" : ""} against you, ${esc(zone((sm.zone_names || [])[k] || ""))}" x="${X(SE[sd])}" y="${Y(6.7 + DE[d])}" width="${(SE[sd + 1] - SE[sd]) * s}" height="${(DE[d + 1] - DE[d]) * s}" fill="${COL.opp}" fill-opacity="${(0.12 + 0.7 * v / mx).toFixed(3)}"/>`;
    });
    note.textContent = z.some((v) => v) ? "Where your opponent's winners landed on your half. Darker means more." : "No clean winners against you.";
  } else {
    const L = sm.landings || { won: [], lost: [] };
    const ok = (p) => p && isFinite(p[0]) && isFinite(p[1]) && p[0] > -1.2 && p[0] < 7.3 && p[1] > -1.2 && p[1] < 14.6;
    const dot = (p, c, tip) => !ok(p) ? "" : `<circle data-tip="${tip}" cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="4" fill="${c}" stroke="#fff" stroke-width="2"/>`;
    cells += (L.won || []).map((p) => dot(p, COL.you, "You won this point: the shuttle landed here")).join("") + (L.lost || []).map((p) => dot(p, COL.opp, "You lost this point: the shuttle landed here")).join("");
    note.textContent = "Where each point ended: blue for points you won, red for points you lost.";
  }
  const lines = [[0, 0, 6.1, 0], [0, 13.4, 6.1, 13.4], [0, 0, 0, 13.4], [6.1, 0, 6.1, 13.4], [0.46, 0, 0.46, 13.4], [5.64, 0, 5.64, 13.4], [0, 4.72, 6.1, 4.72], [0, 8.68, 6.1, 8.68], [0, 0.76, 6.1, 0.76], [0, 12.64, 6.1, 12.64], [3.05, 0, 3.05, 4.72], [3.05, 8.68, 3.05, 13.4]];
  const court = lines.map(([a, b, c, d]) => `<line x1="${X(a)}" y1="${Y(b)}" x2="${X(c)}" y2="${Y(d)}" stroke="#a9bab0" stroke-width="1"/>`).join("");
  const net = `<line x1="${X(-0.2)}" y1="${Y(6.7)}" x2="${X(6.3)}" y2="${Y(6.7)}" stroke="${COL.ink}" stroke-width="1.6"/>`;
  g += (V.map === "ends" ? court + net + cells : cells + court + net);
  g += `<text x="${W / 2}" y="14" text-anchor="middle" class="lbl">Opponent</text><text x="${W / 2}" y="${H - 6}" text-anchor="middle" class="lbl">You</text>`;
  el.innerHTML = g + "</svg>";
  bindTips(el);
}

// ------------------------------------------------------------------ tooltips
let tipEl = null;
function showTip(x, y, text) {
  if (!text) return hideTip();
  if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "v-tip"; document.body.appendChild(tipEl); }
  tipEl.textContent = text; tipEl.style.left = `${x}px`; tipEl.style.top = `${y}px`; tipEl.hidden = false;
}
function hideTip() { if (tipEl) tipEl.hidden = true; }
function bindTips(root) { root.querySelectorAll("[data-tip]").forEach((n) => tipOn(n, () => n.getAttribute("data-tip"))); }
function tipOn(n, text) {
  n.addEventListener("pointerenter", (e) => showTip(e.clientX, e.clientY, text()));
  n.addEventListener("pointermove", (e) => showTip(e.clientX, e.clientY, text()));
  n.addEventListener("pointerleave", hideTip);
}

// ------------------------------------------------------------------ wiring
function wire() {
  const tab = $("tab-video");
  if (tab && !window.__rallySetMode) tab.addEventListener("click", () => { if (!window.__rallySetMode) show(); });
  $("vfile").addEventListener("change", (e) => { const f = e.target.files[0]; e.target.value = ""; if (f) upload(f); });
  const stage = $("v-drop-stage"), drop = $("v-drop");
  let n = 0;
  stage.addEventListener("dragenter", (e) => { e.preventDefault(); n++; drop.classList.add("over"); });
  stage.addEventListener("dragover", (e) => e.preventDefault());
  stage.addEventListener("dragleave", () => { if (--n <= 0) { n = 0; drop.classList.remove("over"); } });
  stage.addEventListener("drop", (e) => { e.preventDefault(); n = 0; drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) upload(f); });
  $("vp-cancel").addEventListener("click", async () => {
    if (V.xhr) { V.xhr.abort(); V.xhr = null; failed({ state: "cancelled", error: "The upload was stopped." }); return; }
    if (!V.job) return;
    try { await api(`/api/video/${V.job}/cancel`, { method: "POST" }); } catch (e) { /* the poll shows the state */ }
    poll();
  });
  document.querySelectorAll(".v-kind button").forEach((b) => (b.onclick = async () => {
    if (!V.report || b.dataset.kind === kind()) return;
    const fd = new FormData(); fd.append("kind", b.dataset.kind);
    try { V.report.video_type = await api(`/api/video/${V.job}/kind`, { method: "POST", body: fd }); }
    catch (e) { V.report.video_type.kind = b.dataset.kind; }
    renderReport(V.rally);
  }));
  $("vc-play").onclick = togglePlay;
  if ($("vc-rprev")) $("vc-rprev").onclick = () => gotoRally(-1);
  if ($("vc-rnext")) $("vc-rnext").onclick = () => gotoRally(1);
  if ($("vc-rsel")) $("vc-rsel").onchange = (e) => selectRally(Number(e.target.value), true);
  document.addEventListener("keydown", (e) => {
    if (!V.shown || !V.report || e.target.closest("input, select, textarea")) return;
    if (e.key === "n" || e.key === "N") gotoRally(1);
    else if (e.key === "p" || e.key === "P") gotoRally(-1);
  });
  $("vc-prev").onclick = () => step(-1);
  $("vc-next").onclick = () => step(1);
  document.querySelectorAll(".v-courtseg button").forEach((b) => (b.onclick = () => {
    V.map = b.dataset.map;
    document.querySelectorAll(".v-courtseg button").forEach((x) => x.classList.toggle("on", x === b));
    renderCourt();
  }));
  let rz = null;
  window.addEventListener("resize", () => { clearTimeout(rz); rz = setTimeout(() => {
    if (!V.report || $("v-report").classList.contains("hidden")) return;
    try { if (!isRallyMode()) renderStats(); const r = rallyObj(); if (r) renderWinTimeline(r); } catch (e) { /* redraw only */ }
  }, 150); });
  const vid = $("vc-video");
  vid.addEventListener("loadedmetadata", () => { if (vid.videoWidth && vid.videoHeight) $("vc-screen").style.setProperty("--ar", (vid.videoWidth / vid.videoHeight).toFixed(4)); });
  vid.addEventListener("error", () => {
    const e = $("vc-err");
    e.textContent = "This browser can't play the video's format (HEVC/H.265 plays in Safari but not in every browser). The analysis below is still complete; use Safari, or convert the video to H.264 MP4 for the overlays.";
    e.classList.remove("hidden");
  });
  vid.addEventListener("loadeddata", () => $("vc-err").classList.add("hidden"));
  vid.addEventListener("click", togglePlay);
  document.addEventListener("keydown", (e) => {
    if (!V.shown || !V.report || /input|select|textarea|button/i.test((e.target.tagName || ""))) return;
    if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    else if (e.key === " " && document.activeElement === document.body) { e.preventDefault(); togglePlay(); }
    else if (e.key === "Escape" && V.clip) { const k = V.rally; endClip(); selectRally(k, false); }
  });
  window.addEventListener("hashchange", () => {
    const m = location.hash.match(/^#video\/([0-9a-f]{6,32})(?:\/r(\d+))?/);
    if (m && m[1] !== V.job) { enterVideoMode(); resume(m[1], m[2] ? Number(m[2]) - 1 : 0); }
  });
  api("/api/video/capabilities").then((c) => { V.caps = c; if (V.report) selectRally(V.rally, false); }).catch(() => {});
  view("drop");
  if (location.hash.startsWith("#video")) enterVideoMode();
}

window.RallyVideo = { show, hide, upload };
function boot() { try { wire(); } catch (e) { console.warn("video mode failed to start", e); } }
if (window.__rallySetMode) boot();
else {
  let done = false;
  const go = () => { if (!done) { done = true; boot(); } };
  document.addEventListener("rally:ready", go, { once: true });
  setTimeout(go, 2500); // app.js failed or is slow: start anyway
}
