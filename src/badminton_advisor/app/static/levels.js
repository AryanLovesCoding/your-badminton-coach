// Your Badminton Coach v6 - the skill-level number line (shared by the photo mode, the Playground and the video report).
// A native <input type="range"> (keyboard, touch and screen readers for free), styled for Safari and Chromium
// (-webkit-) and Firefox (-moz-), running continuously from Beginner (0) to Professional (3).
export const STOPS = ["Beginner", "Intermediate", "Advanced", "Professional"];

export function levelText(v) {
  const r = Math.round(v);
  if (Math.abs(v - r) < 0.17) return STOPS[r];
  const lo = Math.floor(v);
  return `Between ${STOPS[lo].toLowerCase()} and ${STOPS[lo + 1].toLowerCase()}`;
}

// short form for the value next to the slider: "Advanced", "Intermediate to advanced"
export function levelShort(v) {
  const r = Math.round(v);
  if (Math.abs(v - r) < 0.17) return STOPS[r];
  const lo = Math.floor(v);
  return `${STOPS[lo]} to ${STOPS[lo + 1].toLowerCase()}`;
}

// root: an empty element. opts: { id, label, who: "you" | "opp", value, estimate, estimateNote, onInput, onChange, onReset }
export function levelSlider(root, opts) {
  const id = opts.id;
  root.classList.add("lvl", opts.who === "opp" ? "opp" : "you");
  root.innerHTML = `
    <div class="lvl-head"><label for="${id}"${opts.hideLabel ? ' class="sr"' : ""}>${opts.label}</label><b class="lvl-val" id="${id}-val" aria-hidden="true"></b></div>
    <div class="lvl-track">
      <input type="range" id="${id}" min="0" max="3" step="0.05" />
      <i class="lvl-est" aria-hidden="true" hidden></i>
    </div>
    <div class="lvl-stops" aria-hidden="true">${STOPS.map((s, i) => `<span style="--p:${(i / 3).toFixed(4)}">${s}</span>`).join("")}</div>
    <p class="small lvl-note"><span class="lvl-note-text"></span> <button type="button" class="textbtn lvl-reset" hidden>Back to our estimate</button></p>`;
  const inp = root.querySelector("input"), val = root.querySelector(".lvl-val"), est = root.querySelector(".lvl-est");
  const note = root.querySelector(".lvl-note-text"), reset = root.querySelector(".lvl-reset");
  let estimate = null, touched = false;
  const paint = () => {
    const v = Number(inp.value);
    inp.style.setProperty("--f", `${(100 * v / 3).toFixed(2)}%`);
    val.textContent = levelShort(v);
    inp.setAttribute("aria-valuetext", levelText(v));
    if (estimate != null) {
      est.hidden = false;
      est.style.left = `calc(11px + (100% - 22px) * ${(estimate / 3).toFixed(4)})`;
      reset.hidden = !(opts.onReset && Math.abs(v - estimate) > 0.04);
    } else { est.hidden = true; reset.hidden = true; }
  };
  const set = (v, quiet = true) => { inp.value = String(Math.max(0, Math.min(3, Number(v)))); paint(); if (!quiet && opts.onChange) opts.onChange(Number(inp.value)); };
  inp.addEventListener("input", () => { touched = true; paint(); if (opts.onInput) opts.onInput(Number(inp.value)); });
  inp.addEventListener("change", () => { if (opts.onChange) opts.onChange(Number(inp.value)); });
  // bigger keyboard steps than the 0.05 drag resolution: arrows move a quarter level, Page keys a whole level
  inp.addEventListener("keydown", (e) => {
    const step = { ArrowRight: 0.25, ArrowUp: 0.25, ArrowLeft: -0.25, ArrowDown: -0.25, PageUp: 1, PageDown: -1 }[e.key];
    if (step == null) return;
    e.preventDefault();
    touched = true;
    set(Math.round((Number(inp.value) + step) * 4) / 4);
    if (opts.onInput) opts.onInput(Number(inp.value));
  });
  reset.addEventListener("click", () => { touched = false; if (estimate != null) set(estimate); if (opts.onReset) opts.onReset(); });
  set(opts.value != null ? opts.value : 2);
  return {
    input: inp,
    value: () => Number(inp.value),
    touched: () => touched,
    untouch: () => { touched = false; },
    set,
    setEstimate(v, text) {
      estimate = v == null ? null : Math.max(0, Math.min(3, Number(v)));
      note.textContent = text || "";
      paint();
    },
    setNote(text) { note.textContent = text || ""; },
    setBusy(b) { root.classList.toggle("busy", !!b); },
  };
}

// trailing debounce
export function debounce(fn, ms) {
  let t = null;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}
