"""Browser checks of the v5 coaching overlays on analysed videos (needs a running server, finished jobs and
playwright). Screenshots go to reports/figures/local/ (git-ignored: real footage can't be committed).

    python scripts/e2e_coaching.py --url http://127.0.0.1:8000 --jobs JOB [JOB ...] [--photos IMG ...] [--chrome PATH]

Checks, per analysed video:
* the yellow ring shows ONLY in the incoming phase: sampled every 0.1 s around each of your contacts, it is on
  just before the contact and off from the contact onwards (window.__ybcPhase debug hook);
* every ring drawn on the footage lies inside the detected court polygon (all hits of every rally);
* the shot-clip player freezes at your contact with the illustration;
* no uncaught console errors.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.request
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures" / "local"


def inside(p, poly):
    ins = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > p[1]) != (yj > p[1]) and p[0] < (xj - xi) * (p[1] - yi) / (yj - yi + 1e-12) + xi:
            ins = not ins
        j = i
    return ins


async def at(pg, t):
    """Pause the player at time t and return the overlay state after it has drawn."""
    await pg.evaluate("""async (t) => {
        const v = document.getElementById('vc-video'); v.pause();
        await new Promise((res) => { const done = () => { v.removeEventListener('seeked', done); res(); };
            v.addEventListener('seeked', done); v.currentTime = t; setTimeout(res, 3000); });
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    }""", t)
    return await pg.evaluate("window.__ybcPhase")


async def main(a):
    OUT.mkdir(parents=True, exist_ok=True)
    errors, checks = [], []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))

    async with async_playwright() as p:
        kw = {"executable_path": a.chrome} if a.chrome else {}
        b = await p.chromium.launch(args=["--no-sandbox", "--autoplay-policy=no-user-gesture-required",
                                          "--disable-background-networking", "--disable-sync"], **kw)
        pg = await b.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console.error: {m.text}") if m.type == "error" else None)
        await pg.goto(a.url)
        await pg.wait_for_timeout(1200)
        await pg.screenshot(path=str(OUT / "v5_wordmark.png"), clip={"x": 0, "y": 0, "width": 520, "height": 64})
        await pg.screenshot(path=str(OUT / "v5_wordmark_x3.png"), clip={"x": 20, "y": 10, "width": 300, "height": 44}, scale="device")

        for job in a.jobs:
            rep = json.loads(urllib.request.urlopen(f"{a.url}/api/video/{job}/report").read())
            st = json.loads(urllib.request.urlopen(f"{a.url}/api/video/{job}/status").read())
            name = Path(st.get("filename") or job).stem
            await pg.goto(f"{a.url}/#video/{job}/r1")
            await pg.wait_for_function("!document.getElementById('v-report').classList.contains('hidden')", timeout=60000)
            await pg.wait_for_function("document.getElementById('vc-video').readyState >= 1", timeout=30000)
            await pg.wait_for_timeout(600)
            n_in = n_ok = n_after = n_ring_out = n_rings = 0
            shots_taken = {"incoming": False, "outgoing": False, "end": False}
            for ri, r in enumerate(rep["rallies"]):
                if r["mode"] != "singles":
                    continue
                await pg.evaluate(f"document.querySelectorAll('#v-timeline button')[{ri}] && document.querySelectorAll('#v-timeline button')[{ri}].click()")
                if len(rep["rallies"]) == 1 or ri == 0:
                    await pg.evaluate("document.getElementById('vc-video').pause()")
                poly = r["geom"]["corners_n"]
                for ph in r.get("phases", []):
                    if ph["kind"] != "incoming":
                        continue
                    t1 = ph["t1"]
                    full = ri < 6 or a.all_samples      # dense 0.1 s sampling on the first rallies, two samples on the rest
                    ts = [round(t1 + d / 10, 3) for d in range(-5, 4)] if full else [round(t1 - 0.12, 3), round(t1 + 0.05, 3)]
                    for t in ts:
                        if t <= ph["t0"] + 0.02:
                            continue
                        st = await at(pg, t)
                        if st is None or st["rally"] != ri:
                            continue
                        if t < t1 - 0.02:
                            n_in += 1
                            n_ok += st["kind"] == "incoming" and (st["ring"] or st["fallback"])
                        elif t >= t1 + 0.02:
                            n_after += st["ring"] and st["kind"] != "incoming"
                            if st["kind"] == "incoming" and st["shot"] == ph["shot"]:
                                n_after += 1
                        if st["ring"] and st["ringPts"]:
                            n_rings += 1
                            if not all(inside(q, poly) for q in st["ringPts"]):
                                n_ring_out += 1
                    # screenshots on the first good rally
                    if not shots_taken["incoming"] and t1 - ph["t0"] > 0.7:
                        st = await at(pg, round(t1 - 0.15, 3))
                        if st["ring"] and st["reply"] and st["recovery"]:
                            await pg.screenshot(path=str(OUT / f"v5_incoming_{name}.png"))
                            shots_taken["incoming"] = True
                            nxt = [q for q in r["phases"] if q["kind"] == "outgoing" and q["shot"] == ph["shot"]]
                            if nxt and nxt[0]["t1"] - nxt[0]["t0"] > 0.4:
                                st2 = await at(pg, round((nxt[0]["t0"] + nxt[0]["t1"]) / 2, 3))
                                check(f"{name}: outgoing phase is clean", st2["kind"] == "outgoing" and not st2["ring"] and not st2["reply"])
                                await pg.screenshot(path=str(OUT / f"v5_outgoing_{name}.png"))
                                shots_taken["outgoing"] = True
                if not shots_taken["end"] and r["result"] == "lost" and r.get("why") and r.get("end", {}).get("t") is not None:
                    await at(pg, r["end"]["t"] + 0.4)
                    await pg.screenshot(path=str(OUT / f"v5_lost_point_{name}.png"))
                    shots_taken["end"] = True
            check(f"{name}: ring is shown just before your contact", n_in == 0 or n_ok / n_in >= 0.95, f"{n_ok}/{n_in} samples")
            check(f"{name}: ring never shown after your contact", n_after == 0, f"{n_after} bad samples")
            check(f"{name}: every drawn ring is inside the court polygon", n_ring_out == 0, f"{n_rings} rings checked, {n_ring_out} outside")
            # shots to fix + a frozen shot clip
            if await pg.is_visible("#v-fix-wrap"):
                await pg.evaluate("document.getElementById('v-fix-wrap').scrollIntoView({block: 'start'})")
                await pg.wait_for_timeout(1500)
                await pg.screenshot(path=str(OUT / f"v5_shots_to_fix_{name}.png"))
                await pg.click("#v-fix li:first-child button")
                await pg.wait_for_timeout(300)
                if (await pg.get_attribute("#vc-slow", "aria-pressed")) != "true":
                    await pg.click("#vc-slow")
                ok = True
                try:
                    await pg.wait_for_function("window.__ybcPhase && window.__ybcPhase.frozen", timeout=90000)
                except Exception:  # noqa: BLE001
                    ok = False
                check(f"{name}: shot clip plays (slow motion) and freezes at your contact", ok)
                rate = await pg.evaluate("document.getElementById('vc-video').playbackRate")
                check(f"{name}: slow motion is half speed", rate == 0.5)
                await pg.evaluate("window.scrollTo(0, 0)")
                await pg.wait_for_timeout(700)
                await pg.screenshot(path=str(OUT / f"v5_clip_frozen_{name}.png"))
                await pg.evaluate("document.getElementById('v-clip').scrollIntoView({block: 'center'})")
                await pg.wait_for_timeout(300)
                await pg.screenshot(path=str(OUT / f"v5_clip_panel_{name}.png"))
                await pg.screenshot(path=str(OUT / f"v5_clip_full_{name}.png"), full_page=False)
        for img in a.photos or []:
            await pg.goto(a.url)
            await pg.wait_for_timeout(800)
            await pg.set_input_files("#file", img)
            try:
                await pg.wait_for_function("!document.getElementById('verdict').classList.contains('hidden') || "
                                           "!document.getElementById('reject').classList.contains('hidden')", timeout=120000)
            except Exception:  # noqa: BLE001
                pass
            await pg.wait_for_timeout(1500)
            stem = Path(img).stem.split("-")[0]
            await pg.screenshot(path=str(OUT / f"v5_photo_{stem}.png"))
            await pg.screenshot(path=str(OUT / f"v5_photo_{stem}_full.png"), full_page=True)
            print("   photo", stem, (await pg.text_content("#cc-kicker")), "|", (await pg.text_content("#cc-call")), "|", (await pg.text_content("#v-head")))
        await b.close()
    real_errors = [e for e in errors if "favicon" not in e]
    check("no console errors", not real_errors, "; ".join(real_errors[:5]))
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--photos", nargs="*")
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--all-samples", action="store_true")
    sys.exit(asyncio.run(main(ap.parse_args())))
