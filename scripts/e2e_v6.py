"""Browser checks of v6 (needs a running server, finished video jobs and playwright). Screenshots go to
reports/figures/local/ (git-ignored: they show real footage).

    python scripts/e2e_v6.py --url http://127.0.0.1:8000 --match JOB --rally JOB --photos IMG [IMG ...] [--chrome PATH]

* the wordmark: "Your Badminton Coach" with a lowercase "a" and "i" in mat green, set in Hanken Grotesk;
* photo mode and the Playground: no Settings column; both level sliders move (keyboard and pointer) and the
  advice changes; the opponent slider shows the estimate mark;
* the video report: both sliders re-run the coaching (the numbers change), GOOD shots show no yellow ring and a
  "well played" note, FIX shots keep the guidance, unclear points are grey, excluded from the score and
  explained, every rally names its evidence, and "What you did well" is shown;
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
SRC = {"From the scoreboard", "Called by the line judge", "From where the shuttle landed", "Too close to call"}


def get(url):
    return json.loads(urllib.request.urlopen(url).read())


async def seek(pg, t):
    await pg.evaluate("""async (t) => {
        const v = document.getElementById('vc-video'); v.pause();
        await new Promise((res) => { const done = () => { v.removeEventListener('seeked', done); res(); };
            v.addEventListener('seeked', done); v.currentTime = t; setTimeout(res, 3000); });
        await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        await new Promise((r) => setTimeout(r, 60));
    }""", t)
    return await pg.evaluate("({ph: window.__ybcPhase, co: window.__ybcCallout})")


async def snapshot_advice(pg):
    return await pg.evaluate("(document.getElementById('options').innerText || '') + '|' + document.getElementById('g-val').textContent")


async def wait_update(pg, before, sel_js="(document.getElementById('options').innerText||'') + '|' + document.getElementById('g-val').textContent", timeout=20000):
    try:
        await pg.wait_for_function(f"(b) => !document.body.classList.contains('updating') && ({sel_js}) !== b", arg=before, timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False


async def main(a):
    global OUT
    if a.out:
        OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    errors, checks = [], []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)

    async with async_playwright() as p:
        kw = {"executable_path": a.chrome} if a.chrome else {}
        b = await p.chromium.launch(args=["--no-sandbox", "--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist",
                                          "--autoplay-policy=no-user-gesture-required"], **kw)
        pg = await b.new_page(viewport={"width": 1500, "height": 1000}, device_scale_factor=1)
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console.error: {m.text}") if m.type == "error" else None)
        await pg.goto(a.url)
        await pg.wait_for_timeout(1500)

        # ------------------------------------------------------------ wordmark
        wm = await pg.evaluate("""() => { const s = [...document.querySelectorAll('.mark .ai')];
            return { text: document.querySelector('.mark').textContent, ai: s.map((e) => e.textContent),
                     color: s.map((e) => getComputedStyle(e).color), font: s.map((e) => getComputedStyle(e).fontFamily),
                     loaded: document.fonts.check('800 20px "Hanken Grotesk"'), title: document.title }; }""")
        check("wordmark reads 'Your Badminton Coach'", wm["text"].strip() == "Your Badminton Coach", wm["text"])
        check("the a and i are lowercase, mat green, Hanken Grotesk",
              wm["ai"] == ["a", "i"] and all(c == "rgb(31, 122, 86)" for c in wm["color"]) and all("Hanken" in f for f in wm["font"]) and wm["loaded"],
              json.dumps(wm))
        check("page title", wm["title"].startswith("Your Badminton Coach"), wm["title"])
        await pg.screenshot(path=str(OUT / "v6_wordmark.png"), clip={"x": 0, "y": 0, "width": 420, "height": 64})
        await pg.screenshot(path=str(OUT / "v6_wordmark_x3.png"), clip={"x": 30, "y": 14, "width": 250, "height": 36}, scale="device")
        check("no Settings column", await pg.evaluate("![...document.querySelectorAll('h3')].some((h) => h.textContent.trim() === 'Settings')"))

        # ------------------------------------------------------------ photo mode
        for i, ph in enumerate(a.photos):
            prev = await pg.evaluate("window.__ybcPhotoSeq || 0")
            await pg.set_input_files("#file", ph)
            try:
                await pg.wait_for_function("(p) => (window.__ybcPhotoSeq || 0) > p && window.__ybcPhotoDone === window.__ybcPhotoSeq", arg=prev, timeout=90000)
            except Exception:  # noqa: BLE001
                check(f"photo {Path(ph).name} analysed", False)
                continue
            await pg.wait_for_timeout(900)
            if await pg.evaluate("document.body.classList.contains('no-plan')"):
                check(f"photo {Path(ph).name}: rejected (no rally)", True)
                continue
            st = await pg.evaluate("""() => ({ you: document.getElementById('in-you').value, opp: document.getElementById('in-opp').value,
                est: !document.querySelector('#lvl-opp .lvl-est').hidden, note: document.querySelector('#lvl-opp .lvl-note-text').textContent,
                wait: document.body.classList.contains('photo-wait') })""")
            check(f"photo {i + 1}: both sliders shown", st["you"] is not None and st["opp"] is not None, json.dumps(st))
            b0 = await snapshot_advice(pg)
            # opponent: keyboard (End = professional)
            await pg.focus("#in-opp")
            await pg.keyboard.press("End" if float(st["opp"]) < 2.6 else "Home")
            ok1 = await wait_update(pg, b0)
            b1 = await snapshot_advice(pg)
            # you: pointer, click near the left end of the line (beginner)
            box = await pg.locator("#in-you").bounding_box()
            low = float(st["you"]) > 1.5
            await pg.mouse.click(box["x"] + (0.06 if low else 0.94) * box["width"], box["y"] + box["height"] / 2)
            ok2 = await wait_update(pg, b1)
            vals = await pg.evaluate("[document.getElementById('in-you').value, document.getElementById('in-opp').value, document.getElementById('in-you').getAttribute('aria-valuetext')]")
            moved = float(vals[0]) < 0.5 if low else float(vals[0]) > 2.5
            if st["wait"]:
                check(f"photo {i + 1} ({Path(ph).name}): sliders move ('opponent to play' photo: the advice is about their shot)", moved, str(vals))
            else:
                check(f"photo {i + 1} ({Path(ph).name}): moving the opponent's slider changes the advice", ok1, f"{b0[:60]!r} -> {b1[:60]!r}")
                check(f"photo {i + 1} ({Path(ph).name}): moving your slider (pointer) changes the advice", ok2 and moved, str(vals))
            if i == 0:
                await pg.evaluate("window.scrollTo(0, 0)")
                await pg.wait_for_timeout(500)
                await pg.screenshot(path=str(OUT / "v6_photo_top.png"))
                await pg.screenshot(path=str(OUT / "v6_photo_sliders_full.png"), full_page=True)
                el = pg.locator(".cols3.details")
                await el.scroll_into_view_if_needed()
                await pg.wait_for_timeout(300)
                await el.screenshot(path=str(OUT / "v6_photo_sliders.png"))
            # reset to the estimate
            if await pg.is_visible("#lvl-opp .lvl-reset"):
                b2 = await snapshot_advice(pg)
                await pg.click("#lvl-opp .lvl-reset")
                await wait_update(pg, b2)
                check(f"photo {i + 1}: 'Back to our estimate' resets the opponent", not await pg.is_visible("#lvl-opp .lvl-reset"))

        # ------------------------------------------------------------ Playground
        await pg.click("#tab-play")
        await pg.wait_for_function("!document.body.classList.contains('no-plan')", timeout=60000)
        await pg.wait_for_timeout(1200)
        b0 = await snapshot_advice(pg)
        await pg.focus("#in-you")
        await pg.keyboard.press("Home")
        okp1 = await wait_update(pg, b0)
        b1 = await snapshot_advice(pg)
        await pg.focus("#in-opp")
        await pg.keyboard.press("Home")
        okp2 = await wait_update(pg, b1)
        check("Playground: your slider changes the advice", okp1, f"{b0[:50]!r}")
        check("Playground: the opponent's slider changes the advice", okp2)
        el = pg.locator(".cols3.details")
        await el.scroll_into_view_if_needed()
        await el.screenshot(path=str(OUT / "v6_playground_sliders.png"))
        await pg.click("#tab-photo")
        await pg.wait_for_timeout(500)

        # ------------------------------------------------------------ the match video
        for job, kind in ((a.match, "match"), (a.rally, "rally")):
            if not job:
                continue
            rep = get(f"{a.url}/api/video/{job}/report")
            await pg.goto(f"{a.url}/#video/{job}/r1")
            await pg.wait_for_function("!document.getElementById('v-report').classList.contains('hidden')", timeout=60000)
            await pg.wait_for_function("document.getElementById('vc-video').readyState >= 1", timeout=30000)
            await pg.wait_for_timeout(800)
            pts = rep["summary"]["points"]
            unclear = [i for i, r in enumerate(rep["rallies"]) if r["result"] == "unclear"]
            if kind == "match":
                shown = await pg.evaluate("[document.getElementById('vs-you').textContent, document.getElementById('vs-opp').textContent]")
                check(f"{kind}: the score counts only decided points", shown == [str(pts["won"]), str(pts["lost"])] and pts["won"] + pts["lost"] + len(unclear) == len(rep["rallies"]), f"{shown} {pts}")
                grey = await pg.evaluate("[...document.querySelectorAll('#v-timeline button.unclear')].map((b) => getComputedStyle(b.querySelector('i')).backgroundColor)")
                check(f"{kind}: unclear rallies are grey in the timeline", len(grey) == len(unclear) and all(g in ("rgb(201, 208, 204)", "rgb(184, 193, 188)") for g in grey), str(grey[:3]))
                n_list = await pg.evaluate("document.querySelectorAll('#v-unclear li').length")
                txt = await pg.evaluate("document.getElementById('v-unclear').innerText")
                check(f"{kind}: unclear points listed with a plain reason", n_list == len(unclear) and (not unclear or "counted" in txt or "couldn't" in txt or "can't" in txt), txt[:160])
                check(f"{kind}: how the points were decided is stated", "How the points were decided" in (await pg.text_content("#v-decided")))
                well = await pg.evaluate("!document.getElementById('v-well').classList.contains('hidden') && document.getElementById('v-well-text').textContent")
                check(f"{kind}: 'What you did well' shown", bool(well), str(well))
            # evidence label on several rallies
            labs = []
            for ri in range(min(len(rep["rallies"]), 8)):
                await pg.evaluate(f"document.querySelectorAll('#v-timeline button')[{ri}] ? document.querySelectorAll('#v-timeline button')[{ri}].click() : null")
                await pg.wait_for_timeout(120)
                labs.append(await pg.evaluate("(document.querySelector('#v-shotlist li.end .v-src') || {}).textContent || (document.querySelector('#v-shotlist li.end b') || {}).textContent || ''"))
                labs.append(await pg.evaluate("(document.querySelector('#vc-result .v-src') || {}).textContent || ''"))
            ok_lab = lambda l: l.rstrip(".") in SRC or l.startswith("Too close to call") or l.startswith("not counted")  # noqa: E731
            check(f"{kind}: every rally names its evidence", all(ok_lab(l) for l in labs), str(set(labs)))
            await pg.evaluate("document.getElementById('vc-video').pause()")

            # GOOD and FIX moments
            good = fix = None
            for ri, r in enumerate(rep["rallies"]):
                for ph in r.get("phases") or []:
                    if ph["kind"] != "incoming" or ph["t1"] - ph["t0"] < 0.5:
                        continue
                    s = r["shots"][ph["shot"]]
                    rt = (s.get("rating") or {}).get("rating")
                    nxt = [q for q in r["phases"] if q["kind"] == "outgoing" and q["shot"] == ph["shot"]]
                    if rt == "good" and good is None and nxt and nxt[0]["t1"] - nxt[0]["t0"] > 0.4:
                        good = (ri, ph, nxt[0])
                    if rt == "fix" and fix is None and (s.get("advice") or {}).get("draw", {}).get("ok") and nxt and nxt[0]["t1"] - nxt[0]["t0"] > 0.3:
                        fix = (ri, ph, nxt[0])
            await pg.evaluate("window.scrollTo(0, 0)")
            if good:
                ri, ph, out = good
                await pg.evaluate(f"document.querySelectorAll('#v-timeline button')[{ri}] && document.querySelectorAll('#v-timeline button')[{ri}].click()")
                st = await seek(pg, round(ph["t1"] - 0.15, 3))
                check(f"{kind}: GOOD shot, incoming phase: no yellow ring, no advice", st["ph"]["kind"] == "incoming" and not st["ph"]["ring"]
                      and st["ph"]["rating"] == "good" and (st["co"] is None or st["co"].get("hidden")), json.dumps(st)[:200])
                st = await seek(pg, round(min(out["t1"] - 0.05, out["t0"] + 0.35), 3))
                check(f"{kind}: GOOD shot, after contact: a quiet positive note", (st["co"] or {}).get("cls") == "well", json.dumps(st["co"]))
                await pg.screenshot(path=str(OUT / f"v6_well_played_{kind}.png"))
            else:
                check(f"{kind}: has a GOOD shot to check", kind == "rally")
            await pg.evaluate("window.scrollTo(0, 0)")
            if fix:
                ri, ph, out = fix
                await pg.evaluate(f"document.querySelectorAll('#v-timeline button')[{ri}] && document.querySelectorAll('#v-timeline button')[{ri}].click()")
                st = await seek(pg, round(ph["t1"] - 0.15, 3))
                check(f"{kind}: FIX shot, incoming phase: the full guidance", st["ph"]["ring"] and st["ph"]["rating"] == "fix" and (st["co"] or {}).get("cls") == "good", json.dumps(st)[:200])
                await pg.screenshot(path=str(OUT / f"v6_fix_moment_{kind}.png"))
                st = await seek(pg, round(min(out["t1"] - 0.05, out["t0"] + 0.25), 3))
                check(f"{kind}: FIX shot, after contact: 'Better: ...'", (st["co"] or {}).get("big", "").startswith("Better"), json.dumps(st["co"]))
            else:
                check(f"{kind}: has a FIX shot to check", kind == "rally")

            # report screenshots
            if kind == "match":
                if unclear:
                    await pg.evaluate(f"document.querySelectorAll('#v-timeline button')[{unclear[0]}].click()")
                    await pg.wait_for_timeout(300)
                    await pg.evaluate("document.getElementById('vc-video').pause()")
                await pg.evaluate("document.getElementById('v-tl-wrap').scrollIntoView({block: 'start'})")
                await pg.evaluate("window.scrollBy(0, -260)")
                await pg.wait_for_timeout(400)
                await pg.screenshot(path=str(OUT / "v6_report_unclear.png"))
                await pg.evaluate("document.querySelector('.v-notes').scrollIntoView({block: 'start'})")
                await pg.evaluate("window.scrollBy(0, -40)")
                await pg.wait_for_timeout(300)
                await pg.screenshot(path=str(OUT / "v6_report_did_well.png"))
                await pg.evaluate("window.scrollTo(0, 0)")
                await pg.screenshot(path=str(OUT / "v6_report_full.png"), full_page=True)

            # the sliders re-run the coaching (not the vision)
            before = get(f"{a.url}/api/video/{job}/report")
            await pg.evaluate("document.getElementById('v-levels').scrollIntoView({block: 'center'})")
            await pg.focus("#v-opp")
            await pg.keyboard.press("Home")
            await pg.wait_for_timeout(300)
            box = await pg.locator("#v-you").bounding_box()
            await pg.mouse.click(box["x"] + 0.97 * box["width"], box["y"] + box["height"] / 2)
            busy = False
            for _ in range(30):
                await pg.wait_for_timeout(100)
                busy = busy or "Updating" in (await pg.text_content("#v-lvl-state") or "")
            try:
                await pg.wait_for_function("(document.getElementById('v-lvl-state').textContent || '').startsWith('Updated')", timeout=180000)
                done = True
            except Exception:  # noqa: BLE001
                done = False
            after = get(f"{a.url}/api/video/{job}/report")
            check(f"{kind}: sliders show 'Updating the coaching…'", busy)
            check(f"{kind}: sliders re-ran the coaching with the new levels", done and after["levels"]["opponent"] == 0 and after["levels"]["you"] > 2.8,
                  json.dumps(after.get("levels"))[:160])
            pw = lambda R: [s["feedback"]["played"]["p_win"] for r in R["rallies"] for s in r["shots"] if s.get("feedback")]  # noqa: E731
            check(f"{kind}: the win chances changed", pw(before) != pw(after))
            el = pg.locator("#v-levels")
            await el.screenshot(path=str(OUT / f"v6_video_sliders_{kind}.png"))
            # back to the defaults
            await pg.focus("#v-you")
            await pg.keyboard.press("PageDown")
            if await pg.is_visible("#v-lvl-opp .lvl-reset"):
                await pg.click("#v-lvl-opp .lvl-reset")
            await pg.wait_for_function("(document.getElementById('v-lvl-state').textContent || '').startsWith('Updated')", timeout=180000)

        await b.close()
    real_errors = [e for e in errors if "favicon" not in e]
    check("no console errors", not real_errors, "; ".join(real_errors[:5]))
    bad = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(bad)}/{len(checks)} checks passed")
    return 1 if bad else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--match")
    ap.add_argument("--rally")
    ap.add_argument("--photos", nargs="*", default=[])
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--out", default=None, help="screenshot folder (default reports/figures/local/; README images: synthetic footage only)")
    sys.exit(asyncio.run(main(ap.parse_args())))
