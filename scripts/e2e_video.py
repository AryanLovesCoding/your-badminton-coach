"""End-to-end browser test of the Match video mode (+ a regression check of the photo mode and the
Playground). Needs a running server and playwright (pip install -r requirements-dev.txt).

    python scripts/e2e_video.py [--url http://127.0.0.1:8000] [--rally CLIP.mp4] [--match MATCH.mp4] [--out DIR]

Screenshots go to reports/figures/e2e/ (git-ignored, because they can show broadcast footage). Exits non-zero on any failed check or uncaught
console error.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]


async def main(url, rally, match, out, chrome):
    out.mkdir(parents=True, exist_ok=True)
    errors, checks = [], []

    def check(name, ok):
        checks.append((name, bool(ok)))
        print(("PASS " if ok else "FAIL ") + name)

    async with async_playwright() as p:
        kw = {"executable_path": chrome} if chrome else {}
        b = await p.chromium.launch(args=["--no-sandbox", "--use-gl=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist",
                                          "--autoplay-policy=no-user-gesture-required"], **kw)
        pg = await b.new_page(viewport={"width": 1500, "height": 1000})
        pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
        pg.on("console", lambda m: errors.append(f"console.error: {m.text}") if m.type == "error" else None)
        await pg.goto(url)
        await pg.wait_for_timeout(1500)

        # ---------------------------------------------------------------- 1. one real rally
        await pg.click("#tab-video")
        await pg.wait_for_timeout(500)
        check("video tab shows the drop zone", await pg.is_visible("#v-drop"))
        await pg.screenshot(path=str(out / "e2e_video_drop.png"))
        await pg.set_input_files("#vfile", str(rally))
        await pg.wait_for_function("document.querySelector('#vp-stage').textContent.includes('…')", timeout=60000)
        await pg.wait_for_timeout(2500)
        await pg.screenshot(path=str(out / "e2e_video_progress.png"))
        stage = (await pg.text_content("#vp-stage")) or ""
        print("   stage:", repr(stage))
        check("progress shows a badminton stage name", any(k.lower() in stage.lower() for k in
                                                           ("rallies", "shuttle", "lines", "coach", "Checking", "Uploading", "Starting", "Waiting", "time", "Full")))
        await pg.wait_for_function("!document.getElementById('v-report').classList.contains('hidden')", timeout=600000)
        await pg.wait_for_timeout(1200)
        check("single clip opens in rally mode", await pg.evaluate("document.body.classList.contains('v-rallymode')"))
        check("near-side note is shown", "near-side" in (await pg.text_content("#v-note")))
        n_shots = await pg.evaluate("document.querySelectorAll('#v-shotlist li[data-i]').length")
        check("rally has a shot-by-shot list", n_shots >= 2)
        await pg.click("#vc-play")
        await pg.wait_for_timeout(2500)
        playing = await pg.evaluate("!document.getElementById('vc-video').paused || document.getElementById('vc-video').currentTime > 0")
        check("clip plays from the original video (Range requests)", playing)
        painted = await pg.evaluate("""(() => { const c = document.getElementById('vc-canvas'); const g = c.getContext('2d');
            const d = g.getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 16) if (d[i] > 0) n++; return n; })()""")
        check("overlay canvas draws on top of the video", painted > 20)
        await pg.screenshot(path=str(out / "e2e_rally_playing_real.png"))
        for _ in range(3):
            await pg.click("#vc-next")
            await pg.wait_for_timeout(500)
        cur = await pg.evaluate("[...document.querySelectorAll('#v-shotlist li.cur')].map(l => l.dataset.i)")
        check("stepping hit to hit highlights the shot", len(cur) == 1)
        await pg.wait_for_timeout(600)
        await pg.screenshot(path=str(out / "e2e_rally_report_real.png"), full_page=True)

        # ---------------------------------------------------------------- 2. a whole match, refresh mid-job
        await pg.set_input_files("#vfile", str(match))
        await pg.wait_for_function("location.hash.match(/#video\\/[0-9a-f]{8}/)", timeout=120000)
        await pg.wait_for_timeout(2500)
        h = await pg.evaluate("location.hash")
        await pg.reload()
        await pg.wait_for_timeout(2500)
        resumed = await pg.evaluate("location.hash") == h and (await pg.is_visible("#v-progress") or await pg.is_visible("#v-report"))
        check("refreshing mid-job resumes the same job", resumed)
        await pg.wait_for_function("!document.getElementById('v-report').classList.contains('hidden')", timeout=900000)
        await pg.wait_for_timeout(1500)
        check("match opens in match mode", not await pg.evaluate("document.body.classList.contains('v-rallymode')"))
        check("coach's notes have takeaways", await pg.evaluate("document.querySelectorAll('#v-takeaways li').length") >= 1)
        check("stats are drawn", await pg.evaluate("document.querySelectorAll('#v-stats svg').length") >= 3)
        check("key moments listed", await pg.evaluate("document.querySelectorAll('#v-keys button').length") >= 1)
        n_r = await pg.evaluate("document.querySelectorAll('#v-timeline button').length")
        check("rally timeline lists the rallies", n_r >= 2)
        await pg.screenshot(path=str(out / "e2e_match_report.png"), full_page=True)
        await pg.click(f"#v-timeline button:nth-child({min(3, n_r)})")
        await pg.wait_for_timeout(2200)
        check("clicking a rally opens it", (await pg.text_content("#vc-title")).strip() == f"Rally {min(3, n_r)}")
        await pg.click("[data-map='cover']")
        await pg.wait_for_timeout(300)
        await pg.evaluate("document.querySelector('#v-player').scrollIntoView()")
        await pg.wait_for_timeout(400)
        await pg.screenshot(path=str(out / "e2e_match_clip.png"))
        k = await pg.query_selector("#v-keys button")
        if k:
            await k.click()
            await pg.wait_for_timeout(800)

        # ---------------------------------------------------------------- 3. photo mode + playground still work
        await pg.click("#tab-photo")
        await pg.wait_for_timeout(500)
        await pg.set_input_files("#file", str(ROOT / "assets" / "sample_frame.jpg"))
        await pg.wait_for_function("document.querySelector('#scan').classList.contains('hidden') && document.querySelector('#g-val').textContent.includes('%')",
                                   timeout=180000)
        await pg.wait_for_timeout(1500)
        check("photo mode still analyses a frame", "%" in (await pg.text_content("#g-val")))
        await pg.screenshot(path=str(out / "e2e_photo_regression.png"))
        await pg.click("#tab-play")
        await pg.wait_for_timeout(3000)
        check("playground still plans", "%" in (await pg.text_content("#g-val")) and await pg.is_visible("#three"))
        await pg.screenshot(path=str(out / "e2e_playground_regression.png"))
        await pg.click("#tab-video")
        await pg.wait_for_timeout(800)
        check("switching back keeps the report", await pg.is_visible("#v-report"))
        await b.close()
    real = [e for e in errors if "GL Driver" not in e and "WebGL" not in e]
    check(f"no uncaught console errors ({len(real)})", not real)
    for e in real[:10]:
        print("  ", e)
    failed = [n for n, ok in checks if not ok]
    print(f"\n{len(checks) - len(failed)}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--rally", default=str(ROOT / "data/raw/TracknetV3/raw_data2/00009.mp4"))
    ap.add_argument("--match", default=str(ROOT / "test_videos/synthetic_phone_match.mp4"))
    ap.add_argument("--out", default=str(ROOT / "reports/figures/e2e"))
    ap.add_argument("--chrome", default=None)
    a = ap.parse_args()
    sys.exit(asyncio.run(main(a.url, Path(a.rally), Path(a.match), Path(a.out), a.chrome)))
