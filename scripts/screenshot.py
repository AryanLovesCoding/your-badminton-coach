"""Headless screenshots of the v4 UI for the README (needs a running server + playwright).

    python scripts/screenshot.py [--url http://127.0.0.1:8000] [--chrome /usr/bin/google-chrome]
                                 [--match test_videos/synthetic_phone_match.mp4] [--match-job JOB_ID]

Only committable inputs are used: the bundled synthetic frame (assets/sample_frame.jpg) and the rendered
synthetic test match (`make test-videos`). Real broadcast footage must not end up in reports/figures/ unless
the file name contains "_real" (git-ignored).
"""
import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"


async def drag(page, a, b, steps=12):
    await page.mouse.move(a["x"], a["y"])
    await page.mouse.down()
    for i in range(1, steps + 1):
        await page.mouse.move(a["x"] + (b["x"] - a["x"]) * i / steps, a["y"] + (b["y"] - a["y"]) * i / steps)
        await page.wait_for_timeout(40)
    await page.mouse.up()


async def shoot(browser, url, width, match, match_job, errors):
    page = await browser.new_page(viewport={"width": width, "height": 900})
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
    tag = "v4" if width >= 1400 else f"v4_{width}"
    await page.goto(url)
    await page.wait_for_timeout(1200)
    await page.screenshot(path=str(OUT / f"{tag}_empty.png"))
    # photo mode with the synthetic sample frame, uploaded like a user would
    await page.set_input_files("#file", str(ROOT / "assets" / "sample_frame.jpg"))
    await page.wait_for_function("document.querySelector('#scan').classList.contains('hidden') && !document.body.classList.contains('no-plan')", timeout=180000)
    await page.wait_for_timeout(1500)
    await page.screenshot(path=str(OUT / f"{tag}_photo.png"))
    await page.screenshot(path=str(OUT / f"{tag}_photo_full.png"), full_page=True)
    t = await page.evaluate("window.__debugPhotoTarget()")
    q = await page.evaluate("window.__debugPhotoPoint(1.3, 1.2)")
    if t and q:
        await drag(page, t, q)
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(OUT / f"{tag}_photo_drag.png"))
    await page.click("#tab-play")
    await page.wait_for_timeout(3500)
    await page.screenshot(path=str(OUT / f"{tag}_playground.png"))
    await page.click("#tab-video")
    await page.wait_for_timeout(600)
    await page.screenshot(path=str(OUT / f"{tag}_video_drop.png"))
    if match_job:
        await page.goto(f"{url}/#video/{match_job}")
    elif match:
        await page.set_input_files("#vfile", str(match))
        await page.wait_for_function("location.hash.match(/#video\\/[0-9a-f]{8}/)", timeout=120000)
        await page.wait_for_timeout(6000)
        await page.screenshot(path=str(OUT / f"{tag}_video_progress.png"))
        match_job = (await page.evaluate("location.hash")).split("/")[1]
    else:
        await page.close()
        return match_job
    await page.wait_for_function("!document.getElementById('v-report').classList.contains('hidden')", timeout=1200000)
    await page.wait_for_timeout(2000)
    await page.screenshot(path=str(OUT / f"{tag}_match_report.png"), full_page=True)
    k = await page.query_selector("#v-keys button")
    if k:
        await k.click()
        await page.wait_for_timeout(2600)
        await page.click("#vc-play")
        await page.evaluate("window.scrollTo(0, 0)")
        await page.wait_for_timeout(300)
        await page.screenshot(path=str(OUT / f"{tag}_match_clip.png"))
    await page.close()
    return match_job


async def main(url, chrome, match, match_job):
    OUT.mkdir(parents=True, exist_ok=True)
    errors = []
    async with async_playwright() as p:
        kw = {"executable_path": chrome} if chrome else {}
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox", "--use-gl=swiftshader", "--enable-webgl",
                                                                 "--ignore-gpu-blocklist", "--autoplay-policy=no-user-gesture-required"], **kw)
        job = await shoot(browser, url, 1440, match, match_job, errors)
        await shoot(browser, url, 1100, None, job, errors)
        await browser.close()
    errors = [e for e in errors if "GL Driver" not in e and "WebGL" not in e]
    print("saved to", OUT, "| JS errors:", errors or "none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--match", default=str(ROOT / "test_videos" / "synthetic_phone_match.mp4"))
    ap.add_argument("--match-job", default=None, help="reuse a finished job instead of uploading --match")
    a = ap.parse_args()
    asyncio.run(main(a.url, a.chrome, Path(a.match) if a.match else None, a.match_job))
