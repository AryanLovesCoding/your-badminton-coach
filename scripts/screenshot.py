"""Headless screenshots + an animated GIF of the UI for the README (needs a running server + playwright).

    python scripts/screenshot.py [--url http://127.0.0.1:8000] [--chrome /usr/bin/google-chrome] [--real SAMPLE_ID]
"""
import argparse
import asyncio
import io
from pathlib import Path

from PIL import Image
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"


async def main(url, chrome, real):
    OUT.mkdir(parents=True, exist_ok=True)
    async with async_playwright() as p:
        kw = {"executable_path": chrome} if chrome else {}
        browser = await p.chromium.launch(headless=True, args=["--no-sandbox", "--use-gl=swiftshader", "--enable-webgl",
                                                                 "--ignore-gpu-blocklist"], **kw)
        page = await browser.new_page(viewport={"width": 1500, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        await page.goto(url)
        await page.wait_for_timeout(1500)
        await page.screenshot(path=str(OUT / "v2_upload.png"))
        if real:
            frame = sorted((ROOT / "data" / "real_frames").glob("*.jpg"))[0]
            await page.set_input_files("#file", str(frame))
            await page.wait_for_timeout(500)
            await page.wait_for_function("document.querySelector('#scan').classList.contains('hidden')", timeout=90000)
            await page.wait_for_timeout(3500)
            # contains broadcast footage -> git-ignored (*_real*), for local inspection only
            await page.screenshot(path=str(OUT / "v2_photo_real.png"), full_page=True)
        # synthetic demo frame, uploaded like a user would
        await page.set_input_files("#file", str(ROOT / "assets" / "sample_frame.jpg"))
        await page.wait_for_timeout(600)
        await page.wait_for_function("document.querySelector('#scan').classList.contains('hidden')", timeout=90000)
        await page.wait_for_function("document.querySelector('#g-val').textContent.includes('%')", timeout=90000)
        await page.wait_for_timeout(3000)
        await page.screenshot(path=str(OUT / "v2_photo_synthetic.png"), full_page=True)
        # playground + drag the target, recording frames for a GIF
        await page.click("#tab-play")
        await page.wait_for_timeout(3500)
        await page.screenshot(path=str(OUT / "v2_playground.png"), full_page=True)
        frames = []
        await page.click("#v-top")
        await page.wait_for_timeout(600)
        # bring the court into view; the scoreboard is sticky, so it stays in the top-right of the frame
        await page.evaluate("document.querySelector('#court-wrap').scrollIntoView({block: 'end'})")
        await page.wait_for_timeout(400)
        b = await (await page.query_selector("#three")).bounding_box()
        cw = await (await page.query_selector("#court-wrap")).bounding_box()
        side = await (await page.query_selector(".side")).bounding_box()
        crop = {"x": cw["x"] - 10, "y": 0, "width": side["x"] + side["width"] - cw["x"] + 20, "height": cw["y"] + cw["height"] + 10}
        # locate the target ring in screen space via the app's projection helper
        tgt = await page.evaluate("window.__debugTarget ? window.__debugTarget() : null")
        sx, sy = (tgt["x"], tgt["y"]) if tgt else (b["x"] + b["width"] * 0.42, b["y"] + b["height"] * 0.3)
        await page.mouse.move(sx, sy)
        await page.mouse.down()
        path = [(sx + dx, sy + dy) for dx, dy in
                [(-10 * i, 6 * i) for i in range(12)] + [(-120 + 14 * i, 72 - 9 * i) for i in range(18)]]
        for x, y in path:
            await page.mouse.move(x, y, steps=3)
            await page.wait_for_timeout(140)
            png = await page.screenshot(clip=crop)
            frames.append(Image.open(io.BytesIO(png)).convert("RGB"))
        await page.mouse.up()
        await page.wait_for_timeout(800)
        await page.screenshot(path=str(OUT / "v2_playground_drag.png"), full_page=True)
        await page.click("#v-3d")
        await page.wait_for_timeout(400)
        for _ in range(16):
            await page.wait_for_timeout(180)
            png = await page.screenshot(clip=crop)
            frames.append(Image.open(io.BytesIO(png)).convert("RGB"))
        w = 760
        h = round(frames[0].height * w / frames[0].width)
        pal = frames[len(frames) // 2].resize((w, h)).quantize(colors=128, method=Image.Quantize.MEDIANCUT)
        small = [f.resize((w, h), Image.LANCZOS).quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
        small[0].save(OUT / "v2_demo.gif", save_all=True, append_images=small[1:], duration=140, loop=0, optimize=True)
        await browser.close()
        print("saved to", OUT, "| JS errors:", errors or "none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--chrome", default=None)
    ap.add_argument("--real", action="store_true", help="also screenshot the first local real frame (git-ignored output)")
    a = ap.parse_args()
    asyncio.run(main(a.url, a.chrome, a.real))
