"""Frame renderer: drives stage.html in headless Chromium and pipes JPEG frames into ffmpeg with the mixed audio."""
import math
import os
import subprocess

from playwright.sync_api import sync_playwright

from .timeline import MAX_TOTAL

W, H, FPS = 1920, 1080, 30
STAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage.html")


def render_video(timeline, mix_wav, out_mp4):
    total = float(timeline["duration"])
    if total > MAX_TOTAL + 1e-6:
        raise SystemExit(f"Refusing to render {total:.2f}s; hard cap is {MAX_TOTAL:.0f}s")
    frames = int(math.ceil(total * FPS))
    ff = subprocess.Popen(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "mjpeg", "-i", "-",
            "-i", mix_wav,
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-r", str(FPS), "-shortest",
            "-movflags", "+faststart", out_mp4,
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(args=["--no-sandbox", "--disable-gpu"])
            page = browser.new_page(viewport={"width": W, "height": H}, device_scale_factor=1)
            page.goto("file://" + STAGE)
            page.evaluate("tl => window.setTimeline(tl)", timeline)
            for f in range(frames):
                page.evaluate("t => window.renderAt(t)", f / FPS)
                ff.stdin.write(page.screenshot(type="jpeg", quality=95))
                if f % 300 == 0:
                    print(f"frame {f}/{frames}", flush=True)
            browser.close()
    finally:
        if ff.stdin:
            ff.stdin.close()
    rc = ff.wait()
    if rc != 0 or not os.path.exists(out_mp4):
        raise SystemExit(f"ffmpeg failed with code {rc}")
