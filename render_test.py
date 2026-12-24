import io
import json
import os
import subprocess
import urllib.parse
import numpy as np
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
TOPIC = os.environ["TOPIC"]
FEEDBACK = os.environ.get("FEEDBACK", "").strip()

client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"})

W, H, FPS, DURATION = 1920, 1080, 30, 10
TOTAL_FRAMES = FPS * DURATION


def send_telegram_error(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": f"Render error: {msg}"}, timeout=20)


def get_visual_plan(topic: str, feedback: str) -> dict:
    prompt = (
        f"Create a Story Arcade visual config JSON for a 10-second intro about: {topic}.\n"
        f"User feedback to apply (if any): {feedback or 'None'}\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"character_prompt": "detailed comic pose", "sky_top": "#0b1026", '
        '"sky_bottom": "#2b1055", "accent_color": "#ff2a55", '
        '"stage_text": "STAGE 01 // ORIGIN", "stamp_text": "THREAT DETECTED", '
        '"char_scale": 0.72}'
    )
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def generate_cutout(character_prompt: str) -> Image.Image:
    style_lock = (
        "Flat 2D vector comic illustration, thick clean black ink outlines, "
        "cel-shaded flat colors with 2-tone shadows, bold readable silhouette, "
        "centered upper-body action pose, isolated on a pure flat solid bright chroma green "
        "background #00FF00, no background scenery, no text, no shadows on background. "
        f"Subject: {character_prompt}"
    )
    encoded = urllib.parse.quote(style_lock)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=1024&nologo=true&model=flux"
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()

    img = Image.open(io.BytesIO(resp.content)).convert("RGBA")

    # Clean chroma-green key removal
    arr = np.array(img)
    r, g, b, a = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2], arr[:, :, 3]
    green_mask = (g > 130) & (g > r * 1.2) & (g > b * 1.2)
    arr[green_mask, 3] = 0
    return Image.fromarray(arr)


def hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def build_background(sky_top: str, sky_bottom: str) -> Image.Image:
    top = np.array(hex_to_rgb(sky_top), dtype=np.float32)
    bot = np.array(hex_to_rgb(sky_bottom), dtype=np.float32)
    t = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t) + bot * t).astype(np.uint8)
    bg = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")

    draw = ImageDraw.Draw(bg)
    rng = np.random.default_rng(42)
    x = 0
    while x < W:
        bw = int(rng.integers(70, 170))
        bh = int(rng.integers(180, 520))
        draw.rectangle([x, H - bh, x + bw, H], fill=(12, 14, 24, 255))
        for wy in range(H - bh + 20, H - 30, 36):
            for wx in range(x + 14, x + bw - 18, 28):
                if rng.random() > 0.65:
                    draw.rectangle([wx, wy, wx + 12, wy + 18], fill=(255, 220, 110, 160))
        x += bw - 8
    return bg


def render_video(cfg: dict, cutout: Image.Image, out_path: str):
    bg = build_background(cfg["sky_top"], cfg["sky_bottom"])
    accent = hex_to_rgb(cfg["accent_color"])
    char_h = int(H * float(cfg.get("char_scale", 0.72)))
    aspect = cutout.width / max(cutout.height, 1)
    cutout_resized = cutout.resize((int(char_h * aspect), char_h), Image.LANCZOS)

    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 52)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 32)
    except Exception:
        font_lg = ImageFont.load_default()
        font_md = ImageFont.load_default()

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgba", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", out_path,
        ],
        stdin=subprocess.PIPE,
    )

    for f in range(TOTAL_FRAMES):
        t = f / FPS
        frame = bg.copy()

        # Character slide-in + idle breathing bob
        slide = min(1.0, t / 0.8)
        ease = 1 - (1 - slide) ** 3
        bob_y = int(np.sin(t * 3.5) * 14)
        cx = int((W - cutout_resized.width) // 2 + (1 - ease) * 400)
        cy = int(H - cutout_resized.height + 40 + bob_y)
        frame.alpha_composite(cutout_resized, (cx, cy))

        draw = ImageDraw.Draw(frame)

        # Top Arcade Telemetry Bar
        draw.rectangle([0, 0, W, 92], fill=(8, 10, 18, 220))
        draw.line([0, 92, W, 92], fill=(*accent, 255), width=4)
        draw.text((40, 26), cfg["stage_text"], fill=(255, 255, 255, 255), font=font_md)

        # Animated HP / Power Bar
        bar_w = 420
        fill_w = int(bar_w * (0.35 + 0.65 * min(1.0, t / 4.0)))
        draw.rectangle([W - bar_w - 50, 26, W - 50, 66], outline=(255, 255, 255, 220), width=3)
        draw.rectangle([W - bar_w - 44, 32, W - bar_w - 44 + fill_w - 12, 60], fill=(*accent, 255))

        # Impact Stamp (slams in at t = 2.0s)
        if t >= 2.0:
            stamp_box = [60, 140, 680, 240]
            draw.rectangle(stamp_box, fill=(10, 10, 16, 210), outline=(*accent, 255), width=5)
            draw.text((88, 162), cfg["stamp_text"], fill=(*accent, 255), font=font_lg)

        # Subtle CRT scanlines
        for sy in range(0, H, 6):
            draw.line([0, sy, W, sy], fill=(0, 0, 0, 35), width=1)

        ffmpeg.stdin.write(frame.tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()


def send_to_telegram(video_path: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendVideo"
    keyboard = {
        "inline_keyboard": [
            [
                {"text": "Approve Visuals", "callback_data": "approve_visuals"},
                {"text": "Give Feedback", "callback_data": "visual_feedback"},
            ]
        ]
    }
    with open(video_path, "rb") as vf:
        requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "caption": f"10s Visual Test: {TOPIC}\nTap Approve or Give Feedback to tweak it.",
                "reply_markup": json.dumps(keyboard),
            },
            files={"video": vf},
            timeout=120,
        )


if __name__ == "__main__":
    try:
        cfg = get_visual_plan(TOPIC, FEEDBACK)
        cutout = generate_cutout(cfg["character_prompt"])
        render_video(cfg, cutout, "test_10s.mp4")
        send_to_telegram("test_10s.mp4")
    except Exception as e:
        send_telegram_error(str(e))
        raise