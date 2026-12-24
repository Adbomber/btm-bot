import io
import json
import math
import os
import subprocess
import urllib.parse
import numpy as np
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from rembg import remove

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


def hex_to_rgb(h: str, default=(255, 42, 85)) -> tuple[int, int, int]:
    try:
        h = str(h).strip().lstrip("#")
        if len(h) == 6:
            return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))
    except Exception:
        pass
    return default


def get_visual_plan(topic: str, feedback: str) -> dict:
    prompt = (
        f"Create a Story Arcade 2.5D visual config JSON for a 10-second intro about: {topic}.\n"
        f"CRITICAL - Apply this user feedback & reference style to BOTH the character_prompt and colors/HUD: {feedback or 'None'}\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"character_prompt": "highly detailed comic character description, pose, expression, suit details", '
        '"sky_top": "#070b1a", "sky_bottom": "#1f103d", "accent_color": "#ff2a55", '
        '"stage_text": "STAGE 01 // ORIGIN", "stamp_text": "THREAT DETECTED", '
        '"intel_title": "SUBJECT // BATMAN", "stat_1_label": "COMBAT", "stat_1_val": 96, '
        '"stat_2_label": "STEALTH", "stat_2_val": 99, "char_scale": 0.82}'
    )
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def generate_clean_cutout(character_prompt: str, accent_rgb: tuple) -> Image.Image:
    style_lock = (
        "2D comic book vector illustration in Story Arcade YouTube animation style, "
        "thick crisp black ink outlines, bold cel-shaded flat colors with sharp 2-tone shadows, "
        "high detail, dynamic heroic upper-body pose, isolated on a pure plain solid white background, "
        "no background scenery, no city, no text, no watermark. "
        f"Character: {character_prompt}"
    )
    encoded = urllib.parse.quote(style_lock)
    seed = int.from_bytes(os.urandom(2), "big")
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=1024&height=1024&nologo=true&model=flux&seed={seed}"
    resp = requests.get(url, timeout=90)
    resp.raise_for_status()

    raw_img = Image.open(io.BytesIO(resp.content)).convert("RGBA")
    cutout = remove(raw_img).convert("RGBA")

    # Trim empty transparent borders so scaling is exact
    bbox = cutout.getbbox()
    if bbox:
        cutout = cutout.crop(bbox)

    # Add subtle colored rim-glow behind cutout so it blends into the 2.5D scene
    pad = 36
    canvas = Image.new("RGBA", (cutout.width + pad * 2, cutout.height + pad * 2), (0, 0, 0, 0))
    alpha = cutout.split()[3]
    glow = Image.new("RGBA", cutout.size, (*accent_rgb, 140))
    glow.putalpha(alpha)
    glow_canvas = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    glow_canvas.paste(glow, (pad, pad))
    glow_canvas = glow_canvas.filter(ImageFilter.GaussianBlur(radius=18))

    canvas.alpha_composite(glow_canvas)
    canvas.alpha_composite(cutout, (pad, pad))
    return canvas


def make_sky_gradient(top_rgb, bot_rgb) -> Image.Image:
    top = np.array(top_rgb, dtype=np.float32)
    bot = np.array(bot_rgb, dtype=np.float32)
    t = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t) + bot * t).astype(np.uint8)
    sky = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    cx, cy = int(W * 0.72), int(H * 0.30)
    for r in range(360, 40, -20):
        alpha = int(18 * (1 - r / 360))
        gd.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(220, 230, 255, alpha))
    gd.ellipse([cx - 65, cy - 65, cx + 65, cy + 65], fill=(245, 248, 255, 230))
    sky.alpha_composite(glow)
    return sky


def make_city_layer(seed: int, min_h: int, max_h: int, color: tuple, win_alpha: int, accent: tuple) -> Image.Image:
    layer_w = int(W * 1.4)
    img = Image.new("RGBA", (layer_w, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    rng = np.random.default_rng(seed)
    x = 0
    while x < layer_w:
        bw = int(rng.integers(75, 185))
        bh = int(rng.integers(min_h, max_h))
        top_y = H - bh
        draw.rectangle([x, top_y, x + bw, H], fill=color, outline=(5, 7, 14, 255), width=3)
        side_col = (max(0, color[0] - 10), max(0, color[1] - 10), max(0, color[2] - 10), 255)
        draw.rectangle([x + bw - 22, top_y, x + bw, H], fill=side_col)
        if rng.random() > 0.72:
            draw.rectangle([x + 8, top_y - 6, x + bw - 8, top_y], fill=(*accent, 200))
        if win_alpha > 0:
            for wy in range(top_y + 24, H - 40, 34):
                for wx in range(x + 14, x + bw - 34, 26):
                    if rng.random() > 0.62:
                        draw.rectangle([wx, wy, wx + 12, wy + 18], fill=(255, 225, 130, win_alpha))
        x += bw - 10
    return img


def draw_hud(frame: Image.Image, t: float, cfg: dict, font_lg, font_md, font_sm):
    accent = hex_to_rgb(cfg.get("accent_color", "#ff2a55"))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Top Arcade Telemetry Bar
    d.rectangle([0, 0, W, 88], fill=(8, 10, 18, 225))
    d.line([0, 88, W, 88], fill=(*accent, 255), width=4)
    d.text((38, 24), cfg.get("stage_text", "STAGE 01 // ORIGIN"), fill=(255, 255, 255, 255), font=font_md)
    d.text((W // 2 - 90, 28), f"REC 00:{t:05.2f}", fill=(*accent, 230), font=font_sm)

    bar_w = 400
    fill_ratio = 0.25 + 0.75 * min(1.0, t / 3.5)
    fill_w = int((bar_w - 12) * fill_ratio)
    d.rectangle([W - bar_w - 45, 24, W - 45, 64], outline=(255, 255, 255, 220), width=3)
    d.rectangle([W - bar_w - 39, 30, W - bar_w - 39 + fill_w, 58], fill=(*accent, 255))

    # Beat 1 (t >= 2.0s): Impact Stamp with overshoot slam
    if t >= 2.0:
        dt = t - 2.0
        scale = 1.35 - 0.35 * min(1.0, dt / 0.14)
        bw, bh = int(600 * scale), int(96 * scale)
        bx = 64 - (bw - 600) // 2
        by = 140 - (bh - 96) // 2
        d.rectangle([bx, by, bx + bw, by + bh], fill=(10, 12, 20, 225), outline=(*accent, 255), width=5)
        d.text((bx + 28, by + 20), cfg.get("stamp_text", "THREAT DETECTED"), fill=(*accent, 255), font=font_lg)

    # Beat 2 (t >= 5.5s): Tactical INTEL / PLAYER CARD
    if t >= 5.5:
        slide = min(1.0, (t - 5.5) / 0.35)
        ease = 1 - (1 - slide) ** 3
        card_w, card_h = 470, 310
        cx = int(W - card_w - 55 + (1 - ease) * 560)
        cy = 150
        d.rectangle([cx, cy, cx + card_w, cy + card_h], fill=(8, 11, 20, 225), outline=(*accent, 255), width=3)
        d.rectangle([cx, cy, cx + card_w, cy + 48], fill=(*accent, 230))
        d.text((cx + 18, cy + 10), cfg.get("intel_title", f"SUBJECT // {TOPIC.upper()}"), fill=(10, 10, 15, 255), font=font_sm)

        for idx, (lbl_k, val_k) in enumerate([("stat_1_label", "stat_1_val"), ("stat_2_label", "stat_2_val")]):
            sy = cy + 72 + idx * 74
            lbl = str(cfg.get(lbl_k, "POWER"))
            val = min(100, max(10, int(cfg.get(val_k, 90))))
            anim_val = int(val * min(1.0, (t - 5.7) / 0.6)) if t > 5.7 else 0
            d.text((cx + 20, sy), f"{lbl}: {anim_val}%", fill=(240, 245, 255, 255), font=font_sm)
            d.rectangle([cx + 20, sy + 32, cx + card_w - 20, sy + 52], outline=(255, 255, 255, 160), width=2)
            bar_len = int((card_w - 46) * (anim_val / 100.0))
            d.rectangle([cx + 23, sy + 35, cx + 23 + bar_len, sy + 49], fill=(*accent, 255))

        rx, ry, rr = cx + card_w - 64, cy + card_h - 46, 30
        d.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], outline=(0, 255, 140, 200), width=2)
        ang = t * 4.5
        d.line([rx, ry, rx + math.cos(ang) * rr, ry + math.sin(ang) * rr], fill=(0, 255, 140, 255), width=3)

    for sy in range(0, H, 6):
        d.line([0, sy, W, sy], fill=(0, 0, 0, 32), width=1)

    frame.alpha_composite(overlay)


def render_video(cfg: dict, cutout: Image.Image, out_path: str):
    accent = hex_to_rgb(cfg.get("accent_color", "#ff2a55"))
    sky = make_sky_gradient(
        hex_to_rgb(cfg.get("sky_top", "#070b1a"), (7, 11, 26)),
        hex_to_rgb(cfg.get("sky_bottom", "#1f103d"), (31, 16, 61)),
    )
    far_city = make_city_layer(11, 220, 520, (16, 20, 38, 255), 70, accent)
    mid_city = make_city_layer(29, 140, 380, (10, 12, 22, 255), 165, accent)

    base_char_h = int(H * float(cfg.get("char_scale", 0.82)))
    aspect = cutout.width / max(cutout.height, 1)
    cutout_base = cutout.resize((int(base_char_h * aspect), base_char_h), Image.LANCZOS)

    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 48)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 30)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 22)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    rng = np.random.default_rng(7)
    rain_x = rng.integers(0, W, size=95)
    rain_y = rng.integers(0, H, size=95)
    rain_spd = rng.integers(24, 42, size=95)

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
        frame = sky.copy()

        far_x = -int(t * 14)
        mid_x = -int(t * 34)
        frame.alpha_composite(far_city, (far_x, 0))

        beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bx = int(W * 0.28 + math.sin(t * 1.1) * 380)
        bd.polygon([(W * 0.25, H), (bx - 90, 0), (bx + 90, 0)], fill=(200, 220, 255, 28))
        frame.alpha_composite(beam)

        frame.alpha_composite(mid_city, (mid_x, 0))

        fg_draw = ImageDraw.Draw(frame)
        fg_draw.rectangle([0, H - 85, W, H], fill=(6, 7, 13, 255))
        fg_draw.line([0, H - 85, W, H - 85], fill=(*accent, 180), width=4)

        # 2.5D Character slide-in + breathing bob + slow camera push-in
        slide = min(1.0, t / 0.75)
        ease = 1 - (1 - slide) ** 3
        bob_y = int(math.sin(t * 3.2) * 12)
        zoom = 1.0 + 0.06 * (t / DURATION)
        cw = int(cutout_base.width * zoom)
        ch = int(cutout_base.height * zoom)
        char_img = cutout_base.resize((cw, ch), Image.BILINEAR)

        cx = int(W * 0.44 - cw // 2 - (1 - ease) * 420)
        cy = int(H - ch + 30 + bob_y)
        frame.alpha_composite(char_img, (cx, cy))

        # Slanted rain
        rain_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rain_layer)
        for i in range(len(rain_x)):
            rx = int((rain_x[i] - f * 7) % W)
            ry = int((rain_y[i] + f * rain_spd[i]) % H)
            rd.line([rx, ry, rx - 8, ry + 26], fill=(190, 215, 255, 85), width=2)
        frame.alpha_composite(rain_layer)

        # Camera shake on Beat 1 stamp slam
        if 2.0 <= t <= 2.25:
            sx = int(math.sin(f * 2.5) * 14)
            sy = int(math.cos(f * 3.1) * 10)
            shaken = Image.new("RGBA", (W, H), (0, 0, 0, 255))
            shaken.paste(frame, (sx, sy))
            frame = shaken

        draw_hud(frame, t, cfg, font_lg, font_md, font_sm)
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
                "caption": f"10s Story Arcade Hybrid Test: {TOPIC}\nTap Approve or Give Feedback to tweak it.",
                "reply_markup": json.dumps(keyboard),
            },
            files={"video": vf},
            timeout=120,
        )


if __name__ == "__main__":
    try:
        cfg = get_visual_plan(TOPIC, FEEDBACK)
        accent = hex_to_rgb(cfg.get("accent_color", "#ff2a55"))
        cutout = generate_clean_cutout(cfg["character_prompt"], accent)
        render_video(cfg, cutout, "test_10s.mp4")
        send_to_telegram("test_10s.mp4")
    except Exception as e:
        send_telegram_error(str(e))
        raise