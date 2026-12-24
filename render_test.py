import json
import math
import os
import subprocess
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
        f"Create a 2.5D Story Arcade visual config JSON for a 10-second intro about: {topic}.\n"
        f"User feedback to apply (if any): {feedback or 'None'}\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"sky_top": "#070b1a", "sky_bottom": "#1f103d", "accent_color": "#ff2a55", '
        '"suit_primary": "#1c2230", "suit_secondary": "#2f394d", "cape_color": "#0d1018", '
        '"eye_color": "#ffffff", "has_cape": true, "has_ears": true, '
        '"stage_text": "STAGE 01 // ORIGIN", "stamp_text": "THREAT DETECTED", '
        '"intel_title": "SUBJECT // BATMAN", "stat_1_label": "COMBAT", "stat_1_val": 96, '
        '"stat_2_label": "STEALTH", "stat_2_val": 99, "char_scale": 1.0}'
    )
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def make_sky_gradient(top_rgb, bot_rgb) -> Image.Image:
    top = np.array(top_rgb, dtype=np.float32)
    bot = np.array(bot_rgb, dtype=np.float32)
    t = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t) + bot * t).astype(np.uint8)
    sky = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")

    # Atmospheric moon / horizon glow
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
        # Building body + 2.5D side bevel
        draw.rectangle([x, top_y, x + bw, H], fill=color, outline=(5, 7, 14, 255), width=3)
        side_col = (max(0, color[0] - 10), max(0, color[1] - 10), max(0, color[2] - 10), 255)
        draw.rectangle([x + bw - 22, top_y, x + bw, H], fill=side_col)
        # Neon roof accent on some buildings
        if rng.random() > 0.72:
            draw.rectangle([x + 8, top_y - 6, x + bw - 8, top_y], fill=(*accent, 200))
        # Lit windows
        if win_alpha > 0:
            for wy in range(top_y + 24, H - 40, 34):
                for wx in range(x + 14, x + bw - 34, 26):
                    if rng.random() > 0.62:
                        draw.rectangle([wx, wy, wx + 12, wy + 18], fill=(255, 225, 130, win_alpha))
        x += bw - 10
    return img


def draw_coded_character(frame: Image.Image, t: float, cfg: dict, cx: int, base_y: int, scale: float):
    suit1 = hex_to_rgb(cfg.get("suit_primary", "#1c2230"), (28, 34, 48))
    suit2 = hex_to_rgb(cfg.get("suit_secondary", "#2f394d"), (47, 57, 77))
    cape_col = hex_to_rgb(cfg.get("cape_color", "#0d1018"), (13, 16, 24))
    eye_col = hex_to_rgb(cfg.get("eye_color", "#ffffff"), (255, 255, 255))
    accent = hex_to_rgb(cfg.get("accent_color", "#ff2a55"), (255, 42, 85))
    has_cape = bool(cfg.get("has_cape", True))
    has_ears = bool(cfg.get("has_ears", True))

    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    s = scale
    bob = math.sin(t * 3.2) * 12 * s
    y0 = base_y + bob
    ink = (6, 7, 12, 255)
    ow = max(4, int(7 * s))

    # 1. Animated 2.5D billowing cape (behind torso)
    if has_cape:
        wave1 = math.sin(t * 5.0) * 26 * s
        wave2 = math.cos(t * 4.2) * 22 * s
        cape_pts = [
            (cx - 145 * s, y0 - 410 * s),
            (cx + 145 * s, y0 - 410 * s),
            (cx + 310 * s + wave1, y0 + 20 * s),
            (cx + 150 * s + wave2, y0 - 20 * s),
            (cx, y0 + 35 * s),
            (cx - 150 * s + wave1, y0 - 20 * s),
            (cx - 310 * s + wave2, y0 + 20 * s),
        ]
        d.polygon(cape_pts, fill=(*cape_col, 255), outline=ink)
        d.line(cape_pts + [cape_pts[0]], fill=ink, width=ow)

    # 2. Broad comic torso + 2-tone cel shading + rim light
    torso_pts = [
        (cx - 170 * s, y0 - 420 * s),
        (cx + 170 * s, y0 - 420 * s),
        (cx + 125 * s, y0 - 60 * s),
        (cx - 125 * s, y0 - 60 * s),
    ]
    d.polygon(torso_pts, fill=(*suit1, 255))
    # Right-side cel shadow
    shadow_pts = [
        (cx + 15 * s, y0 - 420 * s),
        (cx + 170 * s, y0 - 420 * s),
        (cx + 125 * s, y0 - 60 * s),
        (cx + 5 * s, y0 - 60 * s),
    ]
    d.polygon(shadow_pts, fill=(*suit2, 255))
    # Rim light edge along left shoulder
    d.line([(cx - 166 * s, y0 - 416 * s), (cx - 124 * s, y0 - 68 * s)], fill=(*accent, 220), width=max(4, int(8 * s)))
    d.line(torso_pts + [torso_pts[0]], fill=ink, width=ow)

    # Chest emblem
    emblem = [
        (cx, y0 - 330 * s),
        (cx + 68 * s, y0 - 295 * s),
        (cx, y0 - 255 * s),
        (cx - 68 * s, y0 - 295 * s),
    ]
    d.polygon(emblem, fill=(*accent, 240), outline=ink)
    d.line(emblem + [emblem[0]], fill=ink, width=max(3, int(5 * s)))

    # 3. Shoulders / Pauldrons
    for side in (-1, 1):
        sx = cx + side * 165 * s
        sy = y0 - 385 * s
        d.ellipse(
            [sx - 68 * s, sy - 58 * s, sx + 68 * s, sy + 72 * s],
            fill=(*(suit2 if side == 1 else suit1), 255),
            outline=ink,
            width=ow,
        )

    # 4. Head / Cowl
    hx, hy = cx, y0 - 525 * s
    head_box = [hx - 78 * s, hy - 95 * s, hx + 78 * s, hy + 85 * s]
    d.rounded_rectangle(head_box, radius=int(42 * s), fill=(*suit1, 255), outline=ink, width=ow)

    if has_ears:
        for side in (-1, 1):
            ear = [
                (hx + side * 68 * s, hy - 55 * s),
                (hx + side * 78 * s, hy - 165 * s),
                (hx + side * 32 * s, hy - 88 * s),
            ]
            d.polygon(ear, fill=(*suit1, 255))
            d.line(ear + [ear[0]], fill=ink, width=ow)

    # Jaw / Chin shadow
    jaw = [
        (hx - 48 * s, hy + 25 * s),
        (hx + 48 * s, hy + 25 * s),
        (hx + 34 * s, hy + 78 * s),
        (hx - 34 * s, hy + 78 * s),
    ]
    d.polygon(jaw, fill=(215, 185, 165, 255), outline=ink)
    d.line([(hx - 20 * s, hy + 54 * s), (hx + 20 * s, hy + 54 * s)], fill=ink, width=max(2, int(4 * s)))

    # 5. Glowing animated eyes
    pulse = 0.8 + 0.2 * math.sin(t * 7.0)
    glow_alpha = int(110 * pulse)
    for side in (-1, 1):
        ex = hx + side * 32 * s
        ey = hy - 14 * s
        # Eye glow halo
        d.ellipse([ex - 26 * s, ey - 16 * s, ex + 26 * s, ey + 16 * s], fill=(*eye_col, glow_alpha))
        # Sharp comic eye slit
        eye_poly = [
            (ex - side * 20 * s, ey - 8 * s),
            (ex + side * 22 * s, ey - 2 * s),
            (ex - side * 14 * s, ey + 8 * s),
        ]
        d.polygon(eye_poly, fill=(*eye_col, 255))

    frame.alpha_composite(overlay)


def draw_hud(frame: Image.Image, t: float, cfg: dict, font_lg, font_md, font_sm):
    accent = hex_to_rgb(cfg.get("accent_color", "#ff2a55"))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Top Arcade Telemetry Bar
    d.rectangle([0, 0, W, 88], fill=(8, 10, 18, 225))
    d.line([0, 88, W, 88], fill=(*accent, 255), width=4)
    d.text((38, 24), cfg.get("stage_text", "STAGE 01 // ORIGIN"), fill=(255, 255, 255, 255), font=font_md)
    d.text((W // 2 - 90, 28), f"REC 00:{t:05.2f}", fill=(*accent, 230), font=font_sm)

    # Animated Power / Threat Meter
    bar_w = 400
    fill_ratio = 0.25 + 0.75 * min(1.0, t / 3.5)
    fill_w = int((bar_w - 12) * fill_ratio)
    d.rectangle([W - bar_w - 45, 24, W - 45, 64], outline=(255, 255, 255, 220), width=3)
    d.rectangle([W - bar_w - 39, 30, W - bar_w - 39 + fill_w, 58], fill=(*accent, 255))

    # BEAT 1 (t >= 2.0s): Impact Stamp with overshoot slam
    if t >= 2.0:
        dt = t - 2.0
        scale = 1.35 - 0.35 * min(1.0, dt / 0.14)
        bw, bh = int(600 * scale), int(96 * scale)
        bx = 64 - (bw - 600) // 2
        by = 140 - (bh - 96) // 2
        d.rectangle([bx, by, bx + bw, by + bh], fill=(10, 12, 20, 225), outline=(*accent, 255), width=5)
        d.text((bx + 28, by + 20), cfg.get("stamp_text", "THREAT DETECTED"), fill=(*accent, 255), font=font_lg)

    # BEAT 2 (t >= 5.5s): Tactical INTEL / PLAYER CARD slides in from right
    if t >= 5.5:
        slide = min(1.0, (t - 5.5) / 0.35)
        ease = 1 - (1 - slide) ** 3
        card_w, card_h = 470, 310
        cx = int(W - card_w - 55 + (1 - ease) * 560)
        cy = 150
        d.rectangle([cx, cy, cx + card_w, cy + card_h], fill=(8, 11, 20, 225), outline=(*accent, 255), width=3)
        d.rectangle([cx, cy, cx + card_w, cy + 48], fill=(*accent, 230))
        d.text((cx + 18, cy + 10), cfg.get("intel_title", f"SUBJECT // {TOPIC.upper()}"), fill=(10, 10, 15, 255), font=font_sm)

        # Stat bars
        for idx, (lbl_k, val_k) in enumerate([("stat_1_label", "stat_1_val"), ("stat_2_label", "stat_2_val")]):
            sy = cy + 72 + idx * 74
            lbl = str(cfg.get(lbl_k, "POWER"))
            val = min(100, max(10, int(cfg.get(val_k, 90))))
            anim_val = int(val * min(1.0, (t - 5.7) / 0.6)) if t > 5.7 else 0
            d.text((cx + 20, sy), f"{lbl}: {anim_val}%", fill=(240, 245, 255, 255), font=font_sm)
            d.rectangle([cx + 20, sy + 32, cx + card_w - 20, sy + 52], outline=(255, 255, 255, 160), width=2)
            bar_len = int((card_w - 46) * (anim_val / 100.0))
            d.rectangle([cx + 23, sy + 35, cx + 23 + bar_len, sy + 49], fill=(*accent, 255))

        # Mini rotating sonar radar
        rx, ry, rr = cx + card_w - 64, cy + card_h - 46, 30
        d.ellipse([rx - rr, ry - rr, rx + rr, ry + rr], outline=(0, 255, 140, 200), width=2)
        ang = t * 4.5
        d.line([rx, ry, rx + math.cos(ang) * rr, ry + math.sin(ang) * rr], fill=(0, 255, 140, 255), width=3)

    # Subtle CRT scanlines
    for sy in range(0, H, 6):
        d.line([0, sy, W, sy], fill=(0, 0, 0, 32), width=1)

    frame.alpha_composite(overlay)


def render_video(cfg: dict, out_path: str):
    accent = hex_to_rgb(cfg.get("accent_color", "#ff2a55"))
    sky = make_sky_gradient(
        hex_to_rgb(cfg.get("sky_top", "#070b1a"), (7, 11, 26)),
        hex_to_rgb(cfg.get("sky_bottom", "#1f103d"), (31, 16, 61)),
    )
    far_city = make_city_layer(11, 220, 520, (16, 20, 38, 255), 70, accent)
    mid_city = make_city_layer(29, 140, 380, (10, 12, 22, 255), 165, accent)

    try:
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 48)
        font_md = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 30)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 22)
    except Exception:
        font_lg = font_md = font_sm = ImageFont.load_default()

    # Pre-seed rain streaks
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

    base_scale = float(cfg.get("char_scale", 1.0))

    for f in range(TOTAL_FRAMES):
        t = f / FPS
        frame = sky.copy()

        # 2.5D Parallax offsets + slow camera push-in
        far_x = -int(t * 14)
        mid_x = -int(t * 34)
        frame.alpha_composite(far_city, (far_x, 0))

        # Sweeping searchlight beam between far and mid city
        beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bx = int(W * 0.28 + math.sin(t * 1.1) * 380)
        bd.polygon([(W * 0.25, H), (bx - 90, 0), (bx + 90, 0)], fill=(200, 220, 255, 28))
        frame.alpha_composite(beam)

        frame.alpha_composite(mid_city, (mid_x, 0))

        # Foreground rooftop ledge (fast parallax)
        fg_draw = ImageDraw.Draw(frame)
        fg_draw.rectangle([0, H - 95, W, H], fill=(6, 7, 13, 255))
        fg_draw.line([0, H - 95, W, H - 95], fill=(*accent, 180), width=4)

        # Coded 2.5D Character (slides in + slight 2.5D zoom-in over 10s)
        slide = min(1.0, t / 0.75)
        ease = 1 - (1 - slide) ** 3
        cam_zoom = 1.0 + 0.08 * (t / DURATION)
        char_x = int(W * 0.44 - (1 - ease) * 420)
        char_y = H - 30
        draw_coded_character(frame, t, cfg, char_x, char_y, base_scale * cam_zoom)

        # Slanted rain particles
        rain_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rain_layer)
        for i in range(len(rain_x)):
            rx = int((rain_x[i] - f * 7) % W)
            ry = int((rain_y[i] + f * rain_spd[i]) % H)
            rd.line([rx, ry, rx - 8, ry + 26], fill=(190, 215, 255, 85), width=2)
        frame.alpha_composite(rain_layer)

        # Camera shake on Beat 1 stamp slam (t = 2.0 to 2.25s)
        if 2.0 <= t <= 2.25:
            sx = int(math.sin(f * 2.5) * 14)
            sy = int(math.cos(f * 3.1) * 10)
            shaken = Image.new("RGBA", (W, H), (0, 0, 0, 255))
            shaken.paste(frame, (sx, sy))
            frame = shaken

        # Arcade HUD on top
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
                "caption": f"10s 2.5D Coded Visual Test: {TOPIC}\nTap Approve or Give Feedback to tweak it.",
                "reply_markup": json.dumps(keyboard),
            },
            files={"video": vf},
            timeout=120,
        )


if __name__ == "__main__":
    try:
        cfg = get_visual_plan(TOPIC, FEEDBACK)
        render_video(cfg, "test_10s.mp4")
        send_to_telegram("test_10s.mp4")
    except Exception as e:
        send_telegram_error(str(e))
        raise