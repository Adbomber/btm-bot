import json
import math
import os
import subprocess
import numpy as np
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFilter, ImageFont

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
TOPIC = os.environ["TOPIC"]
FEEDBACK = os.environ.get("FEEDBACK", "").strip()
MODE = os.environ.get("MODE", "storyboard").strip().lower()

client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"})

W, H, FPS, DURATION = 1920, 1080, 30, 10
TOTAL_FRAMES = FPS * DURATION
INK = (10, 12, 18, 255)


def send_telegram_error(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": f"Render error: {msg}"}, timeout=20)


def hex_to_rgb(h: str, default=(245, 197, 66)) -> tuple[int, int, int]:
    try:
        h = str(h).strip().lstrip("#")
        if len(h) == 6:
            return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))
    except Exception:
        pass
    return default


def ease_out_cubic(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return 1.0 - (1.0 - x) ** 3


def ease_out_back(x: float) -> float:
    x = max(0.0, min(1.0, x))
    c1 = 1.70158
    c3 = c1 + 1.0
    return 1.0 + c3 * ((x - 1.0) ** 3) + c1 * ((x - 1.0) ** 2)


def get_episode_plan(topic: str, feedback: str) -> dict:
    prompt = (
        f"Create a 100% canon-accurate Story Arcade 2D episode visual plan JSON for: {topic}.\n"
        f"Apply ALL user feedback carefully (including specific panel tweaks): {feedback or 'None'}\n"
        "CRITICAL: Put the villain in their OWN canon-accurate location (bg_villain), NEVER in the hero's secret base.\n"
        "Return ONLY valid JSON with this exact structure:\n"
        "{\n"
        '  "episode_title": "BATMAN",\n'
        '  "accent_color": "#f5c542",\n'
        '  "hero": {\n'
        '    "name": "BATMAN", "role": "PLAYER 1", "suit_primary": "#3a4558", "suit_secondary": "#1a202e",\n'
        '    "skin_color": "#e4bca0", "eye_color": "#ffffff", "belt_color": "#f2be35", "hair_color": "#111111",\n'
        '    "has_cape": true, "has_ears": true, "has_mask_jaw": true, "has_full_mask": false,\n'
        '    "has_teeth": false, "has_hair": false, "has_glasses": false, "has_gauntlet_fins": true,\n'
        '    "is_ally": false, "is_villain": false, "pose": "hero_batarang", "emblem_type": "bat"\n'
        "  },\n"
        '  "villain": {\n'
        '    "name": "THE JOKER", "role": "BOSS THREAT", "suit_primary": "#6b2ea0", "suit_secondary": "#3b175c",\n'
        '    "skin_color": "#f2f4f2", "eye_color": "#d8ff3b", "belt_color": "#ff8826", "hair_color": "#28d652",\n'
        '    "has_cape": false, "has_ears": false, "has_mask_jaw": false, "has_full_mask": false,\n'
        '    "has_teeth": true, "has_hair": true, "has_glasses": false, "has_gauntlet_fins": false,\n'
        '    "is_ally": false, "is_villain": true, "pose": "villain_card", "emblem_type": "none"\n'
        "  },\n"
        '  "side_char": {\n'
        '    "name": "COMM. GORDON", "role": "ALLY // NPC", "suit_primary": "#a68964", "suit_secondary": "#6e583d",\n'
        '    "skin_color": "#e6bca0", "eye_color": "#ffffff", "belt_color": "#453322", "hair_color": "#d0ccc2",\n'
        '    "has_cape": false, "has_ears": false, "has_mask_jaw": false, "has_full_mask": false,\n'
        '    "has_teeth": false, "has_hair": true, "has_glasses": true, "has_gauntlet_fins": false,\n'
        '    "is_ally": true, "is_villain": false, "pose": "ally_flashlight", "emblem_type": "none"\n'
        "  },\n"
        '  "bg_1": {"name": "GOTHAM ROOFTOPS", "type": "city", "sky_top": "#121036", "sky_bottom": "#3b235a", "accent": "#f5c542"},\n'
        '  "bg_2": {"name": "THE BATCAVE", "type": "cave", "sky_top": "#0b1120", "sky_bottom": "#192d4a", "accent": "#38d4ff"},\n'
        '  "bg_villain": {"name": "ACE CHEMICALS", "type": "warehouse", "sky_top": "#140b24", "sky_bottom": "#2a143d", "accent": "#39ff6a"},\n'
        '  "hud": {\n'
        '    "location": "GOTHAM • NIGHT", "stage_badge": "STAGE • GOTHAM", "status_text": "WATCHING",\n'
        '    "card_type": "VIGILANTE", "card_origin": "CRIME ALLEY", "card_alias": "BRUCE WAYNE",\n'
        '    "meter_label": "FEAR", "stamp_text": "HERO?"\n'
        "  }\n"
        "}\n"
        "For bg_1.type, bg_2.type, and bg_villain.type, pick ONLY from: city, alley, cave, warehouse, lab, ocean.\n"
        "For emblem_type, pick ONLY from: bat, spider, bolt, shield, none."
    )
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def load_fonts():
    bold = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    mono = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    try:
        return {
            "hero": ImageFont.truetype(bold, 140),
            "xl": ImageFont.truetype(mono, 54),
            "lg": ImageFont.truetype(mono, 38),
            "md": ImageFont.truetype(mono, 28),
            "sm": ImageFont.truetype(mono, 22),
            "xs": ImageFont.truetype(mono, 16),
        }
    except Exception:
        d = ImageFont.load_default()
        return {"hero": d, "xl": d, "lg": d, "md": d, "sm": d, "xs": d}


def make_vignette() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W]
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    dist = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((dist - 0.56) / 0.85, 0.0, 1.0) ** 1.5 * 165
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[:, :, 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def add_rain_and_mist(img: Image.Image, seed: int = 7, frame_idx: int = 0):
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for my, ma in [(H - 220, 22), (H - 160, 32), (H - 100, 42)]:
        d.ellipse([-200, my, W + 200, my + 240], fill=(145, 175, 225, ma))
    rng = np.random.default_rng(seed)
    rx_arr = rng.integers(0, W, size=95)
    ry_arr = rng.integers(0, H, size=95)
    spd_arr = rng.integers(32, 52, size=95)
    for i in range(len(rx_arr)):
        rx = int((rx_arr[i] - frame_idx * 9) % W)
        ry = int((ry_arr[i] + frame_idx * spd_arr[i]) % H)
        d.line([rx, ry, rx - 10, ry + 32], fill=(200, 225, 255, 82), width=2)
    img.alpha_composite(overlay)


def build_scene_background(
    bg_cfg: dict,
    parallax_px: int = 0,
    blur: bool = False,
    police_lights: bool = False,
    t: float = 0.0,
) -> Image.Image:
    btype = str(bg_cfg.get("type", "city")).lower()
    top = np.array(hex_to_rgb(bg_cfg.get("sky_top", "#121036"), (18, 16, 54)), dtype=np.float32)
    bot = np.array(hex_to_rgb(bg_cfg.get("sky_bottom", "#3b235a"), (59, 35, 90)), dtype=np.float32)
    accent = hex_to_rgb(bg_cfg.get("accent", "#f5c542"))
    warm = (255, 148, 56)

    t_arr = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t_arr) + bot * t_arr).astype(np.uint8)
    img = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")
    d = ImageDraw.Draw(img)

    if btype == "warehouse":
        for by in range(80, H - 170, 56):
            d.line([(0, by), (W, by)], fill=(12, 8, 18, 120), width=3)
        d.rectangle([0, 0, W, 95], fill=(20, 16, 28, 255), outline=INK, width=5)
        for gx in range(140, W, 320):
            d.line([(gx, 0), (gx - 90, 95)], fill=(38, 32, 52, 255), width=8)
            d.line([(gx, 0), (gx + 90, 95)], fill=(38, 32, 52, 255), width=8)

        lights = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lights)
        flicker = 1.0 if (math.sin(t * 24) > -0.75) else 0.55
        for lx in (380, 960, 1540):
            d.line([(lx, 95), (lx, 175)], fill=INK, width=6)
            d.polygon([(lx - 45, 205), (lx + 45, 205), (lx + 20, 170), (lx - 20, 170)], fill=(35, 38, 48, 255), outline=INK)
            ld.polygon([(lx - 35, 205), (lx + 35, 205), (lx + 240, H - 160), (lx - 240, H - 160)], fill=(*accent, int(34 * flicker)))
        img.alpha_composite(lights)

        for vx1, vx2 in [(160, 460), (1460, 1760)]:
            d.rectangle([vx1, 460, vx2, H - 165], fill=(28, 34, 46, 255), outline=INK, width=6)
            d.ellipse([vx1 - 8, 435, vx2 + 8, 490], fill=(*accent, 235), outline=INK, width=5)
            # Animated rising toxic bubbles
            for i, (bx_off, br) in enumerate([(65, 16), (145, 22), (225, 13), (110, 11)]):
                rise = ((t * (75 + i * 22) + i * 45) % 165)
                bx = vx1 + bx_off + math.sin(t * 4 + i) * 12
                by = 445 - rise
                alpha_b = int(200 * (1.0 - rise / 165.0))
                d.ellipse([bx - br, by - br, bx + br, by + br], fill=(*accent, alpha_b), outline=(220, 255, 220, alpha_b), width=2)
            d.rectangle([vx1 + 35, 560, vx2 - 35, 620], fill=(245, 200, 42, 255), outline=INK, width=4)
            d.polygon([(vx1 + 150, 568), (vx1 + 178, 612), (vx1 + 122, 612)], fill=INK)

        d.rectangle([520, H - 310, 680, H - 165], fill=(64, 46, 36, 255), outline=INK, width=5)
        d.line([(520, H - 310), (680, H - 165)], fill=INK, width=4)
        d.rectangle([1260, H - 290, 1400, H - 165], fill=(54, 38, 68, 255), outline=INK, width=5)

        d.rectangle([0, H - 165, W, H], fill=(20, 20, 28, 255), outline=INK, width=5)
        d.rectangle([0, H - 165, W, H - 140], fill=(242, 196, 42, 255), outline=INK, width=4)
        for hx in range(-40, W + 40, 80):
            d.polygon([(hx, H - 165), (hx + 34, H - 165), (hx + 14, H - 140), (hx - 20, H - 140)], fill=INK)

    elif btype == "cave":
        rng = np.random.default_rng(19)
        for i in range(-60, W + 120, 95):
            sh = int(rng.integers(110, 280))
            d.polygon([(i - 45, 0), (i + 65, 0), (i + 10, sh)], fill=(18, 24, 38, 255), outline=INK)
            d.polygon([(i + 10, 0), (i + 65, 0), (i + 10, sh)], fill=(28, 38, 58, 255))

        d.polygon([(0, 0), (300, 0), (235, 420), (275, H), (0, H)], fill=(14, 18, 30, 255), outline=INK)
        d.polygon([(W, 0), (W - 300, 0), (W - 235, 420), (W - 275, H), (W, H)], fill=(14, 18, 30, 255), outline=INK)
        d.arc([240, -60, 820, 240], 15, 165, fill=(10, 12, 18, 255), width=6)
        d.arc([1050, -40, 1680, 220], 15, 165, fill=(10, 12, 18, 255), width=6)

        lights = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lights)
        ld.polygon([(340, 0), (410, 0), (540, H - 160), (210, H - 160)], fill=(*accent, 34))
        ld.polygon([(920, 0), (1000, 0), (1240, H - 160), (680, H - 160)], fill=(*accent, 28))
        ld.polygon([(1480, 0), (1560, 0), (1780, H - 160), (1260, H - 160)], fill=(*warm, 32))
        img.alpha_composite(lights)

        cx1, cy1, cx2, cy2 = 250, 290, 465, H - 190
        d.rectangle([cx1, cy1, cx2, cy2], fill=(24, 54, 82, 210), outline=(*accent, 255), width=6)
        d.rectangle([cx1 - 14, cy1 - 28, cx2 + 14, cy1], fill=(32, 40, 56, 255), outline=INK, width=4)
        d.rectangle([cx1 - 14, cy2, cx2 + 14, cy2 + 30], fill=(32, 40, 56, 255), outline=INK, width=4)
        scx = (cx1 + cx2) // 2
        d.ellipse([scx - 75, cy1 + 40, scx + 75, cy1 + 290], fill=(*accent, 55))
        d.rounded_rectangle([scx - 28, cy1 + 60, scx + 28, cy1 + 122], radius=16, fill=(22, 28, 40, 255), outline=INK, width=3)
        d.polygon([(scx - 24, cy1 + 70), (scx - 26, cy1 + 36), (scx - 10, cy1 + 62)], fill=(22, 28, 40, 255))
        d.polygon([(scx + 24, cy1 + 70), (scx + 26, cy1 + 36), (scx + 10, cy1 + 62)], fill=(22, 28, 40, 255))
        d.polygon([(scx - 54, cy1 + 126), (scx + 54, cy1 + 126), (scx + 40, cy1 + 290), (scx - 40, cy1 + 290)], fill=(38, 46, 62, 255), outline=INK)
        d.rectangle([scx - 42, cy1 + 250, scx + 42, cy1 + 268], fill=(242, 190, 53, 255), outline=INK, width=2)
        d.line([(cx1 + 14, cy1 + 18), (cx1 + 14, cy1 + 95)], fill=(220, 245, 255, 85), width=4)

        mx1, my1, mx2, my2 = 540, 220, 1220, 620
        d.rounded_rectangle([mx1, my1, mx2, my2], radius=14, fill=(12, 28, 48, 255), outline=(*accent, 255), width=6)
        for gx in range(mx1 + 40, mx2, 60):
            d.line([(gx, my1 + 12), (gx, my2 - 12)], fill=(*accent, 52), width=2)
        for gy in range(my1 + 40, my2, 60):
            d.line([(mx1 + 12, gy), (mx2 - 12, gy)], fill=(*accent, 52), width=2)
        rcx, rcy = (mx1 + mx2) // 2, (my1 + my2) // 2
        for rr in (70, 130, 180):
            d.ellipse([rcx - rr, rcy - rr, rcx + rr, rcy + rr], outline=(*accent, 155), width=3)
        d.ellipse([rcx + 55, rcy - 65, rcx + 85, rcy - 35], fill=(255, 65, 65, 255), outline=(255, 230, 230, 255), width=3)

        rx1, ry1, rx2, ry2 = 1255, 260, 1630, 520
        d.rounded_rectangle([rx1, ry1, rx2, ry2], radius=12, fill=(14, 28, 44, 255), outline=(*warm, 240), width=5)
        for i, bx in enumerate(range(rx1 + 28, rx2 - 28, 26)):
            bh = int(35 + abs(math.sin(i * 0.9 + t * 3)) * 125)
            col = warm if i % 3 == 0 else accent
            d.rectangle([bx, ry2 - 32 - bh, bx + 16, ry2 - 32], fill=(*col, 210))

        d.ellipse([1260, H - 220, 1760, H - 155], fill=(22, 32, 48, 255), outline=(*warm, 230), width=5)
        car = [
            (1310, H - 205), (1330, H - 275), (1385, H - 235), (1465, H - 268),
            (1585, H - 262), (1685, H - 225), (1715, H - 195), (1310, H - 195),
        ]
        d.polygon(car, fill=(24, 30, 42, 255), outline=INK)
        d.line(car + [car[0]], fill=(*accent, 200), width=4)
        d.polygon([(1475, H - 258), (1570, H - 256), (1595, H - 228), (1460, H - 228)], fill=(*accent, 210))
        for wx in (1395, 1625):
            d.ellipse([wx - 34, H - 228, wx + 34, H - 160], fill=(12, 14, 20, 255), outline=INK, width=5)
            d.ellipse([wx - 16, H - 210, wx + 16, H - 178], fill=(65, 75, 95, 255), outline=(*accent, 200), width=3)
        d.ellipse([1688, H - 216, 1715, H - 200], fill=(255, 230, 110, 255))
        d.ellipse([1312, H - 216, 1335, H - 200], fill=(255, 65, 65, 255))

        d.polygon([(520, 635), (1240, 635), (1280, 770), (480, 770)], fill=(22, 28, 42, 255), outline=INK)
        d.line([(520, 635), (1240, 635)], fill=(*accent, 220), width=4)
        for i, kx in enumerate(range(560, 1180, 48)):
            col = warm if i % 4 == 0 else accent
            d.rectangle([kx, 665, kx + 28, 690], fill=(*col, 175))

        d.rectangle([0, H - 165, W, H], fill=(18, 24, 36, 255), outline=INK, width=5)
        d.line([0, H - 165, W, H - 165], fill=(*warm, 235), width=5)
        for rx in range(0, W, 120):
            d.line([(rx, H - 165), (rx - 45, H)], fill=(8, 10, 16, 255), width=4)

    elif btype == "alley":
        d.polygon([(0, 0), (540, 150), (540, H - 190), (0, H)], fill=(38, 24, 36, 255), outline=INK)
        d.polygon([(W, 0), (W - 540, 150), (W - 540, H - 190), (W, H)], fill=(28, 20, 32, 255), outline=INK)
        for by in range(180, H - 220, 95):
            d.line([(0, by), (540, by + 35)], fill=(14, 10, 16, 180), width=4)
            d.line([(W, by), (W - 540, by + 35)], fill=(14, 10, 16, 180), width=4)
        lx, ly = 490, 220
        cone = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        cd = ImageDraw.Draw(cone)
        cd.polygon([(lx - 20, ly), (lx + 20, ly), (lx + 240, H - 140), (lx - 180, H - 140)], fill=(*accent, 52))
        for r, a in [(160, 55), (80, 105), (32, 240)]:
            cd.ellipse([lx - r, ly - r, lx + r, ly + r], fill=(*accent, a))
        img.alpha_composite(cone)
        d.rectangle([lx - 10, ly, lx + 10, H - 160], fill=(14, 16, 22, 255), outline=INK)
        d.polygon([(1420, H - 300), (1760, H - 270), (1760, H - 130), (1420, H - 170)], fill=(28, 62, 48, 255), outline=INK)
        d.rectangle([0, H - 190, W, H], fill=(14, 16, 26, 255), outline=INK, width=4)
        for rx in range(280, W - 280, 180):
            d.rectangle([rx, H - 105, rx + 110, H - 92], fill=(*accent, 130))

    elif btype == "lab":
        for x in range(0, W, 160):
            d.line([x, 0, x, H], fill=(255, 255, 255, 28), width=2)
        for tx in (320, 740, 1180, 1580):
            d.rectangle([tx - 80, 180, tx + 80, H - 200], fill=(*accent, 68), outline=(*accent, 245), width=5)
            d.rectangle([tx - 95, 140, tx + 95, 185], fill=(28, 34, 48, 255), outline=INK, width=4)
            d.rectangle([tx - 95, H - 205, tx + 95, H - 160], fill=(28, 34, 48, 255), outline=INK, width=4)
        d.rectangle([0, H - 165, W, H], fill=(18, 24, 36, 255), outline=INK, width=5)

    elif btype == "ocean":
        d.ellipse([W * 0.72 - 80, 140, W * 0.72 + 80, 300], fill=(240, 246, 255, 230))
        d.rectangle([0, int(H * 0.52), W, H], fill=(12, 32, 68, 255))
        for wy in range(int(H * 0.54), H, 42):
            for wx in range(-60, W + 60, 190):
                off = (wy * 3 + parallax_px) % 190
                d.arc([wx - off, wy, wx - off + 170, wy + 34], 180, 360, fill=(*accent, 145), width=4)

    else:
        # VIBRANT GOTHAM ROOFTOPS (supports animated Bat-Signal sweep & parallax!)
        clouds = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        cd = ImageDraw.Draw(clouds)
        c_shift = int(t * 14)
        for cx, cy, rw, rh in [(320, 220, 260, 75), (980, 180, 340, 85), (1540, 270, 280, 75)]:
            cd.ellipse([cx - rw - c_shift, cy - rh, cx + rw - c_shift, cy + rh], fill=(95, 72, 138, 65))
        mx, my = int(W * 0.79), int(H * 0.21)
        for r, a in [(220, 22), (145, 45), (95, 85), (62, 245)]:
            cd.ellipse([mx - r, my - r, mx + r, my + r], fill=(235, 242, 255, a))
        img.alpha_composite(clouds)

        # Sweeping Bat-Signal Spotlight
        sig = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        sd = ImageDraw.Draw(sig)
        sx = int(620 + math.sin(t * 1.4) * 140)
        sy = int(220 + math.cos(t * 1.1) * 35)
        sd.polygon([(380 - parallax_px // 2, H - 140), (sx - 120, sy + 20), (sx + 120, sy - 20)], fill=(*accent, 42))
        sd.ellipse([sx - 120, sy - 78, sx + 120, sy + 78], fill=(*accent, 125))
        sd.polygon([
            (sx, sy - 22), (sx + 18, sy - 8), (sx + 62, sy - 24), (sx + 44, sy + 8),
            (sx + 18, sy + 6), (sx, sy + 26), (sx - 18, sy + 6), (sx - 44, sy + 8),
            (sx - 62, sy - 24), (sx - 18, sy - 8),
        ], fill=(16, 18, 30, 215))
        img.alpha_composite(sig)

        neon_palette = [(255, 72, 118), (56, 220, 255), (255, 176, 56)]
        for seed, min_h, max_h, col, win_a, shift in [
            (12, 300, 570, (34, 30, 62, 255), 85, parallax_px // 2),
            (33, 180, 410, (20, 22, 40, 255), 175, parallax_px),
        ]:
            rng = np.random.default_rng(seed)
            x = -shift
            b_idx = 0
            while x < W + 240:
                bw = int(rng.integers(95, 195))
                bh = int(rng.integers(min_h, max_h))
                ty = H - bh
                d.rectangle([x, ty, x + bw, H], fill=col, outline=INK, width=4)
                if rng.random() > 0.62:
                    ax = x + bw // 2
                    d.polygon([(ax - 18, ty), (ax + 18, ty), (ax, ty - 65)], fill=col, outline=INK)
                if seed == 33 and b_idx % 3 == 1:
                    nc = neon_palette[b_idx % len(neon_palette)]
                    pulse = 255 if math.sin(t * 7 + b_idx) > -0.6 else 130
                    d.rectangle([x + 14, ty - 38, x + bw - 14, ty - 6], fill=(16, 18, 28, 255), outline=(*nc, pulse), width=4)
                    d.rectangle([x + 24, ty - 28, x + bw - 24, ty - 16], fill=(*nc, int(pulse * 0.85)))
                for wy in range(ty + 28, H - 180, 38):
                    for wx in range(x + 18, x + bw - 30, 30):
                        if rng.random() > 0.56:
                            wcol = accent if rng.random() > 0.25 else (95, 220, 255)
                            d.rectangle([wx, wy, wx + 13, wy + 19], fill=(*wcol, win_a))
                x += bw - 8
                b_idx += 1

        # Foreground Rooftop Props (fast parallax)
        fg_s = int(parallax_px * 1.45)
        wtx, wty = 190 - fg_s, H - 430
        for leg_x in (wtx - 58, wtx, wtx + 58):
            d.line([(leg_x, wty + 115), (leg_x + (leg_x - wtx) * 0.25, H - 150)], fill=(22, 24, 34, 255), width=10)
        d.line([(wtx - 60, wty + 175), (wtx + 60, wty + 225)], fill=(22, 24, 34, 255), width=6)
        d.line([(wtx + 60, wty + 175), (wtx - 60, wty + 225)], fill=(22, 24, 34, 255), width=6)
        d.rectangle([wtx - 78, wty, wtx + 78, wty + 125], fill=(54, 42, 48, 255), outline=INK, width=5)
        d.polygon([(wtx - 88, wty), (wtx + 88, wty), (wtx, wty - 62)], fill=(38, 30, 38, 255), outline=INK)
        for band_y in (wty + 36, wty + 84):
            d.line([(wtx - 78, band_y), (wtx + 78, band_y)], fill=INK, width=5)

        acx = 1560 - fg_s
        d.rectangle([acx, H - 255, acx + 230, H - 150], fill=(36, 42, 56, 255), outline=INK, width=5)
        for vy in range(H - 235, H - 165, 16):
            d.line([(acx + 25, vy), (acx + 205, vy)], fill=INK, width=4)

        d.rectangle([0, H - 155, W, H], fill=(24, 26, 38, 255), outline=INK, width=6)
        d.rectangle([0, H - 168, W, H - 142], fill=(42, 46, 66, 255), outline=INK, width=5)
        d.line([(0, H - 166), (W, H - 166)], fill=(185, 205, 245, 150), width=3)

    if police_lights:
        pl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        pd = ImageDraw.Draw(pl)
        pd.ellipse([120, H - 460, 620, H + 40], fill=(40, 120, 255, 85))
        pd.ellipse([W - 620, H - 460, W - 120, H + 40], fill=(255, 45, 65, 85))
        img.alpha_composite(pl.filter(ImageFilter.GaussianBlur(radius=30)))

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=6))
    return img


def draw_thick_limb(d: ImageDraw.Draw, p1, p2, w1: float, w2: float, fill_rgb: tuple, shade_rgb: tuple, ow: int):
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    r1, r2 = w1 / 2, w2 / 2
    or1, or2 = r1 + ow, r2 + ow

    d.ellipse([x1 - or1, y1 - or1, x1 + or1, y1 + or1], fill=INK)
    d.ellipse([x2 - or2, y2 - or2, x2 + or2, y2 + or2], fill=INK)
    d.polygon([
        (x1 + nx * or1, y1 + ny * or1), (x2 + nx * or2, y2 + ny * or2),
        (x2 - nx * or2, y2 - ny * or2), (x1 - nx * or1, y1 - ny * or1),
    ], fill=INK)

    d.ellipse([x1 - r1, y1 - r1, x1 + r1, y1 + r1], fill=(*fill_rgb, 255))
    d.ellipse([x2 - r2, y2 - r2, x2 + r2, y2 + r2], fill=(*fill_rgb, 255))
    d.polygon([
        (x1 + nx * r1, y1 + ny * r1), (x2 + nx * r2, y2 + ny * r2),
        (x2 - nx * r2, y2 - ny * r2), (x1 - nx * r1, y1 - ny * r1),
    ], fill=(*fill_rgb, 255))

    d.polygon([
        (x1 + nx * (r1 * 0.15), y1 + ny * (r1 * 0.15)), (x2 + nx * (r2 * 0.15), y2 + ny * (r2 * 0.15)),
        (x2 - nx * r2, y2 - ny * r2), (x1 - nx * r1, y1 - ny * r1),
    ], fill=(*shade_rgb, 145))


def draw_spinning_batarang(frame: Image.Image, bx: float, by: float, angle_deg: float, scale: float = 1.0):
    sz = int(150 * scale)
    tmp = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    td = ImageDraw.Draw(tmp)
    c = sz / 2
    s = scale
    bat = [
        (c - 54 * s, c - 24 * s), (c - 14 * s, c - 6 * s), (c, c - 20 * s),
        (c + 14 * s, c - 6 * s), (c + 54 * s, c - 24 * s), (c + 28 * s, c + 14 * s),
        (c, c + 6 * s), (c - 28 * s, c + 14 * s),
    ]
    # Yellow motion ring blur
    td.ellipse([c - 58 * s, c - 58 * s, c + 58 * s, c + 58 * s], outline=(245, 200, 58, 120), width=max(3, int(6 * s)))
    td.polygon(bat, fill=(245, 200, 58, 255), outline=INK)
    td.line(bat + [bat[0]], fill=INK, width=max(3, int(5 * s)))
    rot = tmp.rotate(angle_deg, resample=Image.BICUBIC)
    frame.alpha_composite(rot, (int(bx - sz / 2), int(by - sz / 2)))


def draw_puppet(
    frame: Image.Image,
    char_cfg: dict,
    accent_rgb: tuple,
    t: float,
    cx: float,
    cy: float,
    scale: float,
    mode: str = "hero",
    flash: float = 0.0,
    anim_state: str = "idle",
):
    """Articulated Story Arcade puppet with real action states: drop_throw, villain_laugh, card_live."""
    suit1 = hex_to_rgb(char_cfg.get("suit_primary", "#3a4558"), (58, 69, 88))
    suit2 = hex_to_rgb(char_cfg.get("suit_secondary", "#1a202e"), (26, 32, 46))
    skin = hex_to_rgb(char_cfg.get("skin_color", "#e4bca0"), (228, 188, 160))
    eye_col = hex_to_rgb(char_cfg.get("eye_color", "#ffffff"), (255, 255, 255))
    belt = hex_to_rgb(char_cfg.get("belt_color", "#f2be35"), (242, 190, 53))
    hair_col = hex_to_rgb(char_cfg.get("hair_color", "#1a1a1a"), (26, 26, 26))

    has_cape = bool(char_cfg.get("has_cape", False))
    has_ears = bool(char_cfg.get("has_ears", False))
    has_mask_jaw = bool(char_cfg.get("has_mask_jaw", False))
    has_full_mask = bool(char_cfg.get("has_full_mask", False))
    has_teeth = bool(char_cfg.get("has_teeth", False))
    has_hair = bool(char_cfg.get("has_hair", False))
    has_glasses = bool(char_cfg.get("has_glasses", False))
    has_fins = bool(char_cfg.get("has_gauntlet_fins", False))
    is_ally = bool(char_cfg.get("is_ally", False))
    is_villain = bool(char_cfg.get("is_villain", False))
    pose = str(char_cfg.get("pose", "idle")).lower()
    emblem_type = str(char_cfg.get("emblem_type", "bat")).lower()

    s = scale
    ow = max(4, int(6 * s))

    # Dynamic body motion per animation state
    laugh_phase = math.sin(t * 18.0) if anim_state == "villain_laugh" else 0.0
    breath = math.sin(t * 3.8) * 10 * s + abs(laugh_phase) * 10 * s
    px = cx + math.sin(t * 2.1) * 7 * s + (math.sin(t * 9.0) * 8 * s if anim_state == "villain_laugh" else 0)
    py = cy + breath

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    # 1. Dynamic Whipping Cape
    if has_cape:
        flare = 65 * s if (pose == "hero_batarang" or anim_state == "drop_throw") else 0
        w1 = math.sin(t * 7.5) * 42 * s
        w2 = math.cos(t * 6.2) * 34 * s
        cape = [
            (px - 115 * s, py - 242 * s), (px + 115 * s, py - 242 * s),
            (px + 255 * s + flare + w1, py + 185 * s), (px + 135 * s + w2, py + 158 * s),
            (px, py + 185 * s), (px - 135 * s + w1, py + 158 * s), (px - 255 * s - flare + w2, py + 185 * s),
        ]
        d.polygon(cape, fill=(*suit2, 255))
        d.line(cape + [cape[0]], fill=INK, width=ow)

    # 2. Legs
    if mode == "hero":
        for side in (-1, 1):
            hip = (px + side * 48 * s, py + 25 * s)
            knee = (px + side * 62 * s, py + 140 * s)
            foot = (px + side * 68 * s, py + 250 * s)
            draw_thick_limb(d, hip, knee, 56 * s, 44 * s, suit1, suit2, ow)
            draw_thick_limb(d, knee, foot, 44 * s, 40 * s, suit2, (8, 10, 15), ow)

    # 3. Torso
    torso = [(px - 114 * s, py - 236 * s), (px + 114 * s, py - 236 * s), (px + 90 * s, py + 34 * s), (px - 90 * s, py + 34 * s)]
    d.polygon(torso, fill=(*suit1, 255))
    d.polygon([(px + 16 * s, py - 236 * s), (px + 114 * s, py - 236 * s), (px + 90 * s, py + 34 * s), (px + 10 * s, py + 34 * s)], fill=(*suit2, 155))
    d.line([(px - 108 * s, py - 230 * s), (px - 84 * s, py + 28 * s)], fill=(225, 240, 255, int(195 + 60 * flash)), width=max(3, int(6 * s)))
    d.line(torso + [torso[0]], fill=INK, width=ow)

    if has_cape or has_mask_jaw or has_full_mask:
        if has_cape:
            mantle = [(px - 118 * s, py - 236 * s), (px + 118 * s, py - 236 * s), (px + 94 * s, py - 188 * s), (px, py - 204 * s), (px - 94 * s, py - 188 * s)]
            d.polygon(mantle, fill=(*suit2, 255))
            d.line(mantle + [mantle[0]], fill=INK, width=ow)
        d.line([(px - 80 * s, py - 122 * s), (px, py - 108 * s), (px + 80 * s, py - 122 * s)], fill=INK, width=max(2, int(4 * s)))
        if emblem_type == "bat":
            ey = py - 156 * s
            d.ellipse([px - 56 * s, ey - 26 * s, px + 56 * s, ey + 26 * s], fill=(*belt, 255), outline=INK, width=max(2, int(4 * s)))
            bat_logo = [
                (px, ey - 14 * s), (px + 10 * s, ey - 4 * s), (px + 42 * s, ey - 16 * s),
                (px + 28 * s, ey + 8 * s), (px + 12 * s, ey + 5 * s), (px, ey + 18 * s),
                (px - 12 * s, ey + 5 * s), (px - 28 * s, ey + 8 * s), (px - 42 * s, ey - 16 * s),
                (px - 10 * s, ey - 4 * s),
            ]
            d.polygon(bat_logo, fill=INK)
        elif emblem_type != "none":
            em = [(px, py - 180 * s), (px + 48 * s, py - 156 * s), (px, py - 128 * s), (px - 48 * s, py - 156 * s)]
            d.polygon(em, fill=(*accent_rgb, 240), outline=INK)
    else:
        d.polygon([(px - 44 * s, py - 236 * s), (px + 44 * s, py - 236 * s), (px, py - 110 * s)], fill=(242, 245, 250, 255), outline=INK)
        d.polygon([(px - 12 * s, py - 224 * s), (px + 12 * s, py - 224 * s), (px + 16 * s, py - 115 * s), (px, py - 88 * s), (px - 16 * s, py - 115 * s)], fill=(*belt, 255), outline=INK)
        for side in (-1, 1):
            lapel = [(px + side * 44 * s, py - 236 * s), (px + side * 78 * s, py - 196 * s), (px + side * 22 * s, py - 135 * s)]
            d.polygon(lapel, fill=(*suit2, 255), outline=INK)
        if is_ally:
            d.ellipse([px + 34 * s, py - 178 * s, px + 68 * s, py - 144 * s], fill=(245, 200, 65, 255), outline=INK, width=max(2, int(3 * s)))
        elif is_villain:
            d.ellipse([px - 68 * s, py - 188 * s, px - 38 * s, py - 158 * s], fill=(255, 220, 50, 255), outline=INK, width=max(2, int(3 * s)))

    d.rectangle([px - 91 * s, py - 14 * s, px + 91 * s, py + 22 * s], fill=(*belt, 255), outline=INK, width=ow)
    for pouch_x in (-62, 62):
        d.rounded_rectangle([px + (pouch_x - 14) * s, py - 18 * s, px + (pouch_x + 14) * s, py + 25 * s], radius=int(4 * s), fill=(*belt, 255), outline=INK, width=max(2, int(4 * s)))
    d.rounded_rectangle([px - 22 * s, py - 18 * s, px + 22 * s, py + 24 * s], radius=int(5 * s), fill=(*accent_rgb, 255), outline=INK, width=max(3, int(4 * s)))

    # 4. Dynamic Keyframed Arm Motion!
    hold_batarang = (pose == "hero_batarang")
    if anim_state == "drop_throw":
        # Batman winds up (1.1s-1.5s) then whips right arm across to throw Batarang (1.5s-1.85s)!
        if t < 1.1:
            l_d1, l_d2 = 114, 145
            r_d1, r_d2 = 52, 18
        elif t < 1.5:
            p = ease_out_cubic((t - 1.1) / 0.4)
            l_d1, l_d2 = 114 + p * 15, 145 + p * 15
            r_d1, r_d2 = 52 - p * 82, 18 - p * 95   # Wind up high behind shoulder
        elif t < 1.85:
            p = ease_out_cubic((t - 1.5) / 0.35)
            l_d1, l_d2 = 129 - p * 18, 160 - p * 25
            r_d1, r_d2 = -30 + p * 185, -77 + p * 240  # Whip arm forward across chest
            hold_batarang = False
        else:
            l_d1, l_d2 = 111, 135
            r_d1, r_d2 = 155 - min(1.0, (t - 1.85) / 0.6) * 85, 163 - min(1.0, (t - 1.85) / 0.6) * 90
            hold_batarang = False
        arm_angles = ((-1, l_d1, l_d2), (1, r_d1, r_d2))
    elif anim_state == "villain_laugh":
        # Joker raises right hand up into the close-up frame to flick his Joker card while laughing!
        lift = ease_out_back(min(1.0, max(0.0, (t - 3.9) / 0.65)))
        l_d1 = 135 + math.sin(t * 8) * 10
        l_d2 = 175 + math.cos(t * 8) * 12
        r_d1 = 45 - lift * 75 + math.sin(t * 9) * 6
        r_d2 = -15 - lift * 95 + math.cos(t * 9) * 8
        arm_angles = ((-1, l_d1, l_d2), (1, r_d1, r_d2))
    else:
        arm_angles = {
            "hero_batarang": ((-1, 114, 145), (1, 52, 18)),
            "villain_card": ((-1, 138, 195), (1, 42, -15)),
            "ally_flashlight": ((-1, 108, 95), (1, 68, 42)),
        }.get(pose, ((-1, 106, 94), (1, 74, 86)))

    for side, deg1, deg2 in arm_angles:
        sh = (px + side * 118 * s, py - 208 * s)
        a1 = math.radians(deg1 + math.sin(t * 3.2) * 3)
        el = (sh[0] + math.cos(a1) * 108 * s, sh[1] + math.sin(a1) * 108 * s)
        a2 = math.radians(deg2 - math.sin(t * 3.2) * 3)
        hd = (el[0] + math.cos(a2) * 98 * s, el[1] + math.sin(a2) * 98 * s)
        draw_thick_limb(d, sh, el, 50 * s, 40 * s, suit1, suit2, ow)
        draw_thick_limb(d, el, hd, 40 * s, 34 * s, suit2, (6, 8, 12), ow)

        if has_fins:
            for k in (0.35, 0.65):
                fx = el[0] + (hd[0] - el[0]) * k + side * 16 * s
                fy = el[1] + (hd[1] - el[1]) * k
                d.polygon([(fx, fy - 8 * s), (fx + side * 16 * s, fy), (fx, fy + 10 * s)], fill=(*suit2, 255), outline=INK)

        fr = 21 * s
        fist_col = suit2 if (has_mask_jaw or has_full_mask) else skin
        d.rounded_rectangle([hd[0] - fr, hd[1] - fr * 0.8, hd[0] + fr, hd[1] + fr * 1.1], radius=int(10 * s), fill=(*fist_col, 255), outline=INK, width=ow)

        if side == 1 and mode in ("hero", "closeup"):
            hx_p, hy_p = hd
            if hold_batarang:
                bat = [
                    (hx_p - 46 * s, hy_p - 22 * s), (hx_p - 12 * s, hy_p - 6 * s),
                    (hx_p, hy_p - 18 * s), (hx_p + 12 * s, hy_p - 6 * s),
                    (hx_p + 46 * s, hy_p - 22 * s), (hx_p + 24 * s, hy_p + 12 * s),
                    (hx_p, hy_p + 4 * s), (hx_p - 24 * s, hy_p + 12 * s),
                ]
                d.polygon(bat, fill=(245, 200, 58, 255), outline=INK)
                d.line(bat + [bat[0]], fill=INK, width=max(2, int(4 * s)))
            elif pose == "villain_card":
                c_box = [hx_p - 18 * s, hy_p - 62 * s, hx_p + 30 * s, hy_p + 4 * s]
                d.rounded_rectangle(c_box, radius=int(5 * s), fill=(250, 250, 252, 255), outline=INK, width=max(2, int(4 * s)))
                d.polygon([(hx_p + 6 * s, hy_p - 44 * s), (hx_p + 18 * s, hy_p - 29 * s), (hx_p + 6 * s, hy_p - 14 * s), (hx_p - 6 * s, hy_p - 29 * s)], fill=(235, 35, 55, 255))
            elif pose == "ally_flashlight" and mode == "hero":
                d.rectangle([hx_p - 10 * s, hy_p - 14 * s, hx_p + 38 * s, hy_p + 14 * s], fill=(38, 42, 52, 255), outline=INK, width=max(2, int(4 * s)))
                beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
                bd = ImageDraw.Draw(beam)
                bd.polygon([(hx_p + 36 * s, hy_p - 12 * s), (hx_p + 36 * s, hy_p + 12 * s), (hx_p + 420 * s, hy_p + 165 * s), (hx_p + 420 * s, hy_p - 110 * s)], fill=(255, 240, 155, 88))
                frame.alpha_composite(beam)

    # 5. Neck & Animated Head
    neck_col = suit2 if (has_mask_jaw or has_full_mask) else skin
    d.rounded_rectangle([px - 30 * s, py - 285 * s, px + 30 * s, py - 218 * s], radius=int(14 * s), fill=(*neck_col, 255), outline=INK, width=ow)

    head_bob = math.sin(t * 3.8 - 0.5) * 6 * s + (math.sin(t * 18.0) * 8 * s if anim_state == "villain_laugh" else 0)
    hy = py - 352 * s + head_bob
    hx = px + (math.sin(t * 9.0) * 6 * s if anim_state == "villain_laugh" else 0)
    head_fill = suit2 if (has_mask_jaw or has_full_mask) else skin
    head_box = [hx - 74 * s, hy - 86 * s, hx + 74 * s, hy + 82 * s]
    d.rounded_rectangle(head_box, radius=int(56 * s), fill=(*head_fill, 255), outline=INK, width=ow)
    d.arc([hx - 54 * s, hy - 70 * s, hx + 12 * s, hy - 22 * s], 195, 285, fill=(255, 255, 255, 140), width=max(3, int(5 * s)))

    if has_ears:
        for side in (-1, 1):
            ear = [(hx + side * 66 * s, hy - 44 * s), (hx + side * 72 * s, hy - 156 * s), (hx + side * 30 * s, hy - 76 * s)]
            d.polygon(ear, fill=(*suit2, 255))
            d.line(ear + [ear[0]], fill=INK, width=ow)

    if has_hair:
        hair = [
            (hx - 78 * s, hy - 28 * s), (hx - 76 * s, hy - 98 * s), (hx - 35 * s, hy - 115 * s),
            (hx + 5 * s, hy - 102 * s), (hx + 45 * s, hy - 118 * s), (hx + 80 * s, hy - 82 * s),
            (hx + 78 * s, hy - 25 * s), (hx + 52 * s, hy - 54 * s), (hx - 52 * s, hy - 54 * s),
        ]
        d.polygon(hair, fill=(*hair_col, 255))
        d.line(hair + [hair[0]], fill=INK, width=ow)

    if has_mask_jaw:
        d.rounded_rectangle([hx - 48 * s, hy + 18 * s, hx + 48 * s, hy + 76 * s], radius=int(26 * s), fill=(*skin, 255), outline=INK, width=max(3, int(4 * s)))
        d.line([(hx - 20 * s, hy + 50 * s), (hx, hy + 45 * s), (hx + 20 * s, hy + 50 * s)], fill=INK, width=max(3, int(5 * s)))
    elif has_teeth:
        # Animated laughing jaw (opens wide & bounces on laugh!)
        jaw_open = 14 * s * abs(math.sin(t * 14.0)) if anim_state == "villain_laugh" else 0
        d.chord([hx - 48 * s, hy + 14 * s, hx + 48 * s, hy + 66 * s + jaw_open], 0, 180, fill=(165, 18, 36, 255), outline=INK, width=max(3, int(4 * s)))
        for tx in range(-32, 33, 16):
            d.polygon([(hx + tx * s, hy + 38 * s), (hx + (tx + 8) * s, hy + 54 * s), (hx + (tx + 16) * s, hy + 38 * s)], fill=(255, 255, 255, 255), outline=INK)
    elif not has_full_mask:
        if is_ally:
            d.rounded_rectangle([hx - 28 * s, hy + 30 * s, hx + 28 * s, hy + 44 * s], radius=int(6 * s), fill=(*hair_col, 255), outline=INK, width=max(2, int(3 * s)))
        d.line([(hx - 18 * s, hy + 52 * s), (hx + 18 * s, hy + 52 * s)], fill=INK, width=max(3, int(4 * s)))

    blink = 1.0 if (t % 2.6) > 0.14 else 0.12
    for side in (-1, 1):
        ex = hx + side * 28 * s
        ey = hy - 10 * s
        if has_mask_jaw or has_full_mask:
            narrow = 0.65 if (anim_state == "drop_throw" and 1.1 <= t <= 2.2) or mode == "card" else 1.0
            eh = 14 * s * blink * narrow
            eye_poly = [(ex - side * 22 * s, ey - eh), (ex + side * 22 * s, ey - eh * 0.2), (ex + side * 12 * s, ey + eh * 0.75), (ex - side * 16 * s, ey + eh * 0.45)]
            d.polygon(eye_poly, fill=(*eye_col, 255))
            d.line(eye_poly + [eye_poly[0]], fill=INK, width=max(2, int(4 * s)))
        else:
            er = 14 * s * (1.12 if anim_state == "villain_laugh" else 1.0)
            d.ellipse([ex - er, ey - er * blink, ex + er, ey + er * blink], fill=(255, 255, 255, 255), outline=INK, width=max(2, int(3 * s)))
            pr = 6 * s
            px_eye = ex + (math.sin(t * 7.0) * 3 * s if anim_state == "villain_laugh" else 0)
            d.ellipse([px_eye - pr, ey - pr * blink, px_eye + pr, ey + pr * blink], fill=INK)
            brow_y = ey - 22 * s - (math.sin(t * 14.0) * 4 * s if anim_state == "villain_laugh" else 0)
            d.line([(ex - side * 18 * s, brow_y + 4 * s), (ex + side * 16 * s, brow_y - 4 * s)], fill=INK, width=max(3, int(5 * s)))

        if has_glasses:
            d.rounded_rectangle([ex - 24 * s, ey - 18 * s, ex + 24 * s, ey + 18 * s], radius=int(6 * s), fill=(180, 225, 255, 65), outline=INK, width=max(3, int(4 * s)))
    if has_glasses:
        d.line([(hx - 4 * s, hy - 10 * s), (hx + 4 * s, hy - 10 * s)], fill=INK, width=max(3, int(4 * s)))

    frame.alpha_composite(layer)


def draw_player_card_frame(plan: dict, t: float, fonts: dict, bg_blur: Image.Image = None, dt: float = 3.0) -> Image.Image:
    """Fully animated PLAYER CARD: spring slide-in, live blinking portrait, staggered rows, filling meter, slamming stamp."""
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    hud = plan["hud"]
    frame = bg_blur.copy() if bg_blur is not None else build_scene_background(plan["bg_1"], blur=True)
    d = ImageDraw.Draw(frame)

    cw, ch = 1280, 740
    cx = (W - cw) // 2
    slide = ease_out_back(min(1.0, dt / 0.45))
    cy = int((H - ch) // 2 + (1.0 - slide) * 480)

    d.rectangle([0, 0, W, H], fill=(4, 6, 12, int(175 * min(1.0, dt / 0.25))))
    d.rectangle([cx, cy, cx + cw, cy + ch], fill=(10, 14, 24, 250), outline=(120, 175, 235, 255), width=6)
    d.rectangle([cx, cy, cx + cw, cy + 72], fill=(120, 175, 235, 255))
    d.text((cx + cw // 2 - 145, cy + 16), "PLAYER CARD", fill=(10, 14, 22, 255), font=fonts["lg"])

    # Live animated portrait box
    px1, py1, px2, py2 = cx + 48, cy + 112, cx + 495, cy + ch - 52
    if py1 < H and py2 > 0:
        d.rectangle([px1, py1, px2, py2], fill=(22, 32, 56, 255), outline=(120, 175, 235, 255), width=4)
        portrait = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_puppet(portrait, plan["hero"], accent, t, (px1 + px2) / 2, py2 + 390, 1.55, mode="card")
        c_top = max(0, py1 + 4)
        c_bot = min(H, py2 - 4)
        if c_bot > c_top:
            frame.alpha_composite(portrait.crop((px1 + 4, c_top, px2 - 4, c_bot)), (px1 + 4, c_top))

    # Staggered stat rows popping in
    sx = cx + 545
    rows = [
        ("NAME:  ", str(plan["hero"].get("name", TOPIC.upper()))),
        ("TYPE:  ", str(hud.get("card_type", "HERO"))),
        ("ORIGIN:", str(hud.get("card_origin", "UNKNOWN"))),
        ("ALIAS: ", str(hud.get("card_alias", "CLASSIFIED"))),
    ]
    for idx, (k, v) in enumerate(rows):
        row_t = dt - (0.35 + idx * 0.14)
        if row_t > 0:
            rx_off = int((1.0 - ease_out_cubic(min(1.0, row_t / 0.22))) * 80)
            ry = cy + 128 + idx * 76
            d.text((sx + rx_off, ry), k, fill=(150, 190, 235, 255), font=fonts["lg"])
            d.text((sx + 185 + rx_off, ry), v, fill=(245, 248, 255, 255), font=fonts["lg"])

    # Smoothly filling animated meter bar
    my = cy + 448
    d.text((sx, my), f"{hud.get('meter_label', 'POWER')}:", fill=(150, 190, 235, 255), font=fonts["lg"])
    bx = sx + 195
    d.rectangle([bx, my + 8, bx + 440, my + 42], outline=(230, 240, 255, 255), width=4)
    fill_prog = ease_out_cubic(min(1.0, max(0.0, (dt - 0.75) / 0.75)))
    fill_w = int(405 * fill_prog)
    if fill_w > 4:
        d.rectangle([bx + 6, my + 14, bx + 6 + fill_w, my + 36], fill=(*accent, 255))

    # Slamming angled red stamp at dt >= 1.6s (t = 8.1s)
    if dt >= 1.6:
        st = dt - 1.6
        sc = 1.65 - 0.65 * ease_out_cubic(min(1.0, st / 0.14))
        stamp = Image.new("RGBA", (480, 138), (0, 0, 0, 0))
        sd = ImageDraw.Draw(stamp)
        sd.rounded_rectangle([8, 8, 472, 130], radius=14, fill=(145, 16, 26, 220), outline=(255, 65, 65, 255), width=8)
        sd.rounded_rectangle([18, 18, 462, 120], radius=10, fill=None, outline=(255, 95, 95, 200), width=3)
        sd.text((42, 38), str(hud.get("stamp_text", "HERO?")), fill=(255, 85, 85, 255), font=fonts["xl"])
        stamp = stamp.resize((int(480 * sc), int(138 * sc)), Image.BILINEAR)
        stamp = stamp.rotate(8, expand=True, resample=Image.BICUBIC)
        ox = sx + 25 - int((stamp.width - 480) * 0.5)
        oy = cy + 515 - int((stamp.height - 138) * 0.5)
        frame.alpha_composite(stamp, (ox, oy))

    return frame


def render_storyboard(plan: dict, out_path: str):
    fonts = load_fonts()
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    vignette = make_vignette()
    bg_villain = plan.get("bg_villain", {"name": "VILLAIN LAIR", "type": "warehouse", "sky_top": "#140b24", "sky_bottom": "#2a143d", "accent": "#39ff6a"})

    def finalize_panel(img: Image.Image, tag: str, title: str, rain: bool = False) -> Image.Image:
        if rain:
            add_rain_and_mist(img, seed=7)
        img.alpha_composite(vignette)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 86], fill=(8, 10, 18, 225))
        d.line([0, 86, W, 86], fill=(*accent, 255), width=4)
        d.text((34, 22), f"{tag}  //  {title}", fill=(255, 255, 255, 255), font=fonts["lg"])
        return img.resize((760, 428), Image.LANCZOS)

    p1 = build_scene_background(plan["bg_1"])
    draw_puppet(p1, plan["hero"], accent, 1.0, W * 0.68, H * 0.72, 1.18, mode="hero")
    d1 = ImageDraw.Draw(p1)
    d1.text((88, 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
    d1.text((88, 384), str(plan["hero"]["name"])[:14], fill=(255, 255, 255, 255), font=fonts["hero"])
    p1 = finalize_panel(p1, "01 HERO", plan["hero"]["name"], rain=True)

    p2 = build_scene_background(bg_villain)
    draw_puppet(p2, plan["villain"], hex_to_rgb(bg_villain.get("accent", "#39ff6a")), 1.2, W * 0.50, H * 0.74, 1.22, mode="hero")
    p2 = finalize_panel(p2, "02 VILLAIN", f"{plan['villain']['name']} @ {bg_villain['name']}")

    p3 = build_scene_background(plan["bg_1"], blur=True, police_lights=True)
    draw_puppet(p3, plan["side_char"], accent, 0.8, W * 0.44, H * 0.74, 1.22, mode="hero")
    p3 = finalize_panel(p3, "03 SIDE CHAR", plan["side_char"]["name"], rain=True)

    p4 = build_scene_background(plan["bg_1"])
    p4 = finalize_panel(p4, "04 LOCATION 1", f"{plan['bg_1']['name']} ({plan['bg_1']['type'].upper()})", rain=True)

    p5 = build_scene_background(plan["bg_2"])
    p5 = finalize_panel(p5, "05 LOCATION 2", f"{plan['bg_2']['name']} ({plan['bg_2']['type'].upper()})")

    p6 = draw_player_card_frame(plan, 8.5, fonts, dt=3.0)
    p6 = finalize_panel(p6, "06 HUD", "PLAYER CARD & STAMP")

    pad = 24
    header_h = 90
    sheet_w = pad * 4 + 760 * 3
    sheet_h = header_h + pad * 3 + 428 * 2
    sheet = Image.new("RGB", (sheet_w, sheet_h), (8, 10, 16))
    sd = ImageDraw.Draw(sheet)
    sd.text((pad, 24), f"BEHIND THE MASK // STORYBOARD: {plan.get('episode_title', TOPIC).upper()}", fill=(255, 255, 255), font=fonts["xl"])

    for idx, pnl in enumerate([p1, p2, p3, p4, p5, p6]):
        col, row = idx % 3, idx // 3
        x = pad + col * (760 + pad)
        y = header_h + pad + row * (428 + pad)
        sheet.paste(pnl.convert("RGB"), (x, y))
        sd.rectangle([x - 2, y - 2, x + 762, y + 430], outline=accent, width=3)

    sheet.save(out_path, "PNG")


def render_video(plan: dict, out_path: str):
    fonts = load_fonts()
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    vignette = make_vignette()
    hud = plan["hud"]
    bg_villain = plan.get("bg_villain", {"name": "VILLAIN LAIR", "type": "warehouse", "sky_top": "#140b24", "sky_bottom": "#2a143d", "accent": "#39ff6a"})
    v_accent = hex_to_rgb(bg_villain.get("accent", "#39ff6a"))

    # Pre-render blurred bg for Shot 3 card so 300 frames render fast
    bg1_blur = build_scene_background(plan["bg_1"], blur=True)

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
        shake_x, shake_y = 0, 0

        # SHOT 1 (0.0s - 3.5s): Parallax Gotham + Hero Drop-In + Batarang Throw!
        if t < 3.5:
            parallax = int(t * 28)
            frame = build_scene_background(plan["bg_1"], parallax_px=parallax, t=t)

            # Batman drops in from above (0.0s-0.55s) with landing bounce
            drop = ease_out_back(min(1.0, t / 0.55))
            hero_y = H * 0.72 - (1.0 - drop) * 340
            hero_scale = 1.18 + 0.08 * (t / 3.5)
            draw_puppet(frame, plan["hero"], accent, t, W * 0.69, hero_y, hero_scale, mode="hero", anim_state="drop_throw")

            # Spinning Batarang projectile flies across screen from t=1.55s to t=2.45s!
            if 1.55 <= t <= 2.45:
                bp = (t - 1.55) / 0.90
                bx = W * 0.74 - bp * (W * 0.88)
                by = H * 0.56 - math.sin(bp * math.pi) * 140
                draw_spinning_batarang(frame, bx, by, angle_deg=-bp * 1080, scale=1.05 + bp * 0.35)
                if 1.55 <= t <= 1.70:
                    shake_x = int(math.sin(f * 3.1) * 10)
                    shake_y = int(math.cos(f * 2.7) * 8)

            # Staggered kinetic title entrance
            d = ImageDraw.Draw(frame)
            s1 = ease_out_cubic(min(1.0, t / 0.38))
            s2 = ease_out_cubic(min(1.0, max(0.0, (t - 0.14) / 0.42)))
            s3 = ease_out_cubic(min(1.0, max(0.0, (t - 0.32) / 0.38)))
            d.text((int(88 - (1 - s1) * 360), 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
            tx2 = int(88 - (1 - s2) * 520)
            name = str(plan["hero"]["name"])[:14]
            d.text((tx2 + 8, 392), name, fill=(0, 0, 0, 210), font=fonts["hero"])
            d.text((tx2, 384), name, fill=(255, 255, 255, 255), font=fonts["hero"])
            d.text((int(92 - (1 - s3) * 320), 560), str(hud.get("location", "CITY • NIGHT")), fill=(220, 232, 248, 235), font=fonts["md"])

            add_rain_and_mist(frame, seed=7, frame_idx=f)

        # SHOT 2 (3.5s - 6.5s): Ace Chemicals Close-Up + Laughing Joker + Card Flick (NO indoor rain!)
        elif t < 6.5:
            dt2 = t - 3.5
            frame = build_scene_background(bg_villain, t=t)
            flash = max(0.0, 1.0 - abs(dt2 - 1.2) / 0.18) if 1.02 <= dt2 <= 1.38 else 0.0
            zoom = 1.95 + 0.22 * (dt2 / 3.0)
            draw_puppet(frame, plan["villain"], v_accent, t, W * 0.50, H * 1.18, zoom, mode="closeup", flash=flash, anim_state="villain_laugh")

            # Animated Top-Left THREAT HUD + Pulsing Red Dot
            d = ImageDraw.Draw(frame)
            hud_s = ease_out_cubic(min(1.0, dt2 / 0.3))
            hx = int(38 - (1 - hud_s) * 460)
            d.rectangle([hx, 34, hx + 480, 96], fill=(10, 14, 24, 235), outline=(*v_accent, 235), width=3)
            if int(t * 6) % 2 == 0:
                d.ellipse([hx + 20, 54, hx + 42, 76], fill=(255, 45, 65, 255))
            d.text((hx + 58, 50), f"THREAT: {plan['villain']['name']}", fill=(*v_accent, 255), font=fonts["md"])

            # White flash transition on cut-in (first 0.14s)
            if dt2 < 0.14:
                fa = int(200 * (1.0 - dt2 / 0.14))
                frame.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, fa)))

        # SHOT 3 (6.5s - 10.0s): Fully Animated PLAYER CARD + Stamp Slam Shake!
        else:
            dt3 = t - 6.5
            frame = draw_player_card_frame(plan, t, fonts, bg_blur=bg1_blur, dt=dt3)
            if 1.60 <= dt3 <= 1.82:
                shake_x = int(math.sin(f * 3.2) * 16)
                shake_y = int(math.cos(f * 2.9) * 12)
                if dt3 < 1.68:
                    frame.alpha_composite(Image.new("RGBA", (W, H), (255, 65, 65, 55)))

        frame.alpha_composite(vignette)

        if shake_x or shake_y:
            shaken = Image.new("RGBA", (W, H), (0, 0, 0, 255))
            shaken.paste(frame, (shake_x, shake_y))
            frame = shaken

        ffmpeg.stdin.write(frame.tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()


def send_storyboard_to_telegram(img_path: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendPhoto"
    keyboard = {
        "inline_keyboard": [
            [
                {"text": "Render 10s Motion Test", "callback_data": "render_test"},
                {"text": "Give Feedback", "callback_data": "storyboard_feedback"},
            ],
            [
                {"text": "Approve Storyboard", "callback_data": "approve_visuals"},
            ],
        ]
    }
    with open(img_path, "rb") as pf:
        requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "caption": (
                    f"6-Panel Storyboard V5: {TOPIC}\n"
                    "Tap Give Feedback to tweak any panel, or Render 10s Motion Test."
                ),
                "reply_markup": json.dumps(keyboard),
            },
            files={"photo": pf},
            timeout=90,
        )


def send_video_to_telegram(video_path: str):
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
                "caption": f"10s Motion Test V5 (Real Animation): {TOPIC}\nTap Approve or Give Feedback to tweak it.",
                "reply_markup": json.dumps(keyboard),
            },
            files={"video": vf},
            timeout=120,
        )


if __name__ == "__main__":
    try:
        plan = get_episode_plan(TOPIC, FEEDBACK)
        if MODE == "video":
            render_video(plan, "test_10s.mp4")
            send_video_to_telegram("test_10s.mp4")
        else:
            render_storyboard(plan, "storyboard.png")
            send_storyboard_to_telegram("storyboard.png")
    except Exception as e:
        send_telegram_error(str(e))
        raise