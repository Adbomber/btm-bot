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


def get_episode_plan(topic: str, feedback: str) -> dict:
    prompt = (
        f"Create a Story Arcade 2D episode visual plan JSON for: {topic}.\n"
        f"Apply ALL user feedback carefully (including specific panel tweaks): {feedback or 'None'}\n"
        "Return ONLY valid JSON with this exact structure:\n"
        "{\n"
        '  "episode_title": "BATMAN",\n'
        '  "accent_color": "#f5c542",\n'
        '  "hero": {\n'
        '    "name": "BATMAN", "role": "PLAYER 1", "suit_primary": "#2f3644", "suit_secondary": "#161a24",\n'
        '    "skin_color": "#e4bca0", "eye_color": "#ffffff", "belt_color": "#e5b535", "hair_color": "#111111",\n'
        '    "has_cape": true, "has_ears": true, "has_mask_jaw": true, "has_full_mask": false,\n'
        '    "has_teeth": false, "has_hair": false, "has_glasses": false, "has_gauntlet_fins": true\n'
        "  },\n"
        '  "villain": {\n'
        '    "name": "THE JOKER", "role": "BOSS THREAT", "suit_primary": "#5a2a82", "suit_secondary": "#34164d",\n'
        '    "skin_color": "#f0f2f0", "eye_color": "#d8ff3b", "belt_color": "#e87a24", "hair_color": "#26c44b",\n'
        '    "has_cape": false, "has_ears": false, "has_mask_jaw": false, "has_full_mask": false,\n'
        '    "has_teeth": true, "has_hair": true, "has_glasses": false, "has_gauntlet_fins": false\n'
        "  },\n"
        '  "side_char": {\n'
        '    "name": "COMM. GORDON", "role": "ALLY // NPC", "suit_primary": "#8c7456", "suit_secondary": "#5c4a35",\n'
        '    "skin_color": "#e6bca0", "eye_color": "#ffffff", "belt_color": "#3d2f22", "hair_color": "#b8b4aa",\n'
        '    "has_cape": false, "has_ears": false, "has_mask_jaw": false, "has_full_mask": false,\n'
        '    "has_teeth": false, "has_hair": true, "has_glasses": true, "has_gauntlet_fins": false\n'
        "  },\n"
        '  "bg_1": {"name": "GOTHAM ROOFTOPS", "type": "city", "sky_top": "#070b18", "sky_bottom": "#1c2645", "accent": "#f5c542"},\n'
        '  "bg_2": {"name": "THE BATCAVE", "type": "cave", "sky_top": "#080a12", "sky_bottom": "#192233", "accent": "#40c4ff"},\n'
        '  "hud": {\n'
        '    "location": "GOTHAM • NIGHT", "stage_badge": "STAGE • GOTHAM", "status_text": "WATCHING",\n'
        '    "card_type": "VIGILANTE", "card_origin": "CRIME ALLEY", "card_alias": "BRUCE WAYNE",\n'
        '    "meter_label": "FEAR", "stamp_text": "HERO?"\n'
        "  }\n"
        "}\n"
        "For bg_1.type and bg_2.type, pick ONLY from: city, alley, cave, lab, ocean."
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
        }
    except Exception:
        d = ImageFont.load_default()
        return {"hero": d, "xl": d, "lg": d, "md": d, "sm": d}


def make_vignette() -> Image.Image:
    yy, xx = np.mgrid[0:H, 0:W]
    nx = (xx - W / 2) / (W / 2)
    ny = (yy - H / 2) / (H / 2)
    dist = np.sqrt(nx * nx + ny * ny)
    alpha = np.clip((dist - 0.52) / 0.85, 0.0, 1.0) ** 1.6 * 190
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[:, :, 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def build_scene_background(bg_cfg: dict, parallax_px: int = 0, blur: bool = False) -> Image.Image:
    btype = str(bg_cfg.get("type", "city")).lower()
    top = np.array(hex_to_rgb(bg_cfg.get("sky_top", "#070b18"), (7, 11, 24)), dtype=np.float32)
    bot = np.array(hex_to_rgb(bg_cfg.get("sky_bottom", "#19223d"), (25, 34, 61)), dtype=np.float32)
    accent = hex_to_rgb(bg_cfg.get("accent", "#f5c542"))

    t_arr = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t_arr) + bot * t_arr).astype(np.uint8)
    img = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")
    d = ImageDraw.Draw(img)

    if btype == "cave":
        # Jagged stalactites + glowing computer monitors + dark rock ledges
        rng = np.random.default_rng(19)
        for i in range(0, W + 120, 110):
            sh = int(rng.integers(90, 260))
            d.polygon([(i - 40, 0), (i + 70, 0), (i + 15, sh)], fill=(12, 15, 24, 255), outline=INK)
        # Cave rock walls on sides
        d.polygon([(0, 0), (260, 0), (190, H), (0, H)], fill=(10, 13, 20, 255), outline=INK)
        d.polygon([(W, 0), (W - 260, 0), (W - 190, H), (W, H)], fill=(10, 13, 20, 255), outline=INK)
        # Glowing mega-computer screens in background
        for sx, sy, sw, sh in [(520, 280, 380, 230), (930, 240, 440, 270), (1400, 310, 280, 200)]:
            d.rectangle([sx, sy, sx + sw, sy + sh], fill=(14, 26, 44, 255), outline=(*accent, 230), width=4)
            for ly in range(sy + 24, sy + sh - 20, 26):
                d.line([sx + 20, ly, sx + sw - 30, ly], fill=(*accent, 115), width=3)
        # Steel catwalk floor
        d.rectangle([0, H - 180, W, H], fill=(16, 20, 30, 255), outline=INK, width=5)
        d.line([0, H - 180, W, H - 180], fill=(*accent, 210), width=4)

    elif btype == "alley":
        # Brick walls closing in on both sides + glowing streetlight + wet road
        d.polygon([(0, 0), (480, 120), (480, H - 160), (0, H)], fill=(22, 18, 28, 255), outline=INK)
        d.polygon([(W, 0), (W - 480, 120), (W - 480, H - 160), (W, H)], fill=(18, 16, 25, 255), outline=INK)
        # Warm glowing streetlamp
        lx, ly = 450, 210
        for r, a in [(220, 26), (130, 50), (65, 95)]:
            d.ellipse([lx - r, ly - r, lx + r, ly + r], fill=(*accent, a))
        d.rectangle([lx - 10, ly, lx + 10, H - 120], fill=(14, 16, 22, 255), outline=INK)
        # Wet asphalt ground with reflections
        d.rectangle([0, H - 200, W, H], fill=(12, 14, 22, 255), outline=INK, width=4)
        for rx in range(280, W - 280, 180):
            d.rectangle([rx, H - 110, rx + 95, H - 96], fill=(*accent, 110))

    elif btype == "lab":
        # Sci-fi laboratory panels + glowing containment tubes
        for x in range(0, W, 160):
            d.line([x, 0, x, H], fill=(255, 255, 255, 22), width=2)
        for tx in (320, 740, 1180, 1580):
            d.rectangle([tx - 80, 180, tx + 80, H - 200], fill=(*accent, 55), outline=(*accent, 230), width=5)
            d.rectangle([tx - 95, 140, tx + 95, 185], fill=(28, 34, 48, 255), outline=INK, width=4)
            d.rectangle([tx - 95, H - 205, tx + 95, H - 160], fill=(28, 34, 48, 255), outline=INK, width=4)
        d.rectangle([0, H - 165, W, H], fill=(18, 24, 36, 255), outline=INK, width=5)

    elif btype == "ocean":
        # Moon + layered horizontal Story Arcade cartoon ocean waves
        d.ellipse([W * 0.72 - 80, 140, W * 0.72 + 80, 300], fill=(240, 246, 255, 220))
        d.rectangle([0, int(H * 0.52), W, H], fill=(10, 24, 52, 255))
        for wy in range(int(H * 0.54), H, 42):
            for wx in range(-60, W + 60, 190):
                off = (wy * 3 + parallax_px) % 190
                d.arc([wx - off, wy, wx - off + 170, wy + 34], 180, 360, fill=(*accent, 130), width=4)

    else:
        # Default: 2.5D Story Arcade City Skyline + Moon
        mx, my = int(W * 0.78), int(H * 0.22)
        for r, a in [(210, 20), (130, 42), (70, 220)]:
            d.ellipse([mx - r, my - r, mx + r, my + r], fill=(225, 236, 255, a))

        for seed, min_h, max_h, col, win_a, shift in [
            (12, 260, 520, (20, 26, 44, 255), 55, parallax_px // 2),
            (33, 140, 360, (12, 15, 26, 255), 140, parallax_px),
        ]:
            rng = np.random.default_rng(seed)
            x = -shift
            while x < W + 220:
                bw = int(rng.integers(85, 190))
                bh = int(rng.integers(min_h, max_h))
                ty = H - bh
                d.rectangle([x, ty, x + bw, H], fill=col, outline=INK, width=4)
                for wy in range(ty + 26, H - 40, 38):
                    for wx in range(x + 16, x + bw - 30, 30):
                        if rng.random() > 0.60:
                            d.rectangle([wx, wy, wx + 13, wy + 19], fill=(*accent, win_a))
                x += bw - 8

    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=7))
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
    ], fill=(*shade_rgb, 150))


def draw_puppet(frame: Image.Image, char_cfg: dict, accent_rgb: tuple, t: float, cx: float, cy: float, scale: float, mode: str = "hero", flash: float = 0.0):
    suit1 = hex_to_rgb(char_cfg.get("suit_primary", "#2f3644"), (47, 54, 68))
    suit2 = hex_to_rgb(char_cfg.get("suit_secondary", "#161a24"), (22, 26, 36))
    skin = hex_to_rgb(char_cfg.get("skin_color", "#e4bca0"), (228, 188, 160))
    eye_col = hex_to_rgb(char_cfg.get("eye_color", "#ffffff"), (255, 255, 255))
    belt = hex_to_rgb(char_cfg.get("belt_color", "#e5b535"), (229, 181, 53))
    hair_col = hex_to_rgb(char_cfg.get("hair_color", "#1a1a1a"), (26, 26, 26))

    has_cape = bool(char_cfg.get("has_cape", False))
    has_ears = bool(char_cfg.get("has_ears", False))
    has_mask_jaw = bool(char_cfg.get("has_mask_jaw", False))
    has_full_mask = bool(char_cfg.get("has_full_mask", False))
    has_teeth = bool(char_cfg.get("has_teeth", False))
    has_hair = bool(char_cfg.get("has_hair", False))
    has_glasses = bool(char_cfg.get("has_glasses", False))
    has_fins = bool(char_cfg.get("has_gauntlet_fins", False))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    s = scale
    ow = max(4, int(6 * s))

    breath = math.sin(t * 3.1) * 7 * s
    px = cx + math.sin(t * 1.5) * 4 * s
    py = cy + breath

    # 1. Cape
    if has_cape:
        w1 = math.sin(t * 4.8) * 24 * s
        w2 = math.cos(t * 3.9) * 18 * s
        cape = [
            (px - 115 * s, py - 242 * s), (px + 115 * s, py - 242 * s),
            (px + 230 * s + w1, py + 195 * s), (px + 135 * s + w2, py + 158 * s),
            (px, py + 185 * s), (px - 135 * s + w1, py + 158 * s), (px - 230 * s + w2, py + 195 * s),
        ]
        d.polygon(cape, fill=(*suit2, 255))
        d.line(cape + [cape[0]], fill=INK, width=ow)

    # 2. Legs
    if mode == "hero":
        for side in (-1, 1):
            hip = (px + side * 50 * s, py + 25 * s)
            knee = (px + side * 62 * s, py + 140 * s)
            foot = (px + side * 66 * s, py + 250 * s)
            draw_thick_limb(d, hip, knee, 58 * s, 46 * s, suit1, suit2, ow)
            draw_thick_limb(d, knee, foot, 46 * s, 42 * s, suit2, (8, 10, 15), ow)

    # 3. Tapered Torso + Cel Shading
    torso = [(px - 120 * s, py - 238 * s), (px + 120 * s, py - 238 * s), (px + 92 * s, py + 32 * s), (px - 92 * s, py + 32 * s)]
    d.polygon(torso, fill=(*suit1, 255))
    d.polygon([(px + 16 * s, py - 238 * s), (px + 120 * s, py - 238 * s), (px + 92 * s, py + 32 * s), (px + 10 * s, py + 32 * s)], fill=(*suit2, 165))
    d.line([(px - 114 * s, py - 232 * s), (px - 88 * s, py + 26 * s)], fill=(210, 230, 255, int(165 + 80 * flash)), width=max(3, int(6 * s)))
    d.line(torso + [torso[0]], fill=INK, width=ow)

    # Jacket lapels / Tie for non-caped characters (villains & allies) vs Mantle/Emblem for heroes
    if has_cape or has_mask_jaw or has_full_mask:
        if has_cape:
            mantle = [(px - 124 * s, py - 238 * s), (px + 124 * s, py - 238 * s), (px + 96 * s, py - 190 * s), (px, py - 208 * s), (px - 96 * s, py - 190 * s)]
            d.polygon(mantle, fill=(*suit2, 255))
            d.line(mantle + [mantle[0]], fill=INK, width=ow)
        em = [(px, py - 182 * s), (px + 56 * s, py - 156 * s), (px + 24 * s, py - 134 * s), (px, py - 124 * s), (px - 24 * s, py - 134 * s), (px - 56 * s, py - 156 * s)]
        d.polygon(em, fill=(*suit2, 255))
        d.line(em + [em[0]], fill=(*accent_rgb, 220), width=max(2, int(3 * s)))
    else:
        # Shirt V-neck + Tie
        d.polygon([(px - 42 * s, py - 238 * s), (px + 42 * s, py - 238 * s), (px, py - 130 * s)], fill=(235, 240, 245, 255), outline=INK)
        d.polygon([(px - 12 * s, py - 220 * s), (px + 12 * s, py - 220 * s), (px + 16 * s, py - 120 * s), (px, py - 95 * s), (px - 16 * s, py - 120 * s)], fill=(*belt, 255), outline=INK)

    # Belt
    d.rectangle([px - 93 * s, py - 14 * s, px + 93 * s, py + 22 * s], fill=(*belt, 255), outline=INK, width=ow)
    d.rounded_rectangle([px - 22 * s, py - 18 * s, px + 22 * s, py + 24 * s], radius=int(5 * s), fill=(*accent_rgb, 255), outline=INK, width=max(3, int(4 * s)))

    # 4. Articulated Arms + Fists
    for side in (-1, 1):
        sh = (px + side * 122 * s, py - 210 * s)
        a1 = math.radians(90 - side * (16 + math.sin(t * 2.8) * 3))
        el = (sh[0] + math.cos(a1) * 110 * s, sh[1] + math.sin(a1) * 110 * s)
        a2 = math.radians(90 - side * (4 - math.sin(t * 2.8) * 3))
        hd = (el[0] + math.cos(a2) * 100 * s, el[1] + math.sin(a2) * 100 * s)
        draw_thick_limb(d, sh, el, 52 * s, 42 * s, suit1, suit2, ow)
        draw_thick_limb(d, el, hd, 42 * s, 35 * s, suit2, (6, 8, 12), ow)
        if has_fins:
            for k in (0.35, 0.65):
                fx = el[0] + (hd[0] - el[0]) * k + side * 18 * s
                fy = el[1] + (hd[1] - el[1]) * k
                d.polygon([(fx, fy - 8 * s), (fx + side * 18 * s, fy), (fx, fy + 10 * s)], fill=(*suit2, 255), outline=INK)
        fr = 22 * s
        fist_col = suit2 if (has_mask_jaw or has_full_mask) else skin
        d.rounded_rectangle([hd[0] - fr, hd[1] - fr * 0.8, hd[0] + fr, hd[1] + fr * 1.1], radius=int(10 * s), fill=(*fist_col, 255), outline=INK, width=ow)

    # 5. Neck
    neck_col = suit2 if (has_mask_jaw or has_full_mask) else skin
    d.rounded_rectangle([px - 34 * s, py - 285 * s, px + 34 * s, py - 218 * s], radius=int(12 * s), fill=(*neck_col, 255), outline=INK, width=ow)

    # 6. Blocky-Cartoon Head
    hy = py - 352 * s + math.sin(t * 3.1 - 0.5) * 4 * s
    hx = px
    head_fill = suit2 if (has_mask_jaw or has_full_mask) else skin
    head_box = [hx - 78 * s, hy - 84 * s, hx + 78 * s, hy + 80 * s]
    d.rounded_rectangle(head_box, radius=int(30 * s), fill=(*head_fill, 255), outline=INK, width=ow)
    d.arc([hx - 58 * s, hy - 68 * s, hx + 8 * s, hy - 22 * s], 195, 285, fill=(255, 255, 255, 130), width=max(3, int(5 * s)))

    if has_ears:
        for side in (-1, 1):
            ear = [(hx + side * 74 * s, hy - 48 * s), (hx + side * 78 * s, hy - 156 * s), (hx + side * 34 * s, hy - 80 * s)]
            d.polygon(ear, fill=(*suit2, 255))
            d.line(ear + [ear[0]], fill=INK, width=ow)

    if has_hair:
        hair = [
            (hx - 84 * s, hy - 35 * s), (hx - 72 * s, hy - 108 * s), (hx - 20 * s, hy - 94 * s),
            (hx + 25 * s, hy - 114 * s), (hx + 82 * s, hy - 86 * s), (hx + 84 * s, hy - 32 * s),
            (hx + 52 * s, hy - 55 * s), (hx - 52 * s, hy - 55 * s),
        ]
        d.polygon(hair, fill=(*hair_col, 255))
        d.line(hair + [hair[0]], fill=INK, width=ow)

    # Jaw / Mouth
    if has_mask_jaw:
        d.rounded_rectangle([hx - 54 * s, hy + 18 * s, hx + 54 * s, hy + 76 * s], radius=int(16 * s), fill=(*skin, 255), outline=INK, width=max(3, int(4 * s)))
        d.line([(hx - 22 * s, hy + 50 * s), (hx, hy + 45 * s), (hx + 22 * s, hy + 50 * s)], fill=INK, width=max(3, int(5 * s)))
    elif has_teeth:
        d.chord([hx - 54 * s, hy + 16 * s, hx + 54 * s, hy + 66 * s], 0, 180, fill=(145, 18, 32, 255), outline=INK, width=max(3, int(4 * s)))
        for tx in range(-38, 39, 19):
            d.polygon([(hx + tx * s, hy + 38 * s), (hx + (tx + 9) * s, hy + 56 * s), (hx + (tx + 18) * s, hy + 38 * s)], fill=(255, 255, 255, 255), outline=INK)
    elif not has_full_mask:
        d.line([(hx - 22 * s, hy + 46 * s), (hx + 22 * s, hy + 46 * s)], fill=INK, width=max(3, int(5 * s)))

    # Eyes + optional glasses
    blink = 1.0 if (t % 3.4) > 0.12 else 0.15
    eh = 15 * s * blink * (0.7 if mode in ("closeup", "card") else 1.0)
    for side in (-1, 1):
        ex = hx + side * 32 * s
        ey = hy - 12 * s
        eye_poly = [(ex - side * 24 * s, ey - eh), (ex + side * 24 * s, ey - eh * 0.25), (ex + side * 14 * s, ey + eh * 0.75), (ex - side * 18 * s, ey + eh * 0.45)]
        d.polygon(eye_poly, fill=(*eye_col, 255))
        d.line(eye_poly + [eye_poly[0]], fill=INK, width=max(2, int(4 * s)))
        if has_glasses:
            d.rounded_rectangle([ex - 28 * s, ey - 20 * s, ex + 28 * s, ey + 20 * s], radius=int(6 * s), fill=(180, 225, 255, 65), outline=INK, width=max(3, int(4 * s)))
    if has_glasses:
        d.line([(hx - 6 * s, hy - 12 * s), (hx + 6 * s, hy - 12 * s)], fill=INK, width=max(3, int(4 * s)))

    frame.alpha_composite(layer)


def draw_player_card_frame(plan: dict, t: float, fonts: dict) -> Image.Image:
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    hud = plan["hud"]
    frame = build_scene_background(plan["bg_1"], blur=True)
    d = ImageDraw.Draw(frame)

    cw, ch = 1280, 740
    cx, cy = (W - cw) // 2, (H - ch) // 2
    d.rectangle([0, 0, W, H], fill=(4, 6, 12, 165))
    d.rectangle([cx, cy, cx + cw, cy + ch], fill=(10, 14, 24, 250), outline=(120, 175, 235, 255), width=6)
    d.rectangle([cx, cy, cx + cw, cy + 72], fill=(120, 175, 235, 255))
    d.text((cx + cw // 2 - 145, cy + 16), "PLAYER CARD", fill=(10, 14, 22, 255), font=fonts["lg"])

    px1, py1, px2, py2 = cx + 48, cy + 112, cx + 495, cy + ch - 52
    d.rectangle([px1, py1, px2, py2], fill=(20, 28, 48, 255), outline=(120, 175, 235, 255), width=4)
    portrait = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw_puppet(portrait, plan["hero"], accent, t, (px1 + px2) / 2, py2 + 390, 1.55, mode="card")
    frame.alpha_composite(portrait.crop((px1 + 4, py1 + 4, px2 - 4, py2 - 4)), (px1 + 4, py1 + 4))

    sx = cx + 545
    rows = [
        ("NAME:  ", str(plan["hero"].get("name", TOPIC.upper()))),
        ("TYPE:  ", str(hud.get("card_type", "HERO"))),
        ("ORIGIN:", str(hud.get("card_origin", "UNKNOWN"))),
        ("ALIAS: ", str(hud.get("card_alias", "CLASSIFIED"))),
    ]
    for idx, (k, v) in enumerate(rows):
        ry = cy + 128 + idx * 76
        d.text((sx, ry), k, fill=(150, 190, 235, 255), font=fonts["lg"])
        d.text((sx + 185, ry), v, fill=(245, 248, 255, 255), font=fonts["lg"])

    my = cy + 448
    d.text((sx, my), f"{hud.get('meter_label', 'POWER')}:", fill=(150, 190, 235, 255), font=fonts["lg"])
    bx = sx + 195
    d.rectangle([bx, my + 8, bx + 440, my + 42], outline=(230, 240, 255, 255), width=4)
    d.rectangle([bx + 6, my + 14, bx + 395, my + 36], fill=(*accent, 255))

    stamp = Image.new("RGBA", (480, 138), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stamp)
    sd.rounded_rectangle([8, 8, 472, 130], radius=14, fill=(135, 14, 22, 210), outline=(255, 65, 65, 255), width=8)
    sd.text((42, 38), str(hud.get("stamp_text", "HERO?")), fill=(255, 85, 85, 255), font=fonts["xl"])
    stamp = stamp.rotate(8, expand=True, resample=Image.BICUBIC)
    frame.alpha_composite(stamp, (sx + 25, cy + 515))
    return frame


def render_storyboard(plan: dict, out_path: str):
    fonts = load_fonts()
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    vignette = make_vignette()

    def finalize_panel(img: Image.Image, tag: str, title: str) -> Image.Image:
        img.alpha_composite(vignette)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 86], fill=(8, 10, 18, 225))
        d.line([0, 86, W, 86], fill=(*accent, 255), width=4)
        d.text((34, 22), f"{tag}  //  {title}", fill=(255, 255, 255, 255), font=fonts["lg"])
        return img.resize((760, 428), Image.LANCZOS)

    # Panel 1: Lead Hero
    p1 = build_scene_background(plan["bg_1"])
    draw_puppet(p1, plan["hero"], accent, 1.0, W * 0.68, H * 0.72, 1.18, mode="hero")
    d1 = ImageDraw.Draw(p1)
    d1.text((88, 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
    d1.text((88, 384), str(plan["hero"]["name"])[:14], fill=(255, 255, 255, 255), font=fonts["hero"])
    p1 = finalize_panel(p1, "01 HERO", plan["hero"]["name"])

    # Panel 2: Main Villain
    p2 = build_scene_background(plan["bg_2"])
    draw_puppet(p2, plan["villain"], accent, 1.2, W * 0.50, H * 0.74, 1.22, mode="hero")
    p2 = finalize_panel(p2, "02 VILLAIN", plan["villain"]["name"])

    # Panel 3: Side Character / Ally
    p3 = build_scene_background(plan["bg_1"], blur=True)
    draw_puppet(p3, plan["side_char"], accent, 0.8, W * 0.50, H * 0.74, 1.22, mode="hero")
    p3 = finalize_panel(p3, "03 SIDE CHAR", plan["side_char"]["name"])

    # Panel 4: Location 1
    p4 = build_scene_background(plan["bg_1"])
    p4 = finalize_panel(p4, "04 LOCATION 1", f"{plan['bg_1']['name']} ({plan['bg_1']['type'].upper()})")

    # Panel 5: Location 2
    p5 = build_scene_background(plan["bg_2"])
    p5 = finalize_panel(p5, "05 LOCATION 2", f"{plan['bg_2']['name']} ({plan['bg_2']['type'].upper()})")

    # Panel 6: Player Card HUD
    p6 = draw_player_card_frame(plan, 8.0, fonts)
    p6 = finalize_panel(p6, "06 HUD", "PLAYER CARD & STAMP")

    # Stitch 3x2 Storyboard Contact Sheet
    pad = 24
    header_h = 90
    sheet_w = pad * 4 + 760 * 3
    sheet_h = header_h + pad * 3 + 428 * 2
    sheet = Image.new("RGB", (sheet_w, sheet_h), (8, 10, 16))
    sd = ImageDraw.Draw(sheet)
    sd.text((pad, 24), f"BEHIND THE MASK // STORYBOARD: {plan.get('episode_title', TOPIC).upper()}", fill=(255, 255, 255), font=fonts["xl"])

    panels = [p1, p2, p3, p4, p5, p6]
    for idx, pnl in enumerate(panels):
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

    bg1 = build_scene_background(plan["bg_1"])
    bg2_blur = build_scene_background(plan["bg_2"], blur=True)
    card_static = draw_player_card_frame(plan, 8.0, fonts)

    rng = np.random.default_rng(7)
    rain_x = rng.integers(0, W, size=90)
    rain_y = rng.integers(0, H, size=90)
    rain_spd = rng.integers(28, 46, size=90)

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
        if t < 3.5:
            frame = bg1.copy()
            draw_puppet(frame, plan["hero"], accent, t, W * 0.69, H * 0.72, 1.18 + 0.05 * (t / 3.5), mode="hero")
            d = ImageDraw.Draw(frame)
            d.text((88, 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
            d.text((88, 384), str(plan["hero"]["name"])[:14], fill=(255, 255, 255, 255), font=fonts["hero"])
            d.text((92, 560), str(hud.get("location", "CITY • NIGHT")), fill=(220, 232, 248, 235), font=fonts["md"])
        elif t < 6.5:
            frame = bg2_blur.copy()
            flash = max(0.0, 1.0 - abs(t - 4.7) / 0.16) if 4.54 <= t <= 4.86 else 0.0
            draw_puppet(frame, plan["villain"], accent, t, W * 0.50, H * 1.32, 2.15 + 0.16 * ((t - 3.5) / 3.0), mode="closeup", flash=flash)
            d = ImageDraw.Draw(frame)
            d.rectangle([38, 34, 465, 96], fill=(10, 14, 24, 230), outline=(130, 175, 230, 235), width=3)
            d.text((62, 50), f"THREAT: {plan['villain']['name']}", fill=(*accent, 255), font=fonts["md"])
        else:
            frame = card_static.copy()

        rain = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rain)
        for i in range(len(rain_x)):
            rx = int((rain_x[i] - f * 7) % W)
            ry = int((rain_y[i] + f * rain_spd[i]) % H)
            rd.line([rx, ry, rx - 9, ry + 28], fill=(195, 220, 255, 72), width=2)
        frame.alpha_composite(rain)
        frame.alpha_composite(vignette)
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
                    f"6-Panel Storyboard: {TOPIC}\n"
                    "Tap Give Feedback to tweak any panel (e.g. 'make panel 2 villain look darker, panel 5 a lab'), "
                    "or tap Render 10s Motion Test."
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
                "caption": f"10s Motion Test: {TOPIC}\nTap Approve or Give Feedback to tweak it.",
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