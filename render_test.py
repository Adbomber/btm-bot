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


def get_visual_plan(topic: str, feedback: str) -> dict:
    prompt = (
        f"Create a Story Arcade 2D cartoon puppet config JSON for: {topic}.\n"
        f"Apply this user feedback if any: {feedback or 'None'}\n"
        "Return ONLY valid JSON with these exact keys:\n"
        '{"name": "BATMAN", "location": "GOTHAM • NIGHT", "stage_badge": "STAGE • GOTHAM", '
        '"status_text": "WATCHING", "card_type": "VIGILANTE", "card_origin": "CRIME ALLEY", '
        '"card_alias": "BRUCE WAYNE", "meter_label": "FEAR", "stamp_text": "HERO?", '
        '"sky_top": "#070b18", "sky_bottom": "#19223d", "accent_color": "#f5c542", '
        '"suit_primary": "#2f3644", "suit_secondary": "#161a24", "skin_color": "#e4bca0", '
        '"eye_color": "#ffffff", "belt_color": "#e5b535", '
        '"has_cape": true, "has_ears": true, "has_mask_jaw": true, '
        '"has_teeth": false, "has_tendrils": false, "has_gauntlet_fins": true}'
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
            "hero": ImageFont.truetype(bold, 146),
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
    alpha = np.clip((dist - 0.52) / 0.85, 0.0, 1.0) ** 1.6 * 195
    arr = np.zeros((H, W, 4), dtype=np.uint8)
    arr[:, :, 3] = alpha.astype(np.uint8)
    return Image.fromarray(arr, mode="RGBA")


def make_sky_and_cities(cfg: dict):
    top = np.array(hex_to_rgb(cfg.get("sky_top", "#070b18"), (7, 11, 24)), dtype=np.float32)
    bot = np.array(hex_to_rgb(cfg.get("sky_bottom", "#19223d"), (25, 34, 61)), dtype=np.float32)
    t = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t) + bot * t).astype(np.uint8)
    sky = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")

    # Soft atmospheric moon glow
    moon_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    md = ImageDraw.Draw(moon_layer)
    mx, my = int(W * 0.78), int(H * 0.22)
    for r, a in [(240, 22), (160, 40), (105, 75), (68, 225)]:
        md.ellipse([mx - r, my - r, mx + r, my + r], fill=(225, 236, 255, a))
    moon_layer = moon_layer.filter(ImageFilter.GaussianBlur(radius=6))
    sky.alpha_composite(moon_layer)

    accent = hex_to_rgb(cfg.get("accent_color", "#f5c542"))

    def build_city(seed, min_h, max_h, col, win_a, blur_r):
        lw = int(W * 1.35)
        img = Image.new("RGBA", (lw, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        rng = np.random.default_rng(seed)
        x = 0
        while x < lw:
            bw = int(rng.integers(85, 195))
            bh = int(rng.integers(min_h, max_h))
            ty = H - bh
            # Building body + 2.5D dark side
            d.rectangle([x, ty, x + bw, H], fill=col, outline=INK, width=4)
            side_c = (max(0, col[0] - 8), max(0, col[1] - 8), max(0, col[2] - 8), 255)
            d.rectangle([x + bw - 26, ty, x + bw, H], fill=side_c)
            # Rooftop water tower / antenna silhouette
            if rng.random() > 0.65:
                ax = x + bw // 2
                d.line([ax, ty, ax, ty - 55], fill=col, width=5)
                d.ellipse([ax - 5, ty - 60, ax + 5, ty - 50], fill=(255, 65, 65, 220))
            # Lit windows
            if win_a > 0:
                for wy in range(ty + 26, H - 40, 38):
                    for wx in range(x + 16, x + bw - 36, 30):
                        if rng.random() > 0.60:
                            d.rectangle([wx, wy, wx + 13, wy + 19], fill=(*accent, win_a))
            x += bw - 8
        if blur_r > 0:
            img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        return img

    far_city = build_city(12, 260, 540, (20, 26, 44, 255), 55, blur_r=4)
    near_city = build_city(33, 150, 370, (12, 15, 26, 255), 135, blur_r=2)
    near_city_blur = near_city.filter(ImageFilter.GaussianBlur(radius=8))
    return sky, far_city, near_city, near_city_blur


def draw_thick_limb(d: ImageDraw.Draw, p1, p2, w1: float, w2: float, fill_rgb: tuple, shade_rgb: tuple, ow: int):
    """Tapered thick-outlined Story Arcade cartoon limb segment."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length, dx / length
    r1, r2 = w1 / 2, w2 / 2

    # Outline pass
    or1, or2 = r1 + ow, r2 + ow
    d.ellipse([x1 - or1, y1 - or1, x1 + or1, y1 + or1], fill=INK)
    d.ellipse([x2 - or2, y2 - or2, x2 + or2, y2 + or2], fill=INK)
    d.polygon([
        (x1 + nx * or1, y1 + ny * or1),
        (x2 + nx * or2, y2 + ny * or2),
        (x2 - nx * or2, y2 - ny * or2),
        (x1 - nx * or1, y1 - ny * or1),
    ], fill=INK)

    # Main fill pass
    d.ellipse([x1 - r1, y1 - r1, x1 + r1, y1 + r1], fill=(*fill_rgb, 255))
    d.ellipse([x2 - r2, y2 - r2, x2 + r2, y2 + r2], fill=(*fill_rgb, 255))
    d.polygon([
        (x1 + nx * r1, y1 + ny * r1),
        (x2 + nx * r2, y2 + ny * r2),
        (x2 - nx * r2, y2 - ny * r2),
        (x1 - nx * r1, y1 - ny * r1),
    ], fill=(*fill_rgb, 255))

    # Inner cel-shadow strip on right/bottom side
    d.polygon([
        (x1 + nx * (r1 * 0.15), y1 + ny * (r1 * 0.15)),
        (x2 + nx * (r2 * 0.15), y2 + ny * (r2 * 0.15)),
        (x2 - nx * r2, y2 - ny * r2),
        (x1 - nx * r1, y1 - ny * r1),
    ], fill=(*shade_rgb, 150))


def draw_puppet(
    frame: Image.Image,
    cfg: dict,
    t: float,
    cx: float,
    cy: float,
    scale: float,
    mode: str = "hero",
    flash: float = 0.0,
):
    """Detailed Story Arcade blocky-cartoon puppet with neck, armor plates, pouches, gauntlets & gloss."""
    suit1 = hex_to_rgb(cfg.get("suit_primary", "#2f3644"), (47, 54, 68))
    suit2 = hex_to_rgb(cfg.get("suit_secondary", "#161a24"), (22, 26, 36))
    skin = hex_to_rgb(cfg.get("skin_color", "#e4bca0"), (228, 188, 160))
    eye_col = hex_to_rgb(cfg.get("eye_color", "#ffffff"), (255, 255, 255))
    accent = hex_to_rgb(cfg.get("accent_color", "#f5c542"), (245, 197, 66))
    belt = hex_to_rgb(cfg.get("belt_color", "#e5b535"), (229, 181, 53))

    has_cape = bool(cfg.get("has_cape", True))
    has_ears = bool(cfg.get("has_ears", True))
    has_mask_jaw = bool(cfg.get("has_mask_jaw", True))
    has_teeth = bool(cfg.get("has_teeth", False))
    has_tendrils = bool(cfg.get("has_tendrils", False))
    has_fins = bool(cfg.get("has_gauntlet_fins", True))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    s = scale
    ow = max(4, int(6 * s))

    breath = math.sin(t * 3.1) * 7 * s
    sway = math.sin(t * 1.5) * 4 * s
    px = cx + sway
    py = cy + breath

    # 1. Animated Cape (with scalloped hem + inner fold shading)
    if has_cape:
        w1 = math.sin(t * 4.8) * 26 * s
        w2 = math.cos(t * 3.9) * 20 * s
        cape = [
            (px - 115 * s, py - 242 * s),
            (px + 115 * s, py - 242 * s),
            (px + 235 * s + w1, py + 195 * s),
            (px + 145 * s + w2, py + 158 * s),
            (px + 65 * s + w1 * 0.5, py + 200 * s),
            (px, py + 165 * s),
            (px - 65 * s + w2 * 0.5, py + 200 * s),
            (px - 145 * s + w1, py + 158 * s),
            (px - 235 * s + w2, py + 195 * s),
        ]
        d.polygon(cape, fill=(*suit2, 255))
        # Subtle cape fold highlight lines
        d.line([(px - 95 * s, py - 220 * s), (px - 165 * s + w2 * 0.7, py + 150 * s)], fill=(60, 72, 96, 130), width=max(2, int(4 * s)))
        d.line([(px + 95 * s, py - 220 * s), (px + 165 * s + w1 * 0.7, py + 150 * s)], fill=(8, 10, 14, 180), width=max(2, int(4 * s)))
        d.line(cape + [cape[0]], fill=INK, width=ow)

    if has_tendrils:
        for side in (-1, 1):
            tx = px + side * 105 * s
            ty = py - 200 * s
            wx = tx + side * (110 + math.sin(t * 6 + side) * 35) * s
            wy = ty - (85 + math.cos(t * 5) * 30) * s
            draw_thick_limb(d, (tx, ty), (wx, wy), 24 * s, 10 * s, suit2, (5, 5, 8), ow)

    # 2. Legs (heroic wide stance)
    if mode == "hero":
        for side in (-1, 1):
            hip = (px + side * 52 * s, py + 25 * s)
            knee = (px + side * 66 * s, py + 140 * s)
            foot = (px + side * 72 * s, py + 250 * s)
            draw_thick_limb(d, hip, knee, 60 * s, 48 * s, suit1, suit2, ow)
            draw_thick_limb(d, knee, foot, 48 * s, 44 * s, suit2, (8, 10, 15), ow)

    # 3. Heroic V-Tapered Torso (with chest armor plates + collar + shadow)
    torso = [
        (px - 122 * s, py - 238 * s),
        (px + 122 * s, py - 238 * s),
        (px + 94 * s, py + 32 * s),
        (px - 94 * s, py + 32 * s),
    ]
    d.polygon(torso, fill=(*suit1, 255))
    # Right-side cel shadow
    d.polygon([
        (px + 16 * s, py - 238 * s),
        (px + 122 * s, py - 238 * s),
        (px + 94 * s, py + 32 * s),
        (px + 10 * s, py + 32 * s),
    ], fill=(*suit2, 165))
    # Left rim highlight (boosted on lightning flash)
    rim_a = int(170 + 85 * flash)
    d.line([(px - 116 * s, py - 232 * s), (px - 90 * s, py + 26 * s)], fill=(210, 230, 255, rim_a), width=max(3, int(6 * s)))
    # Chest armor plate & ab linework
    d.line([(px - 88 * s, py - 128 * s), (px, py - 114 * s), (px + 88 * s, py - 128 * s)], fill=INK, width=max(2, int(4 * s)))
    d.line([(px, py - 114 * s), (px, py - 25 * s)], fill=(12, 15, 22, 170), width=max(2, int(3 * s)))
    d.line([(px - 46 * s, py - 78 * s), (px + 46 * s, py - 78 * s)], fill=(12, 15, 22, 150), width=max(2, int(3 * s)))
    d.line([(px - 40 * s, py - 46 * s), (px + 40 * s, py - 46 * s)], fill=(12, 15, 22, 150), width=max(2, int(3 * s)))
    d.line(torso + [torso[0]], fill=INK, width=ow)

    # Cowl shoulder mantle / collar drape over upper chest
    if has_cape:
        mantle = [
            (px - 126 * s, py - 238 * s),
            (px + 126 * s, py - 238 * s),
            (px + 98 * s, py - 190 * s),
            (px, py - 208 * s),
            (px - 98 * s, py - 190 * s),
        ]
        d.polygon(mantle, fill=(*suit2, 255))
        d.line(mantle + [mantle[0]], fill=INK, width=ow)

    # Sharp Chest Emblem (Bat / Hero crest)
    em = [
        (px, py - 184 * s),
        (px + 12 * s, py - 172 * s),
        (px + 34 * s, py - 180 * s),
        (px + 68 * s, py - 160 * s),
        (px + 44 * s, py - 144 * s),
        (px + 20 * s, py - 148 * s),
        (px, py - 130 * s),
        (px - 20 * s, py - 148 * s),
        (px - 44 * s, py - 144 * s),
        (px - 68 * s, py - 160 * s),
        (px - 34 * s, py - 180 * s),
        (px - 12 * s, py - 172 * s),
    ]
    d.polygon(em, fill=(*suit2, 255))
    d.line(em + [em[0]], fill=(*accent, 210), width=max(2, int(3 * s)))

    # Segmented Utility Belt with Pouches
    d.rectangle([px - 95 * s, py - 14 * s, px + 95 * s, py + 22 * s], fill=(*belt, 255), outline=INK, width=ow)
    for pouch_x in (-70, -40, 40, 70):
        d.rounded_rectangle(
            [px + (pouch_x - 12) * s, py - 18 * s, px + (pouch_x + 12) * s, py + 25 * s],
            radius=int(4 * s),
            fill=(*belt, 255),
            outline=INK,
            width=max(2, int(4 * s)),
        )
    # Center buckle
    d.rounded_rectangle(
        [px - 22 * s, py - 20 * s, px + 22 * s, py + 26 * s],
        radius=int(5 * s),
        fill=(*accent, 255),
        outline=INK,
        width=max(3, int(4 * s)),
    )

    # 4. Heroic Muscular Arms (Hanging powerfully at sides with clenched fists & gauntlet fins!)
    for side in (-1, 1):
        sh = (px + side * 124 * s, py - 210 * s)
        # Outward heroic shoulder angle + slight breath sway
        a1 = math.radians(90 - side * (16 + math.sin(t * 2.8) * 3))
        el = (sh[0] + math.cos(a1) * 112 * s, sh[1] + math.sin(a1) * 112 * s)
        a2 = math.radians(90 - side * (4 - math.sin(t * 2.8) * 3))
        hd = (el[0] + math.cos(a2) * 102 * s, el[1] + math.sin(a2) * 102 * s)

        # Upper arm (muscular) + Forearm (gauntlet)
        draw_thick_limb(d, sh, el, 54 * s, 44 * s, suit1, suit2, ow)
        draw_thick_limb(d, el, hd, 44 * s, 36 * s, suit2, (6, 8, 12), ow)

        # Gauntlet spikes/fins on outer edge
        if has_fins:
            for k in (0.3, 0.55, 0.8):
                fx = el[0] + (hd[0] - el[0]) * k + side * 18 * s
                fy = el[1] + (hd[1] - el[1]) * k
                fin = [(fx, fy - 8 * s), (fx + side * 18 * s, fy - 2 * s), (fx, fy + 10 * s)]
                d.polygon(fin, fill=(*suit2, 255), outline=INK)

        # Clenched fist with knuckle lines
        fr = 24 * s
        d.rounded_rectangle(
            [hd[0] - fr, hd[1] - fr * 0.8, hd[0] + fr, hd[1] + fr * 1.1],
            radius=int(10 * s),
            fill=(*suit2, 255),
            outline=INK,
            width=ow,
        )
        d.line([(hd[0] - fr * 0.5, hd[1] + fr * 0.4), (hd[0] + fr * 0.5, hd[1] + fr * 0.4)], fill=INK, width=max(2, int(3 * s)))

    # 5. Proper Neck (Eliminates the floating Lego head look!)
    neck_box = [px - 36 * s, py - 285 * s, px + 36 * s, py - 218 * s]
    d.rounded_rectangle(neck_box, radius=int(12 * s), fill=(*suit2, 255), outline=INK, width=ow)

    # 6. Blocky-Cartoon Hero Head (Story Arcade signature with brow ridge & specular gloss)
    hy = py - 352 * s + math.sin(t * 3.1 - 0.5) * 4 * s
    hx = px
    head_box = [hx - 78 * s, hy - 84 * s, hx + 78 * s, hy + 80 * s]
    d.rounded_rectangle(head_box, radius=int(30 * s), fill=(*suit2, 255), outline=INK, width=ow)

    # Subtle right-side head shadow + glossy white forehead specular highlight
    d.rounded_rectangle([hx + 18 * s, hy - 78 * s, hx + 72 * s, hy + 74 * s], radius=int(20 * s), fill=(8, 10, 15, 130))
    d.rounded_rectangle(head_box, radius=int(30 * s), fill=None, outline=INK, width=ow)
    d.arc([hx - 60 * s, hy - 68 * s, hx + 8 * s, hy - 22 * s], 195, 285, fill=(230, 240, 255, int(130 + 90 * flash)), width=max(3, int(6 * s)))

    # Pointed Cowl Ears
    if has_ears:
        for side in (-1, 1):
            ear = [
                (hx + side * 74 * s, hy - 48 * s),
                (hx + side * 78 * s, hy - 158 * s),
                (hx + side * 34 * s, hy - 80 * s),
            ]
            d.polygon(ear, fill=(*suit2, 255))
            d.line(ear + [ear[0]], fill=INK, width=ow)

    # Jaw / Expression
    if has_mask_jaw:
        jaw = [hx - 54 * s, hy + 18 * s, hx + 54 * s, hy + 76 * s]
        d.rounded_rectangle(jaw, radius=int(16 * s), fill=(*skin, 255), outline=INK, width=max(3, int(4 * s)))
        # Chin crease shadow
        d.line([(hx - 14 * s, hy + 64 * s), (hx + 14 * s, hy + 64 * s)], fill=(165, 125, 105, 180), width=max(2, int(3 * s)))
        # Mouth expression
        if mode in ("closeup", "card"):
            d.line([(hx - 24 * s, hy + 52 * s), (hx, hy + 44 * s), (hx + 24 * s, hy + 52 * s)], fill=INK, width=max(3, int(5 * s)))
        else:
            d.line([(hx - 20 * s, hy + 50 * s), (hx + 20 * s, hy + 50 * s)], fill=INK, width=max(3, int(5 * s)))
    elif has_teeth:
        mouth = [hx - 54 * s, hy + 16 * s, hx + 54 * s, hy + 64 * s]
        d.chord(mouth, 0, 180, fill=(135, 18, 32, 255), outline=INK, width=max(3, int(4 * s)))
        for tx in range(-38, 39, 19):
            d.polygon(
                [(hx + tx * s, hy + 38 * s), (hx + (tx + 9) * s, hy + 56 * s), (hx + (tx + 18) * s, hy + 38 * s)],
                fill=(255, 255, 255, 255),
                outline=INK,
            )

    # 7. Intense Expressive Cartoon Eyes (Blink + Narrow + Glow)
    blink = 1.0 if (t % 3.4) > 0.12 else 0.15
    narrow = 0.68 if mode in ("closeup", "card") else 1.0
    eh = 16 * s * blink * narrow
    for side in (-1, 1):
        ex = hx + side * 32 * s
        ey = hy - 12 * s
        # Eye glow aura in close-up/card
        if mode in ("closeup", "card"):
            d.ellipse([ex - 30 * s, ey - 18 * s, ex + 30 * s, ey + 18 * s], fill=(*eye_col, int(75 + 80 * flash)))
        eye_poly = [
            (ex - side * 26 * s, ey - eh),
            (ex + side * 26 * s, ey - eh * 0.25),
            (ex + side * 14 * s, ey + eh * 0.75),
            (ex - side * 18 * s, ey + eh * 0.45),
        ]
        d.polygon(eye_poly, fill=(*eye_col, 255))
        d.line(eye_poly + [eye_poly[0]], fill=INK, width=max(2, int(4 * s)))
        # Angry brow furrow line above eyes
        d.line(
            [(ex - side * 26 * s, ey - eh - 6 * s), (ex + side * 20 * s, ey - eh * 0.4 - 4 * s)],
            fill=INK,
            width=max(3, int(5 * s)),
        )

    frame.alpha_composite(layer)


def draw_hud(frame: Image.Image, cfg: dict, t: float, fonts: dict):
    accent = hex_to_rgb(cfg.get("accent_color", "#f5c542"))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # SHOT 1 (0:00 - 3.5s): Big Story Arcade Intro Title on Left
    if t < 3.5:
        slide = min(1.0, t / 0.45)
        ease = 1 - (1 - slide) ** 3
        tx = int(88 - (1 - ease) * 420)
        d.text((tx, 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
        name = str(cfg.get("name", TOPIC.upper()))[:14]
        d.text((tx + 8, 392), name, fill=(0, 0, 0, 210), font=fonts["hero"])
        d.text((tx, 384), name, fill=(255, 255, 255, 255), font=fonts["hero"])
        d.text((tx + 4, 560), str(cfg.get("location", "CITY • NIGHT")), fill=(220, 232, 248, 235), font=fonts["md"])

    # SHOT 2 (3.5s - 6.5s): Story Arcade STATUS + STAGE badges
    elif t < 6.5:
        d.rectangle([38, 34, 445, 96], fill=(10, 14, 24, 230), outline=(130, 175, 230, 235), width=3)
        d.text((62, 50), f"STATUS: {cfg.get('status_text', 'ACTIVE')}", fill=(*accent, 255), font=fonts["md"])
        d.rectangle([W - 475, 34, W - 38, 96], fill=(10, 14, 24, 230), outline=(130, 175, 230, 235), width=3)
        d.text((W - 450, 50), str(cfg.get("stage_badge", "STAGE • CITY")), fill=(235, 245, 255, 255), font=fonts["md"])

    # SHOT 3 (6.5s - 10.0s): Story Arcade PLAYER CARD Popup
    else:
        dt = t - 6.5
        slide = min(1.0, dt / 0.35)
        ease = 1 - (1 - slide) ** 3
        cw, ch = 1280, 740
        cx = (W - cw) // 2
        cy = int((H - ch) // 2 + (1 - ease) * 320)

        d.rectangle([0, 0, W, H], fill=(4, 6, 12, 165))
        d.rectangle([cx, cy, cx + cw, cy + ch], fill=(10, 14, 24, 250), outline=(120, 175, 235, 255), width=6)
        d.rectangle([cx, cy, cx + cw, cy + 72], fill=(120, 175, 235, 255))
        d.text((cx + cw // 2 - 145, cy + 16), "PLAYER CARD", fill=(10, 14, 22, 255), font=fonts["lg"])

        # Portrait box with dramatic backlit backdrop + tight head-and-shoulders close-up
        px1, py1, px2, py2 = cx + 48, cy + 112, cx + 495, cy + ch - 52
        d.rectangle([px1, py1, px2, py2], fill=(20, 28, 48, 255), outline=(120, 175, 235, 255), width=4)
        # Subtle glow circle behind portrait head
        pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2 - 20
        d.ellipse([pcx - 160, pcy - 160, pcx + 160, pcy + 160], fill=(*accent, 42))

        portrait = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_puppet(portrait, cfg, t, (px1 + px2) / 2, py2 + 390, 1.55, mode="card")
        cropped = portrait.crop((px1 + 4, py1 + 4, px2 - 4, py2 - 4))
        overlay.alpha_composite(cropped, (px1 + 4, py1 + 4))

        # Crisp stat rows
        sx = cx + 545
        rows = [
            ("NAME:  ", str(cfg.get("name", TOPIC.upper()))),
            ("TYPE:  ", str(cfg.get("card_type", "HERO"))),
            ("ORIGIN:", str(cfg.get("card_origin", "UNKNOWN"))),
            ("ALIAS: ", str(cfg.get("card_alias", "CLASSIFIED"))),
        ]
        for idx, (k, v) in enumerate(rows):
            ry = cy + 128 + idx * 76
            d.text((sx, ry), k, fill=(150, 190, 235, 255), font=fonts["lg"])
            d.text((sx + 185, ry), v, fill=(245, 248, 255, 255), font=fonts["lg"])

        # Segmented animated meter bar
        my = cy + 448
        d.text((sx, my), f"{cfg.get('meter_label', 'POWER')}:", fill=(150, 190, 235, 255), font=fonts["lg"])
        bx = sx + 195
        d.rectangle([bx, my + 8, bx + 440, my + 42], outline=(230, 240, 255, 255), width=4)
        fill_w = int(428 * min(1.0, max(0.15, (dt - 0.2) / 0.8)))
        d.rectangle([bx + 6, my + 14, bx + 6 + fill_w, my + 36], fill=(*accent, 255))

        # Clean double-bordered angled red stamp (positioned cleanly below meter)
        if t >= 7.35:
            st = t - 7.35
            sc = 1.42 - 0.42 * min(1.0, st / 0.12)
            stamp = Image.new("RGBA", (480, 138), (0, 0, 0, 0))
            sd = ImageDraw.Draw(stamp)
            sd.rounded_rectangle([8, 8, 472, 130], radius=14, fill=(135, 14, 22, 210), outline=(255, 65, 65, 255), width=8)
            sd.rounded_rectangle([18, 18, 462, 120], radius=10, fill=None, outline=(255, 95, 95, 200), width=3)
            sd.text((42, 38), str(cfg.get("stamp_text", "HERO?")), fill=(255, 85, 85, 255), font=fonts["xl"])
            stamp = stamp.resize((int(480 * sc), int(138 * sc)), Image.BILINEAR)
            stamp = stamp.rotate(8, expand=True, resample=Image.BICUBIC)
            overlay.alpha_composite(stamp, (sx + 25, cy + 515))

    # Very subtle CRT scanlines (keeps PLAYER CARD crisp)
    for sy in range(0, H, 8):
        d.line([0, sy, W, sy], fill=(0, 0, 0, 18), width=1)

    frame.alpha_composite(overlay)


def render_video(cfg: dict, out_path: str):
    sky, far_city, near_city, near_city_blur = make_sky_and_cities(cfg)
    vignette = make_vignette()
    fonts = load_fonts()

    rng = np.random.default_rng(7)
    rain_x = rng.integers(0, W, size=95)
    rain_y = rng.integers(0, H, size=95)
    rain_spd = rng.integers(28, 46, size=95)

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
        frame.alpha_composite(far_city, (-int(t * 12), 0))

        # Sweeping volumetric searchlight beam
        beam = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        bd = ImageDraw.Draw(beam)
        bx = int(W * 0.35 + math.sin(t * 1.1) * 320)
        bd.polygon([(W * 0.30, H), (bx - 110, 0), (bx + 110, 0)], fill=(210, 228, 255, 24))
        frame.alpha_composite(beam)

        # Sharp-ish city for Shot 1, heavily blurred city for Close-Up & Card
        city_layer = near_city if t < 3.5 else near_city_blur
        frame.alpha_composite(city_layer, (-int(t * 28), 0))

        # Subtle lightning flash during Shot 2 close-up (t = 4.6 - 4.85s)
        flash = max(0.0, 1.0 - abs(t - 4.7) / 0.16) if 4.54 <= t <= 4.86 else 0.0
        if flash > 0:
            fl = Image.new("RGBA", (W, H), (220, 235, 255, int(75 * flash)))
            frame.alpha_composite(fl)

        # 3-Shot Story Arcade Choreography
        if t < 3.5:
            # Shot 1: Wide Hero Intro (strong stance on right, big title on left)
            zoom = 1.18 + 0.05 * (t / 3.5)
            draw_puppet(frame, cfg, t, W * 0.69, H * 0.72, zoom, mode="hero")
        elif t < 6.5:
            # Shot 2: Tight Dramatic Head-and-Shoulders Close-Up (slow push-in + lightning)
            zoom = 2.25 + 0.18 * ((t - 3.5) / 3.0)
            draw_puppet(frame, cfg, t, W * 0.50, H * 1.38, zoom, mode="closeup", flash=flash)
        else:
            # Shot 3: Dimmed hero behind PLAYER CARD
            draw_puppet(frame, cfg, t, W * 0.50, H * 0.80, 1.25, mode="hero")

        # Slanted rain
        rain = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rain)
        for i in range(len(rain_x)):
            rx = int((rain_x[i] - f * 7) % W)
            ry = int((rain_y[i] + f * rain_spd[i]) % H)
            rd.line([rx, ry, rx - 9, ry + 28], fill=(195, 220, 255, 78), width=2)
        frame.alpha_composite(rain)

        # Edge vignette for cinematic depth
        frame.alpha_composite(vignette)

        # Camera shake when stamp slams on PLAYER CARD
        if 7.35 <= t <= 7.55:
            sx = int(math.sin(f * 2.7) * 12)
            sy = int(math.cos(f * 3.1) * 9)
            shaken = Image.new("RGBA", (W, H), (0, 0, 0, 255))
            shaken.paste(frame, (sx, sy))
            frame = shaken

        draw_hud(frame, cfg, t, fonts)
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
                "caption": f"10s Story Arcade V2 Test: {TOPIC}\nTap Approve or Give Feedback to tweak it.",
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