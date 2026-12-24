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
INK = (12, 14, 20, 255)


def send_telegram_error(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": f"Render error: {msg}"}, timeout=20)


def hex_to_rgb(h: str, default=(255, 196, 46)) -> tuple[int, int, int]:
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
        '"sky_top": "#090d1c", "sky_bottom": "#1c2440", "accent_color": "#f5c542", '
        '"suit_primary": "#2b303a", "suit_secondary": "#181c24", "skin_color": "#e6bfa0", '
        '"eye_color": "#ffffff", "belt_color": "#e0b030", '
        '"has_cape": true, "has_ears": true, "has_mask_jaw": true, "has_teeth": false, "has_tendrils": false}'
    )
    resp = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return json.loads(resp.text)


def load_fonts():
    paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ]
    bold = paths[0]
    mono = paths[1]
    try:
        return {
            "hero": ImageFont.truetype(bold, 138),
            "xl": ImageFont.truetype(mono, 54),
            "lg": ImageFont.truetype(mono, 38),
            "md": ImageFont.truetype(mono, 28),
            "sm": ImageFont.truetype(mono, 22),
        }
    except Exception:
        d = ImageFont.load_default()
        return {"hero": d, "xl": d, "lg": d, "md": d, "sm": d}


def make_sky_and_city(cfg: dict) -> tuple[Image.Image, Image.Image, Image.Image]:
    top = np.array(hex_to_rgb(cfg.get("sky_top", "#090d1c"), (9, 13, 28)), dtype=np.float32)
    bot = np.array(hex_to_rgb(cfg.get("sky_bottom", "#1c2440"), (28, 36, 64)), dtype=np.float32)
    t = np.linspace(0, 1, H)[:, None, None]
    grad = (top * (1 - t) + bot * t).astype(np.uint8)
    sky = Image.fromarray(np.repeat(grad, W, axis=1)).convert("RGBA")

    # Moon glow
    gd = ImageDraw.Draw(sky)
    mx, my = int(W * 0.78), int(H * 0.24)
    gd.ellipse([mx - 70, my - 70, mx + 70, my + 70], fill=(240, 245, 255, 220))

    accent = hex_to_rgb(cfg.get("accent_color", "#f5c542"))

    def city(seed, min_h, max_h, col, win_a):
        lw = int(W * 1.35)
        img = Image.new("RGBA", (lw, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        rng = np.random.default_rng(seed)
        x = 0
        while x < lw:
            bw = int(rng.integers(85, 190))
            bh = int(rng.integers(min_h, max_h))
            ty = H - bh
            d.rectangle([x, ty, x + bw, H], fill=col, outline=INK, width=4)
            if win_a > 0:
                for wy in range(ty + 26, H - 40, 38):
                    for wx in range(x + 18, x + bw - 26, 30):
                        if rng.random() > 0.58:
                            d.rectangle([wx, wy, wx + 14, wy + 20], fill=(*accent, win_a))
            x += bw - 8
        return img

    far = city(12, 240, 520, (20, 25, 42, 255), 65)
    near = city(33, 140, 360, (12, 15, 26, 255), 145)
    return sky, far, near


def draw_thick_limb(d: ImageDraw.Draw, p1, p2, width: int, fill_rgb: tuple):
    """Draws a Story Arcade style thick-outlined capsule limb segment."""
    x1, y1 = p1
    x2, y2 = p2
    dx, dy = x2 - x1, y2 - y1
    length = max(1.0, math.hypot(dx, dy))
    nx, ny = -dy / length * (width / 2), dx / length * (width / 2)
    poly = [(x1 + nx, y1 + ny), (x2 + nx, y2 + ny), (x2 - nx, y2 - ny), (x1 - nx, y1 - ny)]
    r = width / 2
    # Black outline pass
    ow = 6
    d.ellipse([x1 - r - ow, y1 - r - ow, x1 + r + ow, y1 + r + ow], fill=INK)
    d.ellipse([x2 - r - ow, y2 - r - ow, x2 + r + ow, y2 + r + ow], fill=INK)
    onx, ony = -dy / length * (r + ow), dx / length * (r + ow)
    opoly = [(x1 + onx, y1 + ony), (x2 + onx, y2 + ony), (x2 - onx, y2 - ony), (x1 - onx, y1 - ony)]
    d.polygon(opoly, fill=INK)
    # Fill pass
    d.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=(*fill_rgb, 255))
    d.ellipse([x2 - r, y2 - r, x2 + r, y2 + r], fill=(*fill_rgb, 255))
    d.polygon(poly, fill=(*fill_rgb, 255))


def draw_puppet(frame: Image.Image, cfg: dict, t: float, cx: float, cy: float, scale: float, action: str = "idle"):
    """Draws an articulated Story Arcade blocky-cartoon puppet with moving limbs & face."""
    suit1 = hex_to_rgb(cfg.get("suit_primary", "#2b303a"), (43, 48, 58))
    suit2 = hex_to_rgb(cfg.get("suit_secondary", "#181c24"), (24, 28, 36))
    skin = hex_to_rgb(cfg.get("skin_color", "#e6bfa0"), (230, 191, 160))
    eye_col = hex_to_rgb(cfg.get("eye_color", "#ffffff"), (255, 255, 255))
    accent = hex_to_rgb(cfg.get("accent_color", "#f5c542"), (245, 197, 66))
    belt = hex_to_rgb(cfg.get("belt_color", "#e0b030"), (224, 176, 48))

    has_cape = bool(cfg.get("has_cape", True))
    has_ears = bool(cfg.get("has_ears", True))
    has_mask_jaw = bool(cfg.get("has_mask_jaw", True))
    has_teeth = bool(cfg.get("has_teeth", False))
    has_tendrils = bool(cfg.get("has_tendrils", False))

    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    s = scale
    ow = max(4, int(6 * s))

    # Breathing & subtle weight shift
    breath = math.sin(t * 3.4) * 8 * s
    sway = math.sin(t * 1.7) * 6 * s
    px = cx + sway
    py = cy + breath

    # 1. Animated Cape or Tendrils behind body
    if has_cape:
        w1 = math.sin(t * 5.2) * 28 * s
        w2 = math.cos(t * 4.1) * 22 * s
        cape = [
            (px - 105 * s, py - 240 * s),
            (px + 105 * s, py - 240 * s),
            (px + 215 * s + w1, py + 185 * s),
            (px + 85 * s + w2, py + 155 * s),
            (px, py + 195 * s),
            (px - 85 * s + w1, py + 155 * s),
            (px - 215 * s + w2, py + 185 * s),
        ]
        d.polygon(cape, fill=(*suit2, 255))
        d.line(cape + [cape[0]], fill=INK, width=ow)

    if has_tendrils:
        for side in (-1, 1):
            tx = px + side * 95 * s
            ty = py - 190 * s
            wx = tx + side * (95 + math.sin(t * 6 + side) * 35) * s
            wy = ty - (80 + math.cos(t * 5) * 30) * s
            draw_thick_limb(d, (tx, ty), (wx, wy), int(22 * s), suit2)

    # 2. Articulated Legs
    for side in (-1, 1):
        hip = (px + side * 46 * s, py + 25 * s)
        knee = (px + side * 54 * s, py + 135 * s)
        foot = (px + side * 50 * s, py + 235 * s)
        draw_thick_limb(d, hip, knee, int(52 * s), suit1)
        draw_thick_limb(d, knee, foot, int(46 * s), suit2)

    # 3. Blocky Rounded Torso (Story Arcade style)
    torso_box = [px - 98 * s, py - 245 * s, px + 98 * s, py + 45 * s]
    d.rounded_rectangle(torso_box, radius=int(36 * s), fill=(*suit1, 255), outline=INK, width=ow)
    # Cel-shaded right side shadow
    d.rounded_rectangle(
        [px + 22 * s, py - 240 * s, px + 94 * s, py + 40 * s],
        radius=int(24 * s),
        fill=(*suit2, 175),
    )
    # Re-stroke torso outline cleanly
    d.rounded_rectangle(torso_box, radius=int(36 * s), fill=None, outline=INK, width=ow)

    # Chest emblem
    em = [
        (px, py - 185 * s),
        (px + 54 * s, py - 155 * s),
        (px + 26 * s, py - 125 * s),
        (px, py - 138 * s),
        (px - 26 * s, py - 125 * s),
        (px - 54 * s, py - 155 * s),
    ]
    d.polygon(em, fill=(*suit2, 255), outline=INK)
    d.line(em + [em[0]], fill=INK, width=max(3, int(4 * s)))

    # Utility belt
    d.rectangle([px - 96 * s, py - 15 * s, px + 96 * s, py + 18 * s], fill=(*belt, 255), outline=INK, width=ow)
    d.rectangle([px - 22 * s, py - 20 * s, px + 22 * s, py + 23 * s], fill=(*accent, 255), outline=INK, width=max(3, int(4 * s)))

    # 4. Articulated Arms (Actual Movement!)
    # Left arm (subtle swing)
    l_sh = (px - 108 * s, py - 205 * s)
    l_ang1 = math.radians(108 + math.sin(t * 3.0) * 10)
    l_el = (l_sh[0] + math.cos(l_ang1) * 105 * s, l_sh[1] + math.sin(l_ang1) * 105 * s)
    l_ang2 = math.radians(82 + math.sin(t * 3.0) * 14)
    l_hd = (l_el[0] + math.cos(l_ang2) * 95 * s, l_el[1] + math.sin(l_ang2) * 95 * s)
    draw_thick_limb(d, l_sh, l_el, int(44 * s), suit1)
    draw_thick_limb(d, l_el, l_hd, int(40 * s), suit2)

    # Right arm (raises up into action pose during close-up / action!)
    r_sh = (px + 108 * s, py - 205 * s)
    if action == "raise":
        prog = min(1.0, max(0.0, (t - 3.6) / 0.8))
        ease = 1 - (1 - prog) ** 3
        r_ang1 = math.radians(72 - ease * 62)
        r_ang2 = math.radians(95 - ease * 145)
    else:
        r_ang1 = math.radians(72 - math.sin(t * 3.0) * 10)
        r_ang2 = math.radians(98 - math.sin(t * 3.0) * 14)
    r_el = (r_sh[0] + math.cos(r_ang1) * 105 * s, r_sh[1] + math.sin(r_ang1) * 105 * s)
    r_hd = (r_el[0] + math.cos(r_ang2) * 95 * s, r_el[1] + math.sin(r_ang2) * 95 * s)
    draw_thick_limb(d, r_sh, r_el, int(44 * s), suit1)
    draw_thick_limb(d, r_el, r_hd, int(40 * s), suit2)

    # 5. Blocky Rounded-Square Cartoon Head (Story Arcade signature!)
    head_y = py - 340 * s + math.sin(t * 3.4 - 0.4) * 4 * s
    hx, hy = px, head_y
    head_box = [hx - 78 * s, hy - 82 * s, hx + 78 * s, hy + 78 * s]
    d.rounded_rectangle(head_box, radius=int(32 * s), fill=(*suit2, 255), outline=INK, width=ow)

    # Glossy cartoon highlight on forehead
    d.arc([hx - 58 * s, hy - 66 * s, hx + 10 * s, hy - 22 * s], 195, 290, fill=(255, 255, 255, 110), width=max(3, int(5 * s)))

    # Pointed cowl ears if applicable
    if has_ears:
        for side in (-1, 1):
            ear = [
                (hx + side * 72 * s, hy - 48 * s),
                (hx + side * 76 * s, hy - 148 * s),
                (hx + side * 34 * s, hy - 78 * s),
            ]
            d.polygon(ear, fill=(*suit2, 255))
            d.line(ear + [ear[0]], fill=INK, width=ow)

    # Lower jaw / mouth
    if has_mask_jaw:
        jaw = [hx - 54 * s, hy + 18 * s, hx + 54 * s, hy + 74 * s]
        d.rounded_rectangle(jaw, radius=int(18 * s), fill=(*skin, 255), outline=INK, width=max(3, int(4 * s)))
        # Mouth shifts from neutral to grit/frown in close-up
        if action == "raise":
            d.line([(hx - 24 * s, hy + 52 * s), (hx, hy + 46 * s), (hx + 24 * s, hy + 52 * s)], fill=INK, width=max(3, int(5 * s)))
        else:
            d.line([(hx - 22 * s, hy + 50 * s), (hx + 22 * s, hy + 50 * s)], fill=INK, width=max(3, int(5 * s)))
    elif has_teeth:
        # Venom-style jagged cartoon grin
        mouth = [hx - 52 * s, hy + 18 * s, hx + 52 * s, hy + 62 * s]
        d.chord(mouth, 0, 180, fill=(140, 20, 35, 255), outline=INK, width=max(3, int(4 * s)))
        for tx in range(-36, 37, 18):
            d.polygon(
                [(hx + tx * s, hy + 38 * s), (hx + (tx + 8) * s, hy + 54 * s), (hx + (tx + 16) * s, hy + 38 * s)],
                fill=(255, 255, 255, 255),
                outline=INK,
            )

    # 6. Expressive Cartoon Eyes (Blink + Narrow on Close-Up)
    blink = 1.0 if (t % 3.2) > 0.14 else 0.15
    narrow = 0.65 if action == "raise" else 1.0
    eh = 16 * s * blink * narrow
    for side in (-1, 1):
        ex = hx + side * 32 * s
        ey = hy - 12 * s
        eye_poly = [
            (ex - side * 24 * s, ey - eh),
            (ex + side * 24 * s, ey - eh * 0.35),
            (ex + side * 14 * s, ey + eh * 0.8),
            (ex - side * 18 * s, ey + eh * 0.45),
        ]
        d.polygon(eye_poly, fill=(*eye_col, 255))
        d.line(eye_poly + [eye_poly[0]], fill=INK, width=max(2, int(4 * s)))

    frame.alpha_composite(layer)


def draw_story_arcade_hud(frame: Image.Image, cfg: dict, t: float, fonts: dict):
    accent = hex_to_rgb(cfg.get("accent_color", "#f5c542"))
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # SHOT 1 (0:00 - 3.5s): Big Story Arcade Intro Title on the Left
    if t < 3.5:
        slide = min(1.0, t / 0.45)
        ease = 1 - (1 - slide) ** 3
        tx = int(85 - (1 - ease) * 420)
        d.text((tx, 340), "PLAYER 1", fill=(120, 195, 255, 255), font=fonts["lg"])
        # Bold drop shadow + main title
        name = str(cfg.get("name", TOPIC.upper()))[:14]
        d.text((tx + 8, 398), name, fill=(0, 0, 0, 190), font=fonts["hero"])
        d.text((tx, 390), name, fill=(255, 255, 255, 255), font=fonts["hero"])
        d.text((tx + 4, 560), str(cfg.get("location", "CITY • NIGHT")), fill=(220, 230, 245, 230), font=fonts["md"])

    # SHOT 2 (3.5s - 6.5s): Story Arcade STATUS (top-left) + STAGE (top-right) badges
    elif t < 6.5:
        # Top-left STATUS box
        d.rectangle([38, 34, 430, 96], fill=(12, 16, 28, 225), outline=(140, 175, 220, 230), width=3)
        d.text((62, 50), f"STATUS: {cfg.get('status_text', 'ACTIVE')}", fill=(*accent, 255), font=fonts["md"])
        # Top-right STAGE box
        d.rectangle([W - 470, 34, W - 38, 96], fill=(12, 16, 28, 225), outline=(140, 175, 220, 230), width=3)
        d.text((W - 445, 50), str(cfg.get("stage_badge", "STAGE • CITY")), fill=(235, 245, 255, 255), font=fonts["md"])

    # SHOT 3 (6.5s - 10.0s): Story Arcade PLAYER CARD Popup
    else:
        dt = t - 6.5
        slide = min(1.0, dt / 0.35)
        ease = 1 - (1 - slide) ** 3
        cw, ch = 1260, 740
        cx = (W - cw) // 2
        cy = int((H - ch) // 2 + (1 - ease) * 320)

        # Dimmed backdrop
        d.rectangle([0, 0, W, H], fill=(4, 6, 12, 175))
        # Card outer frame
        d.rectangle([cx, cy, cx + cw, cy + ch], fill=(10, 14, 24, 248), outline=(110, 165, 230, 255), width=6)
        # Header bar
        d.rectangle([cx, cy, cx + cw, cy + 72], fill=(115, 165, 225, 255))
        d.text((cx + cw // 2 - 145, cy + 16), "PLAYER CARD", fill=(10, 14, 22, 255), font=fonts["lg"])

        # Portrait box on left
        px1, py1, px2, py2 = cx + 48, cy + 115, cx + 490, cy + ch - 55
        d.rectangle([px1, py1, px2, py2], fill=(22, 30, 48, 255), outline=(110, 165, 230, 255), width=4)
        # Draw mini animated puppet portrait inside the card
        portrait = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw_puppet(portrait, cfg, t, (px1 + px2) / 2, py2 + 110, 0.95, action="raise")
        cropped = portrait.crop((px1 + 4, py1 + 4, px2 - 4, py2 - 4))
        overlay.alpha_composite(cropped, (px1 + 4, py1 + 4))

        # Stats text on right
        sx = cx + 545
        rows = [
            f"NAME:   {cfg.get('name', TOPIC.upper())}",
            f"TYPE:   {cfg.get('card_type', 'HERO')}",
            f"ORIGIN: {cfg.get('card_origin', 'UNKNOWN')}",
            f"ALIAS:  {cfg.get('card_alias', 'CLASSIFIED')}",
        ]
        for idx, line in enumerate(rows):
            d.text((sx, cy + 135 + idx * 78), line, fill=(240, 246, 255, 255), font=fonts["lg"])

        # Animated meter bar
        my = cy + 470
        d.text((sx, my), f"{cfg.get('meter_label', 'POWER')}:", fill=(240, 246, 255, 255), font=fonts["lg"])
        bx = sx + 220
        d.rectangle([bx, my + 8, bx + 420, my + 42], outline=(230, 240, 255, 255), width=4)
        fill_w = int(408 * min(1.0, max(0.15, (dt - 0.2) / 0.8)))
        d.rectangle([bx + 6, my + 14, bx + 6 + fill_w, my + 36], fill=(*accent, 255))

        # Angled Red Stamp slams in at t = 7.4s
        if t >= 7.4:
            st = t - 7.4
            sc = 1.45 - 0.45 * min(1.0, st / 0.12)
            stamp = Image.new("RGBA", (540, 150), (0, 0, 0, 0))
            sd = ImageDraw.Draw(stamp)
            sd.rounded_rectangle([10, 10, 530, 140], radius=16, fill=(140, 16, 24, 190), outline=(255, 65, 65, 255), width=8)
            sd.text((48, 42), str(cfg.get("stamp_text", "HERO?")), fill=(255, 75, 75, 255), font=fonts["xl"])
            stamp = stamp.resize((int(540 * sc), int(150 * sc)), Image.BILINEAR)
            stamp = stamp.rotate(10, expand=True, resample=Image.BICUBIC)
            overlay.alpha_composite(stamp, (sx + 10, cy + 515))

    # Subtle CRT scanlines
    for sy in range(0, H, 6):
        d.line([0, sy, W, sy], fill=(0, 0, 0, 28), width=1)

    frame.alpha_composite(overlay)


def render_video(cfg: dict, out_path: str):
    sky, far_city, near_city = make_sky_and_city(cfg)
    fonts = load_fonts()

    rng = np.random.default_rng(7)
    rain_x = rng.integers(0, W, size=90)
    rain_y = rng.integers(0, H, size=90)
    rain_spd = rng.integers(26, 44, size=90)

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
        frame.alpha_composite(far_city, (-int(t * 14), 0))
        frame.alpha_composite(near_city, (-int(t * 32), 0))

        # 3-Shot Camera Choreography
        if t < 3.5:
            # Shot 1: Wide Intro (character on right, big title on left)
            draw_puppet(frame, cfg, t, W * 0.68, H * 0.74, 1.18, action="idle")
        elif t < 6.5:
            # Shot 2: Dramatic Close-Up (character centered, zoomed in, arm raises!)
            zoom = 1.85 + 0.14 * ((t - 3.5) / 3.0)
            draw_puppet(frame, cfg, t, W * 0.50, H * 1.12, zoom, action="raise")
        else:
            # Shot 3: Background behind PLAYER CARD
            draw_puppet(frame, cfg, t, W * 0.50, H * 0.82, 1.25, action="idle")

        # Slanted rain
        rain = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        rd = ImageDraw.Draw(rain)
        for i in range(len(rain_x)):
            rx = int((rain_x[i] - f * 7) % W)
            ry = int((rain_y[i] + f * rain_spd[i]) % H)
            rd.line([rx, ry, rx - 8, ry + 26], fill=(195, 220, 255, 80), width=2)
        frame.alpha_composite(rain)

        # Camera shake when stamp slams on PLAYER CARD (t = 7.4 - 7.6s)
        if 7.4 <= t <= 7.6:
            sx = int(math.sin(f * 2.7) * 12)
            sy = int(math.cos(f * 3.1) * 9)
            shaken = Image.new("RGBA", (W, H), (0, 0, 0, 255))
            shaken.paste(frame, (sx, sy))
            frame = shaken

        draw_story_arcade_hud(frame, cfg, t, fonts)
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
                "caption": f"10s Story Arcade Puppet Test: {TOPIC}\nTap Approve or Give Feedback to tweak it.",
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