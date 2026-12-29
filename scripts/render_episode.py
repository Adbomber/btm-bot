#!/usr/bin/env python3
"""Renders a 1920x1080 30fps 2D episode from a BADGE/VO/VISUAL/BANNER/SFX script into output.mp4."""
import asyncio
import functools
import math
import os
import re
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS, SR = 1920, 1080, 30, 44100
VOICE = os.environ.get("VOICE", "en-US-GuyNeural")
TMP = "tmp_render"
OUT = "output.mp4"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
LINE_RE = re.compile(r"^\s*(BADGE|VO|VISUAL|BANNER|SFX)\s*:\s*(.*?)\s*$", re.I)


@functools.lru_cache(maxsize=None)
def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)


def ease(x):
    return 1 - (1 - x) ** 3


def parse_script(text):
    scenes, cur = [], {}

    def flush():
        if cur.get("vo"):
            scenes.append(dict(cur))
        cur.clear()

    for line in text.splitlines():
        if not line.strip():
            flush()
            continue
        m = LINE_RE.match(line)
        if not m:
            continue
        key, val = m.group(1).lower(), m.group(2)
        if key in ("vo", "badge") and cur.get("vo"):
            flush()
        if key == "sfx":
            cur["sfx"] = (cur.get("sfx", "") + ", " + val).strip(", ")
        else:
            cur[key] = val
    flush()
    if not scenes:
        raise SystemExit("No VO: lines found in script.")
    return scenes


def read_wav(path):
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


async def _edge(text, path):
    import edge_tts
    await edge_tts.Communicate(text, VOICE).save(path)


def synth(text, idx):
    mp3 = f"{TMP}/vo_{idx:03d}.mp3"
    wav = f"{TMP}/vo_{idx:03d}.wav"
    try:
        asyncio.run(_edge(text, mp3))
        src = mp3
    except Exception as e:
        print(f"edge-tts failed ({e}); falling back to espeak-ng", file=sys.stderr)
        src = f"{TMP}/vo_{idx:03d}_espeak.wav"
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "165", "-w", src, text], check=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-ar", str(SR), "-ac", "1", "-sample_fmt", "s16", wav], check=True)
    return read_wav(wav)


def _smooth(x, k):
    return np.convolve(x, np.ones(k) / k, mode="same")


def make_sfx(kind, dur=1.0):
    rng = np.random.default_rng(1)
    n = int(SR * dur)
    t = np.arange(n) / SR
    if kind == "whoosh":
        env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
        s = _smooth(rng.standard_normal(n), 60) * 12 * env
    elif kind == "clang":
        s = (np.sin(2 * np.pi * 880 * t) + 0.6 * np.sin(2 * np.pi * 1320 * t) + 0.3 * np.sin(2 * np.pi * 2210 * t)) * np.exp(-t * 7)
    elif kind == "heartbeat":
        s = np.zeros(n)
        for off in (0.0, 0.28):
            i = np.clip(t - off, 0, None)
            s += np.where(t >= off, np.sin(2 * np.pi * 55 * i) * np.exp(-i * 28), 0)
    elif kind == "boom":
        s = np.sin(2 * np.pi * 48 * t) * np.exp(-t * 3.5) + 0.4 * _smooth(rng.standard_normal(n), 30) * np.exp(-t * 5)
    elif kind == "metal_hiss":
        s = np.diff(rng.standard_normal(n + 1)) * 0.5 * np.minimum(1, t / 0.15) * np.exp(-np.maximum(0, t - 0.6) * 4)
    else:
        return None
    return (s / (np.max(np.abs(s)) + 1e-9) * 0.8).astype(np.float32)


SFX_KINDS = ("whoosh", "clang", "heartbeat", "boom", "metal_hiss")


def make_bg(kind, seed):
    rng = np.random.default_rng(seed)
    pal = {"night": ((6, 8, 18), (34, 22, 52)), "lab": ((4, 22, 24), (18, 70, 62)), "throne": ((22, 4, 10), (78, 40, 8))}[kind]
    grad = np.linspace(0, 1, H)[:, None]
    top, bot = np.array(pal[0], float), np.array(pal[1], float)
    arr = (top * (1 - grad) + bot * grad)[:, None, :].repeat(W, axis=1)
    arr += rng.normal(0, 3, (H, W, 1))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(img)
    if kind == "night":
        d.ellipse((1500, 120, 1620, 240), fill=(220, 220, 200, 255))
        x = 0
        while x < W:
            bw = int(rng.integers(90, 220))
            bh = int(rng.integers(260, 620))
            top_y = H - bh
            d.rectangle((x, top_y, x + bw, H), fill=(9, 9, 16, 255))
            for wy in range(top_y + 20, H - 40, 46):
                for wx in range(x + 14, x + bw - 20, 30):
                    if rng.random() < 0.18:
                        d.rectangle((wx, wy, wx + 12, wy + 18), fill=(255, 205, 90, 255))
            x += bw + int(rng.integers(0, 30))
    elif kind == "lab":
        for x in range(0, W, 120):
            d.line((x, 0, x, H), fill=(20, 80, 72, 255), width=2)
        d.rectangle((0, H - 160, W, H - 120), fill=(30, 40, 40, 255))
        d.ellipse((700, 500, 1220, H + 100), fill=(40, 140, 120, 255), outline=(120, 255, 220, 255), width=8)
    else:
        for x in (120, 1600):
            d.rectangle((x, 120, x + 160, H), fill=(14, 6, 8, 255))
        d.pieslice((360, 80, 1560, 1000), 180, 360, fill=(40, 14, 12, 255))
        d.polygon([(880, 700), (1040, 700), (1060, H), (860, H)], fill=(60, 36, 10, 255))
    yy, xx = np.ogrid[:H, :W]
    r = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    mask = np.clip(1 - 0.55 * r ** 2, 0.3, 1)[..., None]
    return Image.fromarray(np.clip(np.asarray(img)[..., :3] * mask, 0, 255).astype(np.uint8)).convert("RGBA")


def draw_char(img, cx, base, s, t, body, rim, angry):
    d = ImageDraw.Draw(img, "RGBA")
    hr = int(85 * s)
    hx, hy = cx, base - 330 * s
    lw = max(3, int(9 * s))
    d.ellipse((hx - hr + 14 * s, hy - hr - 4, hx + hr + 14 * s, hy + hr - 4), fill=(*rim, 255))
    pts = [(cx - 140 * s, base - 220 * s), (cx + 140 * s, base - 220 * s), (cx + 105 * s, base), (cx - 105 * s, base)]
    d.polygon(pts, fill=(*body, 255))
    d.line(pts + [pts[0]], fill=(0, 0, 0, 255), width=lw + 2, joint="curve")
    d.line([(cx + 140 * s, base - 220 * s), (cx + 105 * s, base)], fill=(*rim, 255), width=max(2, int(8 * s)))
    for side, phase in ((-1, 0.0), (1, math.pi)):
        sx, sy = cx + side * 130 * s, base - 200 * s
        a1 = (0.8 * math.pi if side < 0 else 0.2 * math.pi) + math.sin(t * 2.4 + phase) * 0.3
        ex, ey = sx + math.cos(a1) * 115 * s, sy + math.sin(a1) * 115 * s
        a2 = a1 - 0.8 * side + math.sin(t * 3.1 + phase) * 0.2
        hx2, hy2 = ex + math.cos(a2) * 100 * s, ey + math.sin(a2) * 100 * s
        d.line([(sx, sy), (ex, ey), (hx2, hy2)], fill=(0, 0, 0, 255), width=int(36 * s), joint="curve")
        d.line([(sx, sy), (ex, ey), (hx2, hy2)], fill=(235, 225, 210, 255), width=int(22 * s), joint="curve")
    d.ellipse((hx - hr, hy - hr, hx + hr, hy + hr), fill=(232, 196, 160, 255), outline=(0, 0, 0, 255), width=lw)
    ey_y = hy - 5 * s
    for ex in (hx - 34 * s, hx + 34 * s):
        d.ellipse((ex - 24 * s, ey_y - 16 * s, ex + 24 * s, ey_y + 16 * s), fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=3)
        px = ex + math.sin(t * 1.3) * 5 * s
        d.ellipse((px - 9 * s, ey_y - 9 * s, px + 9 * s, ey_y + 9 * s), fill=(0, 0, 0, 255))
    for side in (-1, 1):
        inner = (hx + side * 14 * s, hy - 40 * s + (12 * s if angry else -4 * s))
        outer = (hx + side * 66 * s, hy - 58 * s + (-6 * s if angry else -10 * s))
        d.line([inner, outer], fill=(0, 0, 0, 255), width=max(3, int(12 * s)))
    if angry:
        d.arc((hx - 30 * s, hy + 46 * s, hx + 30 * s, hy + 70 * s), 180, 360, fill=(0, 0, 0, 255), width=lw)
    else:
        d.arc((hx - 30 * s, hy + 30 * s, hx + 30 * s, hy + 60 * s), 0, 180, fill=(0, 0, 0, 255), width=lw)


def speedlines(img, t):
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy = W * 0.5, H * 0.42
    rng = np.random.default_rng(5)
    grow = min(1.0, t / 0.25)
    for i in range(90):
        a = i / 90 * 2 * math.pi + rng.uniform(-0.01, 0.01)
        r0 = 260 + rng.uniform(0, 80)
        r1 = r0 + (900 + rng.uniform(0, 500)) * grow
        d.line((cx + math.cos(a) * r0, cy + math.sin(a) * r0, cx + math.cos(a) * r1, cy + math.sin(a) * r1), fill=(255, 255, 255, 150), width=int(rng.integers(3, 10)))
    img.alpha_composite(layer)


def badge(img, text):
    d = ImageDraw.Draw(img, "RGBA")
    f = font(FONT_BOLD, 44)
    x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
    d.rectangle((40, 36, 40 + (x1 - x0) + 44, 36 + (y1 - y0) + 30), fill=(8, 10, 16, 220), outline=(200, 210, 230, 255), width=3)
    d.text((62 - x0, 50 - y0), text, font=f, fill=(255, 255, 255, 255))


def title_tag(img, title):
    d = ImageDraw.Draw(img, "RGBA")
    f = font(FONT_REG, 30)
    x0, y0, x1, y1 = d.textbbox((0, 0), title, font=f)
    d.text((W - 40 - (x1 - x0) - x0, 44 - y0), title, font=f, fill=(190, 200, 220, 230))


def banner(img, text, t):
    size = 130 if len(text) <= 10 else 96
    f = font(FONT_BOLD, size)
    x0, y0, x1, y1 = ImageDraw.Draw(Image.new("RGBA", (1, 1))).textbbox((0, 0), text, font=f, stroke_width=8)
    bw, bh = x1 - x0 + 70, y1 - y0 + 50
    lay = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ld = ImageDraw.Draw(lay)
    ld.rectangle((0, 0, bw - 1, bh - 1), fill=(255, 222, 0, 255), outline=(0, 0, 0, 255), width=12)
    ld.text((bw / 2, bh / 2), text, font=f, fill=(12, 12, 12, 255), anchor="mm")
    sc = 0.5 + 0.5 * ease(min(1.0, t / 0.25))
    lay = lay.resize((max(1, int(bw * sc)), max(1, int(bh * sc))))
    lay = lay.rotate(-7, resample=Image.BICUBIC, expand=True)
    img.alpha_composite(lay, (max(0, int(W * 0.5 - lay.width / 2)), int(H * 0.18)))


def hud(img, prog):
    d = ImageDraw.Draw(img, "RGBA")
    d.text((60, H - 168), "THREAT METER", font=font(FONT_BOLD, 34), fill=(230, 230, 240, 255))
    d.rectangle((60, H - 120, 560, H - 84), fill=(15, 15, 20, 220), outline=(230, 230, 240, 255), width=3)
    d.rectangle((63, H - 117, 63 + int(494 * max(0.0, min(1.0, prog))), H - 87), fill=(255, 70, 50, 255))


def stamp(img, verdict, p):
    sl = Image.new("RGBA", (1000, 300), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sl)
    red = (220, 30, 30, 255)
    sd.rectangle((10, 10, 990, 290), outline=red, width=14)
    sd.text((500, 120), "CASE FILE", font=font(FONT_BOLD, 150), fill=red, anchor="mm")
    sd.text((500, 250), verdict, font=font(FONT_BOLD, 50), fill=red, anchor="mm")
    sl = sl.rotate(-12, resample=Image.BICUBIC, expand=True)
    alpha = sl.split()[3].point(lambda v: int(v * p))
    sl.putalpha(alpha)
    img.alpha_composite(sl, (W // 2 - sl.width // 2, H // 2 - sl.height // 2))


def render_frame(base, sc, idx, n, t, d, is_last, title):
    img = base.copy()
    v = sc.get("visual", "").lower()
    bob = math.sin(t * 4) * 4
    if "split" in v:
        draw_char(img, W * 0.3, H * 0.93 + bob, 1.25, t, (28, 32, 48), (70, 150, 255), False)
        draw_char(img, W * 0.7, H * 0.93 + bob, 1.25, t, (60, 18, 70), (120, 255, 120), True)
    elif "villain" in v or "doom" in v:
        draw_char(img, W * 0.5, H * 0.93 + bob, 1.4, t, (60, 18, 70), (120, 255, 120), True)
    else:
        angry = any(k in v for k in ("angry", "threat", "rage", "fight"))
        draw_char(img, W * 0.5, H * 0.93 + bob, 1.4, t, (28, 32, 48), (70, 150, 255), angry)
    if sc.get("banner") and t < 0.6:
        speedlines(img, t)
    badge(img, sc.get("badge", "EPISODE"))
    title_tag(img, title)
    if sc.get("banner"):
        banner(img, sc["banner"].upper(), t)
    hud(img, (idx + t / d) / n)
    if is_last and t > d - 2.5:
        verdict = sc.get("banner", "CASE CLOSED").upper()
        stamp(img, verdict, min(1.0, (t - (d - 2.5)) / 0.4))
    if t < 0.08:
        img.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, int(115 * (1 - t / 0.08)))))
    return img


def main():
    text = os.environ.get("SCRIPT_TEXT", "").strip()
    title = os.environ.get("TITLE", "EPISODE").strip() or "EPISODE"
    if not text:
        raise SystemExit("Empty script.")
    os.makedirs(TMP, exist_ok=True)
    scenes = parse_script(text)
    n = len(scenes)

    vo_tracks, durs = [], []
    for i, sc in enumerate(scenes):
        v = synth(sc["vo"], i)
        vo_tracks.append(v)
        durs.append(max(3.0, len(v) / SR + 0.3))
    starts, t0 = [], 0.0
    for dur in durs:
        starts.append(t0)
        t0 += dur
    total = t0

    mix = np.zeros(int(total * SR) + SR, dtype=np.float32)
    for i, (sc, v, st) in enumerate(zip(scenes, vo_tracks, starts)):
        o = int(st * SR)
        peak = np.max(np.abs(v)) + 1e-9
        mix[o:o + len(v)] += v / peak * 0.9
        for kind in SFX_KINDS:
            if kind in sc.get("sfx", "").lower().replace(" ", "_"):
                s = make_sfx(kind)
                mix[o:o + len(s)] += s * 0.45
    mix_path = f"{TMP}/mix.wav"
    with wave.open(mix_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes())

    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
         "-i", mix_path, "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "192k", "-shortest", OUT],
        stdin=subprocess.PIPE,
    )
    for i, (sc, d) in enumerate(zip(scenes, durs)):
        v = sc.get("visual", "").lower()
        kind = "lab" if "lab" in v else "throne" if ("throne" in v or "villain" in v or "doom" in v) else "night"
        base = make_bg(kind, seed=i)
        for f in range(int(round(d * FPS))):
            frame = render_frame(base, sc, i, n, f / FPS, d, i == n - 1, title)
            ff.stdin.write(frame.convert("RGB").tobytes())
        print(f"scene {i + 1}/{n} rendered ({d:.1f}s)", flush=True)
    ff.stdin.close()
    rc = ff.wait()
    if rc != 0 or not os.path.exists(OUT):
        raise SystemExit(f"ffmpeg failed with code {rc}")
    print(f"wrote {OUT} ({total:.1f}s, {n} scenes)")


if __name__ == "__main__":
    main()
