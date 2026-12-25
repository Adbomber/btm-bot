import asyncio
import hashlib
import json
import math
import os
import re
import subprocess
import time
import wave
import numpy as np
import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, ImageDraw

from render_test import (
    H,
    W,
    add_rain_and_mist,
    build_scene_background,
    draw_player_card_frame,
    draw_puppet,
    draw_spinning_batarang,
    ease_out_back,
    ease_out_cubic,
    get_episode_plan,
    hex_to_rgb,
    load_fonts,
    make_vignette,
)

GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
TOPIC = os.environ["TOPIC"]
FEEDBACK = os.environ.get("FEEDBACK", "").strip()
SCRIPT_TEXT = os.environ.get("SCRIPT_TEXT", "").strip()

FPS = 24
MAX_SCENE_SEC = 4.5
GEMINI_TTS_MODEL = "gemini-3.8-flash-tts"
VOICE_NAME = "Charon"
TTS_CACHE_DIR = "tts_cache"
TTS_PACE_SEC = 2.0
TTS_DIRECTOR_CUE = (
    "Dark comic-book narrator, tight tension, crisp pauses, subtle smirk on irony, "
    "natural breath, no rush, no flat newsreader tone."
)

client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"})


def send_telegram_msg(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    except Exception:
        pass


def call_with_retry(fn, delays=None):
    if delays is None:
        delays = [15, 30, 60, 90]
    for attempt in range(len(delays) + 1):
        try:
            return fn()
        except genai_errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            raise


def chunk_script(text: str, max_chars: int = 750) -> list[str]:
    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= max_chars:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            if len(para) <= max_chars:
                current = para
            else:
                current = ""
                for s in re.split(r"(?<=[.!?])\s+", para):
                    if len(current) + len(s) + 1 <= max_chars:
                        current = f"{current} {s}".strip()
                    else:
                        if current:
                            chunks.append(current)
                        current = s
    if current:
        chunks.append(current)
    return chunks


def _chunk_cache_path(index: int, text_chunk: str) -> str:
    os.makedirs(TTS_CACHE_DIR, exist_ok=True)
    payload = f"{GEMINI_TTS_MODEL}|{VOICE_NAME}|{TTS_DIRECTOR_CUE}|{text_chunk}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()[:12]
    return os.path.join(TTS_CACHE_DIR, f"chunk_{index:03d}_{digest}.pcm")


def generate_tts_chunk(text_chunk: str, index: int = 0) -> bytes:
    cache_path = _chunk_cache_path(index, text_chunk)
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as cf:
            return cf.read()

    prompt = f"Performance direction: {TTS_DIRECTOR_CUE}\n\nRead this narration:\n{text_chunk}"

    def _call():
        resp = client.models.generate_content(
            model=GEMINI_TTS_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=types.SpeechConfig(
                    voice_config=types.VoiceConfig(
                        prebuilt_voice_config=types.PrebuiltVoiceConfig(
                            voice_name=VOICE_NAME
                        )
                    )
                ),
            ),
        )
        return resp.candidates[0].content.parts[0].inline_data.data

    pcm = call_with_retry(_call)
    with open(cache_path, "wb") as cf:
        cf.write(pcm)
    return pcm


def polish_voiceover_wav(raw_wav: str, out_wav: str):
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", raw_wav,
            "-af",
            "highpass=f=70,lowshelf=g=3:f=180,acompressor=threshold=-18dB:ratio=3:attack=15:release=120,loudnorm=I=-16:TP=-1.5:LRA=11",
            "-ar", "24000", "-ac", "1", out_wav,
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def build_voiceover(chunks: list[str], wav_path: str) -> float:
    all_pcm = bytearray()
    sample_rate = 24000
    gap_sec = 0.25
    gap_bytes = b"\x00" * int(sample_rate * 2 * gap_sec)

    for idx, chunk in enumerate(chunks):
        pcm = generate_tts_chunk(chunk, index=idx)
        all_pcm.extend(pcm)
        if idx < len(chunks) - 1:
            all_pcm.extend(gap_bytes)
            time.sleep(TTS_PACE_SEC)

    raw_wav = "raw_voiceover.wav"
    with wave.open(raw_wav, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(all_pcm))

    polish_voiceover_wav(raw_wav, wav_path)

    with wave.open(wav_path, "rb") as wf:
        return wf.getnframes() / wf.getframerate()


def build_fast_shot_list(total_duration: float, plan: dict) -> list[dict]:
    shots = []
    cursor = 0.0
    idx = 0

    rotation = [
        ("hero_action", "bg_1", "ON PATROL"),
        ("villain_closeup", "bg_villain", "THREAT ACTIVE"),
        ("hero_closeup", "bg_1", "LOCKED IN"),
        ("ally_scene", "bg_1", "GCPD ALERT"),
        ("cave_intel", "bg_2", "ANALYZING"),
        ("hero_batarang_rush", "bg_1", "COMBAT"),
        ("villain_wide", "bg_villain", "CHAOS"),
        ("hero_cave_prep", "bg_2", "SUITING UP"),
    ]

    while cursor < total_duration:
        if idx == 0:
            dur = 3.5
            shots.append({"start": cursor, "end": cursor + dur, "shot": "hero_intro", "bg": "bg_1", "status": "ACTIVE", "stage": "STAGE 01 // INTRO"})
        elif idx == 1:
            dur = 3.5
            shots.append({"start": cursor, "end": cursor + dur, "shot": "villain_closeup", "bg": "bg_villain", "status": "THREAT DETECTED", "stage": "BOSS WARNING"})
        elif idx == 2:
            dur = 4.0
            shots.append({"start": cursor, "end": cursor + dur, "shot": "player_card", "bg": "bg_1", "status": "LOADED", "stage": "PLAYER CARD"})
        else:
            dur = MAX_SCENE_SEC if (idx % 2 == 0) else 3.8
            shot_type, bg_key, status_txt = rotation[(idx - 3) % len(rotation)]
            stage_num = min(9, int(cursor // 60) + 1)
            shots.append({
                "start": cursor,
                "end": min(total_duration, cursor + dur),
                "shot": shot_type,
                "bg": bg_key,
                "status": status_txt,
                "stage": f"STAGE 0{stage_num} // {plan[bg_key]['name'][:14]}" if bg_key in plan else f"STAGE 0{stage_num}",
            })
        cursor += dur
        idx += 1

    return shots


def apply_camera_zoom_pan(img: Image.Image, zoom: float, pan_x: float = 0.0, pan_y: float = 0.0) -> Image.Image:
    if zoom <= 1.001 and abs(pan_x) < 1 and abs(pan_y) < 1:
        return img
    zw = int(W * zoom)
    zh = int(H * zoom)
    scaled = img.resize((zw, zh), Image.BILINEAR)
    cx = (zw - W) // 2 + int(pan_x)
    cy = (zh - H) // 2 + int(pan_y)
    cx = max(0, min(zw - W, cx))
    cy = max(0, min(zh - H, cy))
    return scaled.crop((cx, cy, cx + W, cy + H))


def render_full_episode(plan: dict, shots: list[dict], total_duration: float, wav_path: str, out_path: str):
    fonts = load_fonts()
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    vignette = make_vignette()
    hud = plan["hud"]
    bg_villain_cfg = plan.get(
        "bg_villain",
        {"name": "ACE CHEMICALS", "type": "warehouse", "sky_top": "#140b24", "sky_bottom": "#2a143d", "accent": "#39ff6a"},
    )
    v_accent = hex_to_rgb(bg_villain_cfg.get("accent", "#39ff6a"))

    bg1_base = build_scene_background(plan["bg_1"])
    bg2_base = build_scene_background(plan["bg_2"])
    bgv_base = build_scene_background(bg_villain_cfg)
    bg1_blur = build_scene_background(plan["bg_1"], blur=True)
    bgv_blur = build_scene_background(bg_villain_cfg, blur=True)

    ffmpeg = subprocess.Popen(
        [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{W}x{H}", "-pix_fmt", "rgba", "-r", str(FPS), "-i", "-",
            "-i", wav_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "23",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            out_path,
        ],
        stdin=subprocess.PIPE,
    )

    total_frames = int(math.ceil(total_duration * FPS))
    shot_idx = 0

    for f in range(total_frames):
        t = f / FPS
        while shot_idx < len(shots) - 1 and t >= shots[shot_idx]["end"]:
            shot_idx += 1

        sc = shots[shot_idx]
        dt = t - sc["start"]
        dur = max(0.5, sc["end"] - sc["start"])
        prog = min(1.0, dt / dur)
        shot = sc["shot"]
        shake_x, shake_y = 0, 0

        if shot == "hero_intro":
            frame = apply_camera_zoom_pan(bg1_base, 1.04 + 0.08 * prog, pan_x=prog * 45)
            drop = ease_out_back(min(1.0, dt / 0.45))
            draw_puppet(frame, plan["hero"], accent, t, W * 0.69, H * 0.72 - (1 - drop) * 320, 1.18 + 0.08 * prog, mode="hero", anim_state="drop_throw")
            if 1.4 <= dt <= 2.3:
                bp = (dt - 1.4) / 0.9
                draw_spinning_batarang(frame, W * 0.74 - bp * W * 0.88, H * 0.56 - math.sin(bp * math.pi) * 140, -bp * 1080, 1.1)
            d = ImageDraw.Draw(frame)
            s1 = ease_out_cubic(min(1.0, dt / 0.35))
            d.text((int(88 - (1 - s1) * 360), 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
            name = str(plan["hero"]["name"])[:14]
            d.text((int(96 - (1 - s1) * 480), 392), name, fill=(0, 0, 0, 210), font=fonts["hero"])
            d.text((int(88 - (1 - s1) * 480), 384), name, fill=(255, 255, 255, 255), font=fonts["hero"])
            d.text((92, 560), str(hud.get("location", "CITY • NIGHT")), fill=(220, 232, 248, 235), font=fonts["md"])
            add_rain_and_mist(frame, seed=7, frame_idx=f)

        elif shot == "player_card":
            frame = draw_player_card_frame(plan, t, fonts, bg_blur=bg1_blur, dt=dt)
            if 1.60 <= dt <= 1.82:
                shake_x = int(math.sin(f * 3.2) * 14)
                shake_y = int(math.cos(f * 2.9) * 10)

        elif shot == "villain_closeup":
            frame = apply_camera_zoom_pan(bgv_blur, 1.06 + 0.10 * prog, pan_x=-prog * 35)
            draw_puppet(frame, plan["villain"], v_accent, t, W * 0.50, H * 1.18, 1.92 + 0.22 * prog, mode="closeup", anim_state="villain_laugh")

        elif shot == "villain_wide":
            frame = apply_camera_zoom_pan(bgv_base, 1.03 + 0.09 * prog, pan_x=prog * 40)
            bub = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            bd = ImageDraw.Draw(bub)
            for i in range(6):
                bx = 240 + (i % 3) * 75 + (1280 if i >= 3 else 0)
                by = 450 - ((t * (80 + i * 18) + i * 50) % 180)
                bd.ellipse([bx - 16, by - 16, bx + 16, by + 16], fill=(*v_accent, 140), outline=(220, 255, 220, 180), width=2)
            frame.alpha_composite(bub)
            draw_puppet(frame, plan["villain"], v_accent, t, W * 0.50 + math.sin(t * 2.5) * 45, H * 0.74, 1.20 + 0.08 * prog, mode="hero", anim_state="villain_laugh")

        elif shot == "hero_closeup":
            frame = apply_camera_zoom_pan(bg1_blur, 1.05 + 0.12 * prog, pan_x=prog * 30)
            flash = 1.0 if (1.2 <= dt <= 1.38) else 0.0
            draw_puppet(frame, plan["hero"], accent, t, W * 0.50, H * 1.30, 2.05 + 0.20 * prog, mode="closeup", flash=flash)
            if flash > 0:
                frame.alpha_composite(Image.new("RGBA", (W, H), (220, 235, 255, 65)))
            add_rain_and_mist(frame, seed=9, frame_idx=f)

        elif shot == "hero_batarang_rush":
            frame = apply_camera_zoom_pan(bg1_base, 1.05 + 0.10 * prog, pan_x=-prog * 55)
            hx = W * 0.65 - prog * 95
            draw_puppet(frame, plan["hero"], accent, t, hx, H * 0.72, 1.24 + 0.10 * prog, mode="hero", anim_state="drop_throw")
            if 0.6 <= dt <= 1.8:
                bp = (dt - 0.6) / 1.2
                draw_spinning_batarang(frame, hx - bp * W * 0.85, H * 0.54 - math.sin(bp * math.pi) * 120, -bp * 1260, 1.15)
                if 0.6 <= dt <= 0.78:
                    shake_x = int(math.sin(f * 3.4) * 12)
            add_rain_and_mist(frame, seed=7, frame_idx=f)

        elif shot == "ally_scene":
            frame = apply_camera_zoom_pan(bg1_blur, 1.04 + 0.08 * prog, pan_x=prog * 35)
            siren = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            sd = ImageDraw.Draw(siren)
            if int(t * 5) % 2 == 0:
                sd.ellipse([80, H - 520, 680, H + 80], fill=(40, 120, 255, 95))
            else:
                sd.ellipse([W - 680, H - 520, W - 80, H + 80], fill=(255, 45, 65, 95))
            frame.alpha_composite(siren)
            draw_puppet(frame, plan["side_char"], accent, t, W * 0.44 + math.sin(t * 2.0) * 25, H * 0.74, 1.22 + 0.06 * prog, mode="hero")
            add_rain_and_mist(frame, seed=11, frame_idx=f)

        elif shot == "cave_intel":
            frame = apply_camera_zoom_pan(bg2_base, 1.04 + 0.10 * prog, pan_x=-prog * 45)
            radar = Image.new("RGBA", (W, H), (0, 0, 0, 0))
            rd = ImageDraw.Draw(radar)
            rcx, rcy = 880, 420
            ang = t * 3.8
            rd.line([(rcx, rcy), (rcx + math.cos(ang) * 175, rcy + math.sin(ang) * 175)], fill=(56, 212, 255, 220), width=5)
            frame.alpha_composite(radar)

        elif shot == "hero_cave_prep":
            frame = apply_camera_zoom_pan(bg2_base, 1.05 + 0.09 * prog, pan_x=prog * 40)
            draw_puppet(frame, plan["hero"], (56, 212, 255), t, W * 0.56 - prog * 55, H * 0.74, 1.22 + 0.08 * prog, mode="hero")

        else:
            frame = apply_camera_zoom_pan(bg1_base, 1.04 + 0.10 * prog, pan_x=prog * 50)
            draw_puppet(frame, plan["hero"], accent, t, W * 0.54 + math.sin(t * 2.2) * 35, H * 0.73, 1.20 + 0.08 * prog, mode="hero")
            add_rain_and_mist(frame, seed=7, frame_idx=f)

        if dt < 0.08 and shot_idx > 0:
            fa = int(115 * (1.0 - dt / 0.08))
            frame.alpha_composite(Image.new("RGBA", (W, H), (255, 255, 255, fa)))

        if shot not in ("player_card", "hero_intro"):
            d = ImageDraw.Draw(frame)
            slide = ease_out_cubic(min(1.0, dt / 0.25))
            lx = int(38 - (1 - slide) * 420)
            rx = int(W - 500 + (1 - slide) * 420)
            d.rectangle([lx, 34, lx + 460, 96], fill=(10, 14, 24, 230), outline=(130, 175, 230, 235), width=3)
            d.text((lx + 22, 50), f"STATUS: {sc['status'][:18]}", fill=(*accent, 255), font=fonts["md"])
            d.rectangle([rx, 34, rx + 462, 96], fill=(10, 14, 24, 230), outline=(130, 175, 230, 235), width=3)
            d.text((rx + 22, 50), sc["stage"][:22], fill=(235, 245, 255, 255), font=fonts["md"])

        frame.alpha_composite(vignette)

        if shake_x or shake_y:
            shaken = Image.new("RGBA", (W, H), (0, 0, 0, 255))
            shaken.paste(frame, (shake_x, shake_y))
            frame = shaken

        ffmpeg.stdin.write(frame.tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()


def upload_video_for_download(video_path: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    filename = os.path.basename(video_path)

    try:
        with open(video_path, "rb") as vf:
            resp = requests.post(
                "https://upload.gofile.io/uploadfile",
                files={"file": (filename, vf, "video/mp4")},
                headers=headers,
                timeout=300,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("status") == "ok" and data.get("data", {}).get("downloadPage"):
                return data["data"]["downloadPage"]
    except Exception:
        pass

    with open(video_path, "rb") as vf:
        resp = requests.post(
            "https://litterbox.catbox.moe/resources/internals/api.php",
            data={"reqtype": "fileupload", "time": "72h"},
            files={"fileToUpload": (filename, vf, "video/mp4")},
            headers=headers,
            timeout=300,
        )
        resp.raise_for_status()
        return resp.text.strip()


if __name__ == "__main__":
    try:
        if not SCRIPT_TEXT:
            raise RuntimeError("No script text was passed to render_full.py.")

        send_telegram_msg(f"1/3 Generating Gemini voiceover for '{TOPIC}'...")
        chunks = chunk_script(SCRIPT_TEXT)
        total_duration = build_voiceover(chunks, "full_voiceover.wav")
        total_min = round(total_duration / 60.0, 1)

        send_telegram_msg(f"2/3 Voiceover ready ({total_min} min). Cutting into <=4.5s scenes & rendering 1080p...")
        plan = get_episode_plan(TOPIC, FEEDBACK)
        shots = build_fast_shot_list(total_duration, plan)

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", TOPIC).strip("_")[:40] or "episode"
        out_mp4 = f"{safe_name}_full.mp4"
        render_full_episode(plan, shots, total_duration, "full_voiceover.wav", out_mp4)

        send_telegram_msg("3/3 Video finished! Uploading your one-tap download link...")
        download_url = upload_video_for_download(out_mp4)
        send_telegram_msg(
            f"Your full {total_min}-minute '{TOPIC}' video is ready!\n\n"
            f"Download MP4:\n{download_url}"
        )
    except Exception as e:
        send_telegram_msg(f"Full render error: {e}")
        raise