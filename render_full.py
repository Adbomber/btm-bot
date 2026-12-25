import asyncio
import json
import math
import os
import re
import subprocess
import time
import wave
import edge_tts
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
VOICE_NAME = "en-US-ChristopherNeural"

client = genai.Client(api_key=GEMINI_API_KEY, http_options={"api_version": "v1beta"})


def send_telegram_msg(text: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=20)
    except Exception:
        pass


def call_with_retry(fn, max_retries: int = 4):
    delays = [5, 10, 20, 30]
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except genai_errors.APIError as e:
            if e.code in (429, 500, 503, 504) and attempt < max_retries:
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


def generate_tts_chunk(text_chunk: str) -> bytes:
    tmp_mp3 = "tmp_chunk.mp3"

    async def _save():
        comm = edge_tts.Communicate(text_chunk, VOICE_NAME)
        await comm.save(tmp_mp3)

    asyncio.run(_save())
    pcm = subprocess.check_output(
        [
            "ffmpeg", "-y", "-i", tmp_mp3,
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", "24000", "-ac", "1", "-",
        ],
        stderr=subprocess.DEVNULL,
    )
    return pcm


def build_voiceover_and_timeline(chunks: list[str], wav_path: str) -> list[dict]:
    all_pcm = bytearray()
    sample_rate = 24000
    gap_sec = 0.35
    gap_bytes = b"\x00" * int(sample_rate * 2 * gap_sec)

    timeline = []
    cursor = 0.0

    for idx, chunk in enumerate(chunks):
        pcm = generate_tts_chunk(chunk)
        dur = len(pcm) / (sample_rate * 2)
        timeline.append(
            {
                "index": idx,
                "text": chunk,
                "start": cursor,
                "end": cursor + dur + (gap_sec if idx < len(chunks) - 1 else 0.0),
                "duration": dur + (gap_sec if idx < len(chunks) - 1 else 0.0),
            }
        )
        all_pcm.extend(pcm)
        cursor += dur
        if idx < len(chunks) - 1:
            all_pcm.extend(gap_bytes)
            cursor += gap_sec

    with wave.open(wav_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(all_pcm))

    return timeline


def direct_scenes(topic: str, timeline: list[dict]) -> list[dict]:
    summary_lines = [
        f"{item['index']}: {item['text'][:180].replace(chr(10), ' ')}"
        for item in timeline
    ]
    prompt = (
        f"You are directing a Story Arcade 2D animated episode about: {topic}.\n"
        f"Assign a visual beat to each of the {len(timeline)} script segments below.\n"
        "Vary shots so no two consecutive segments look identical. Put segment 0 as 'hero_intro' "
        "and segment 1 as 'player_card'.\n"
        "Return ONLY a JSON array of objects, one per segment, with keys:\n"
        '[{"index": 0, "shot": "hero_intro", "bg": "bg_1", "status": "ON PATROL", "stage": "STAGE 01 // ROOFTOPS"}]\n'
        "Allowed shot values: hero_intro, player_card, hero_action, villain_closeup, ally_scene, location_pan.\n"
        "Allowed bg values: bg_1, bg_2, bg_villain.\n\n"
        "Segments:\n" + "\n".join(summary_lines)
    )
    try:
        resp = call_with_retry(
            lambda: client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config=types.GenerateContentConfig(response_mime_type="application/json"),
            )
        )
        beats = json.loads(resp.text)
        if isinstance(beats, list) and len(beats) == len(timeline):
            return beats
    except Exception:
        pass

    cycle = ["hero_action", "villain_closeup", "ally_scene", "location_pan"]
    bgs = ["bg_1", "bg_villain", "bg_1", "bg_2"]
    fallback = []
    for i in range(len(timeline)):
        if i == 0:
            fallback.append({"index": 0, "shot": "hero_intro", "bg": "bg_1", "status": "ACTIVE", "stage": "STAGE 01"})
        elif i == 1:
            fallback.append({"index": 1, "shot": "player_card", "bg": "bg_1", "status": "LOADED", "stage": "PLAYER CARD"})
        else:
            k = (i - 2) % len(cycle)
            fallback.append(
                {
                    "index": i,
                    "shot": cycle[k],
                    "bg": bgs[k],
                    "status": "ESCALATING",
                    "stage": f"STAGE 0{min(9, i // 3 + 1)}",
                }
            )
    return fallback


def render_full_episode(plan: dict, timeline: list[dict], beats: list[dict], wav_path: str, out_path: str):
    fonts = load_fonts()
    accent = hex_to_rgb(plan.get("accent_color", "#f5c542"))
    vignette = make_vignette()
    hud = plan["hud"]
    bg_villain_cfg = plan.get(
        "bg_villain",
        {"name": "VILLAIN LAIR", "type": "warehouse", "sky_top": "#140b24", "sky_bottom": "#2a143d", "accent": "#39ff6a"},
    )
    v_accent = hex_to_rgb(bg_villain_cfg.get("accent", "#39ff6a"))

    bg_cache = {
        "bg_1": build_scene_background(plan["bg_1"]),
        "bg_2": build_scene_background(plan["bg_2"]),
        "bg_villain": build_scene_background(bg_villain_cfg),
        "bg_1_blur": build_scene_background(plan["bg_1"], blur=True),
        "bg_1_police": build_scene_background(plan["bg_1"], blur=True, police_lights=True),
        "bg_villain_blur": build_scene_background(bg_villain_cfg, blur=True),
    }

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

    total_duration = timeline[-1]["end"]
    total_frames = int(math.ceil(total_duration * FPS))
    seg_idx = 0

    for f in range(total_frames):
        t = f / FPS
        while seg_idx < len(timeline) - 1 and t >= timeline[seg_idx]["end"]:
            seg_idx += 1

        seg = timeline[seg_idx]
        beat = beats[seg_idx]
        dt = t - seg["start"]
        shot = beat.get("shot", "hero_action")
        bg_key = beat.get("bg", "bg_1")
        if bg_key not in ("bg_1", "bg_2", "bg_villain"):
            bg_key = "bg_1"

        if shot == "player_card":
            frame = draw_player_card_frame(plan, t, fonts, bg_blur=bg_cache["bg_1_blur"], dt=min(3.5, dt))
        elif shot == "hero_intro":
            frame = bg_cache["bg_1"].copy()
            zoom = 1.18 + 0.06 * min(1.0, dt / max(1.0, seg["duration"]))
            draw_puppet(frame, plan["hero"], accent, t, W * 0.69, H * 0.72, zoom, mode="hero", anim_state="drop_throw")
            d = ImageDraw.Draw(frame)
            s1 = ease_out_cubic(min(1.0, dt / 0.45))
            d.text((int(88 - (1 - s1) * 360), 330), "PLAYER 1", fill=(115, 195, 255, 255), font=fonts["lg"])
            name = str(plan["hero"]["name"])[:14]
            d.text((int(96 - (1 - s1) * 480), 392), name, fill=(0, 0, 0, 210), font=fonts["hero"])
            d.text((int(88 - (1 - s1) * 480), 384), name, fill=(255, 255, 255, 255), font=fonts["hero"])
            d.text((92, 560), str(hud.get("location", "CITY • NIGHT")), fill=(220, 232, 248, 235), font=fonts["md"])
            add_rain_and_mist(frame, seed=7, frame_idx=f)
        elif shot == "villain_closeup":
            frame = bg_cache["bg_villain_blur"].copy()
            zoom = 1.92 + 0.16 * min(1.0, dt / max(1.0, seg["duration"]))
            draw_puppet(frame, plan["villain"], v_accent, t, W * 0.50, H * 1.18, zoom, mode="closeup", anim_state="villain_laugh")
        elif shot == "ally_scene":
            frame = bg_cache["bg_1_police"].copy()
            draw_puppet(frame, plan["side_char"], accent, t, W * 0.44, H * 0.74, 1.22, mode="hero")
            add_rain_and_mist(frame, seed=11, frame_idx=f)
        elif shot == "location_pan":
            frame = bg_cache[bg_key].copy()
            if bg_key == "bg_1":
                add_rain_and_mist(frame, seed=7, frame_idx=f)
        else:
            frame = bg_cache[bg_key].copy()
            draw_puppet(frame, plan["hero"], accent, t, W * 0.56, H * 0.73, 1.22, mode="hero")
            if 1.5 <= (dt % 6.0) <= 2.3:
                bp = ((dt % 6.0) - 1.5) / 0.8
                draw_spinning_batarang(frame, W * 0.62 - bp * W * 0.75, H * 0.54, -bp * 900, 1.0)
            if bg_key == "bg_1":
                add_rain_and_mist(frame, seed=7, frame_idx=f)

        if shot not in ("player_card", "hero_intro"):
            d = ImageDraw.Draw(frame)
            status_lbl = f"STATUS: {str(beat.get('status', 'ACTIVE'))[:18]}"
            stage_lbl = str(beat.get("stage", "STAGE 01"))[:22]
            d.rectangle([38, 34, 490, 96], fill=(10, 14, 24, 225), outline=(130, 175, 230, 235), width=3)
            d.text((60, 50), status_lbl, fill=(*accent, 255), font=fonts["md"])
            d.rectangle([W - 500, 34, W - 38, 96], fill=(10, 14, 24, 225), outline=(130, 175, 230, 235), width=3)
            d.text((W - 476, 50), stage_lbl, fill=(235, 245, 255, 255), font=fonts["md"])

        frame.alpha_composite(vignette)
        ffmpeg.stdin.write(frame.tobytes())

    ffmpeg.stdin.close()
    ffmpeg.wait()


def upload_video_for_download(video_path: str) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    filename = os.path.basename(video_path)

    # 1. Primary: GoFile.io (free, fast, no file-size cap)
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

    # 2. Fallback: Litterbox with browser User-Agent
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

        send_telegram_msg(f"1/3 Generating full voiceover for '{TOPIC}'...")
        chunks = chunk_script(SCRIPT_TEXT)
        timeline = build_voiceover_and_timeline(chunks, "full_voiceover.wav")
        total_min = round(timeline[-1]["end"] / 60.0, 1)

        send_telegram_msg(f"2/3 Voiceover ready ({total_min} min). Directing scenes & rendering 1080p video (~6-8 min)...")
        plan = get_episode_plan(TOPIC, FEEDBACK)
        beats = direct_scenes(TOPIC, timeline)

        safe_name = re.sub(r"[^a-zA-Z0-9_-]+", "_", TOPIC).strip("_")[:40] or "episode"
        out_mp4 = f"{safe_name}_full.mp4"
        render_full_episode(plan, timeline, beats, "full_voiceover.wav", out_mp4)

        send_telegram_msg("3/3 Video finished! Uploading your one-tap download link...")
        download_url = upload_video_for_download(out_mp4)
        send_telegram_msg(
            f"Your full {total_min}-minute '{TOPIC}' video is ready!\n\n"
            f"Download MP4:\n{download_url}"
        )
    except Exception as e:
        send_telegram_msg(f"Full render error: {e}")
        raise