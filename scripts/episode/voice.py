"""Edge-TTS voiceover: fast delivery, leading/trailing silence trimmed per line, word timings for captions."""
import asyncio
import os
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field

import edge_tts

SR = 44100
ALLOWED_VOICES = ("en-US-AndrewNeural", "en-US-ChristopherNeural")
VOICE = os.environ.get("VOICE", "en-US-AndrewNeural")
RATE = "+8%"


@dataclass
class VoiceClip:
    path: str
    duration: float
    words: list = field(default_factory=list)  # (offset_sec, duration_sec, text), relative to clip start


async def _edge_stream(text, mp3_path):
    comm = edge_tts.Communicate(text, VOICE, rate=RATE)
    words = []
    with open(mp3_path, "wb") as fh:
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                fh.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append((chunk["offset"] / 1e7, chunk["duration"] / 1e7, chunk["text"]))
    return words


def _edge_with_retry(text, mp3_path):
    last = None
    for attempt in range(3):
        try:
            words = asyncio.run(_edge_stream(text, mp3_path))
            if os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0:
                return words
        except Exception as exc:  # network hiccups etc.
            last = exc
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"edge-tts failed after retries: {last}")


def _ffmpeg(args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], check=True)


def _measure(path):
    with wave.open(path, "rb") as w:
        return w.getnframes() / w.getframerate()


def synth_line(text, stem):
    """Synthesize one VO line to a trimmed mono 44.1kHz WAV. Returns a VoiceClip."""
    if VOICE not in ALLOWED_VOICES:
        raise SystemExit(f"VOICE must be one of {ALLOWED_VOICES}, got {VOICE}")
    mp3 = stem + ".mp3"
    out = stem + ".wav"
    words = []
    try:
        words = _edge_with_retry(text, mp3)
        src = mp3
    except Exception as exc:
        print(f"WARNING: {exc}; falling back to espeak-ng (no word timings)", file=sys.stderr)
        src = stem + "_espeak.wav"
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", "180", "-w", src, text], check=True)

    # Trim leading dead air up to the first word, then trailing silence only (keeps word timings valid).
    lead = max(0.0, words[0][0] - 0.05) if words else 0.0
    af = (
        f"atrim=start={lead:.3f},asetpts=PTS-STARTPTS,"
        "areverse,silenceremove=start_periods=1:start_duration=0.10:start_threshold=-45dB,areverse"
    )
    _ffmpeg(["-i", src, "-af", af, "-ar", str(SR), "-ac", "1", "-sample_fmt", "s16", out])

    rel_words = [(o - lead, d, t) for o, d, t in words]
    return VoiceClip(path=out, duration=_measure(out), words=rel_words)


def speed_clip(clip, ratio, stem):
    """Time-compress a VO clip by ratio (pitch preserved) and rescale its word timings to match."""
    if ratio <= 1.0:
        return clip
    if ratio > 2.0:
        raise ValueError(f"atempo ratio {ratio:.3f} exceeds 2.0")
    out = stem + "_fit.wav"
    _ffmpeg(["-i", clip.path, "-af", f"atempo={ratio:.4f}", "-ar", str(SR), "-ac", "1",
             "-sample_fmt", "s16", out])
    words = [(o / ratio, d / ratio, t) for o, d, t in clip.words]
    return VoiceClip(path=out, duration=_measure(out), words=words)
