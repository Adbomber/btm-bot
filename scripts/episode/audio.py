"""Audio mix: voice at full level, dark synth bed ducked under speech, SFX at -12 dB relative to voice."""
import wave

import numpy as np

SR = 44100
SFX_OFFSET_DB = -12.0
BED_LEVEL = 0.05  # about -26 dBFS peak

KEYWORDS = (
    ("whoosh", "whoosh"), ("swoosh", "whoosh"), ("wind", "whoosh"),
    ("clang", "clang"), ("metal", "clang"), ("impact", "clang"), ("hit", "clang"),
    ("boom", "boom"), ("explo", "boom"), ("thud", "boom"),
    ("hiss", "hiss"), ("steam", "hiss"), ("electric", "hiss"), ("zap", "hiss"),
    ("heart", "heartbeat"), ("pulse", "heartbeat"),
)


def sfx_kind(text):
    t = text.lower()
    for key, kind in KEYWORDS:
        if key in t:
            return kind
    return None


def movavg(x, k):
    """Centered moving average, O(n) via cumulative sum, float64 for accuracy."""
    x = np.asarray(x, dtype=np.float64)
    pad = k // 2
    xp = np.pad(x, (pad, k - pad - 1), mode="edge")
    c = np.cumsum(np.insert(xp, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def read_wav(path):
    with wave.open(path, "rb") as w:
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def write_wav(path, arr):
    pcm = (np.clip(arr, -1.0, 1.0) * 32767).astype(np.int16).tobytes()
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm)


def make_bed(n, seed=3):
    """Dark, slow synth pad with rumble and a gated pulse. Peak ~BED_LEVEL."""
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(seed)
    pad = (
        0.40 * np.sin(2 * np.pi * 55.0 * t)
        + 0.40 * np.sin(2 * np.pi * 55.4 * t)
        + 0.25 * np.sin(2 * np.pi * 82.5 * t)
        + 0.15 * np.sin(2 * np.pi * 110.2 * t)
    ) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.05 * t))
    rumble = movavg(rng.standard_normal(n), 2000)
    rumble = rumble / (np.max(np.abs(rumble)) + 1e-9) * 0.5
    beat_t = np.mod(t, 0.5)
    pulse = (beat_t < 0.12) * np.exp(-beat_t * 12) * np.sin(2 * np.pi * 165.0 * t) * 0.5
    bed = pad + rumble + pulse
    bed = bed / (np.max(np.abs(bed)) + 1e-9) * BED_LEVEL
    fade = int(2.0 * SR)
    ramp = np.linspace(0, 1, fade)
    bed[:fade] *= ramp
    bed[-fade:] *= ramp[::-1]
    return bed.astype(np.float32)


def make_sfx(kind, dur=1.2, seed=1):
    rng = np.random.default_rng(seed)
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float64) / SR
    if kind == "whoosh":
        env = np.sin(np.pi * np.clip(t / dur, 0, 1)) ** 2
        s = movavg(rng.standard_normal(n), 80) * env * 12
    elif kind == "clang":
        s = (np.sin(2 * np.pi * 880 * t) + 0.6 * np.sin(2 * np.pi * 1320 * t) + 0.3 * np.sin(2 * np.pi * 2210 * t)) * np.exp(-7 * t)
    elif kind == "boom":
        s = np.sin(2 * np.pi * 48 * t) * np.exp(-3.5 * t) + 0.4 * movavg(rng.standard_normal(n), 30) * np.exp(-5 * t)
    elif kind == "hiss":
        s = np.diff(rng.standard_normal(n + 1)) * 0.5 * np.minimum(1, t / 0.15) * np.exp(-np.maximum(0, t - 0.6) * 4)
    elif kind == "heartbeat":
        s = np.zeros(n)
        for off in (0.0, 0.28):
            i = np.clip(t - off, 0, None)
            s += np.where(t >= off, np.sin(2 * np.pi * 55 * i) * np.exp(-28 * i), 0)
    else:
        return None
    return (s / (np.max(np.abs(s)) + 1e-9) * 0.8).astype(np.float32)


def build_mix(voice_paths, voice_starts, sfx_events, total_sec, out_path):
    """Mix all VO clips, the ducked bed, and SFX (-12 dB vs voice) into one mono WAV."""
    n = int(round(total_sec * SR)) + SR
    voice = np.zeros(n, dtype=np.float32)
    for path, start in zip(voice_paths, voice_starts):
        clip = read_wav(path)
        o = int(round(start * SR))
        voice[o:o + len(clip)] += clip[: max(0, n - o)]
    vpeak = float(np.max(np.abs(voice))) + 1e-9

    active = (np.abs(voice) > 0.01).astype(np.float64)
    speech_env = np.clip(movavg(active, SR // 4) * 4, 0, 1)
    bed = make_bed(n) * (1.0 - 0.45 * speech_env).astype(np.float32)

    sfx = np.zeros(n, dtype=np.float32)
    for kind, start, dur in sfx_events:
        s = make_sfx(kind, dur)
        if s is None:
            continue
        o = int(round(start * SR))
        sfx[o:o + len(s)] += s[: max(0, n - o)]
    spk = float(np.max(np.abs(sfx)))
    if spk > 0:
        sfx = sfx / spk * vpeak * (10 ** (SFX_OFFSET_DB / 20.0))

    mix = voice + bed + sfx
    write_wav(out_path, mix)
    return out_path
