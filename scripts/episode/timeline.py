"""Builds the scene timeline: timings from VO length, caption chunks from edge-tts word boundaries."""
import re

from .audio import sfx_kind

LEAD = 0.20  # pre-roll before each VO line
TAIL = 0.30  # short breath between scenes (no dead air)
MIN_DUR = 3.0
MAX_TOTAL = 60.0  # hard ceiling on total video length (seconds)
MAX_CAPTION_WORDS = 6
FIT_MARGIN = 0.2  # keep a small safety gap under MAX_TOTAL
MAX_SPEEDUP = 2.0  # atempo ceiling per clip


def _captions(text, clip, vstart):
    if not clip.words:
        toks = text.split()
        chunks = [toks[i:i + MAX_CAPTION_WORDS] for i in range(0, len(toks), MAX_CAPTION_WORDS)]
        step = clip.duration / max(1, len(chunks))
        return [
            {"text": " ".join(c), "start": vstart + i * step, "end": vstart + (i + 1) * step}
            for i, c in enumerate(chunks)
        ]

    groups, cur = [], []
    for off, dur, word in clip.words:
        cur.append((off, dur, word))
        if len(cur) >= MAX_CAPTION_WORDS or re.search(r"[.!?,;:]$", word):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    caps = []
    for g in groups:
        start = vstart + g[0][0]
        end = vstart + g[-1][0] + g[-1][1]
        caps.append({"text": " ".join(w for _, _, w in g), "start": start, "end": end})
    for i in range(len(caps) - 1):
        caps[i]["end"] = min(caps[i]["end"], caps[i + 1]["start"] - 0.02)
    for c in caps:
        c["end"] = max(c["end"], c["start"] + 0.2)
    return caps


def scene_duration(voice_len):
    """Duration of one scene for a VO clip of voice_len seconds (no fallback padding beyond MIN_DUR)."""
    return max(MIN_DUR, LEAD + voice_len + TAIL)


def solve_ratio(voice_lens, limit=MAX_TOTAL - FIT_MARGIN):
    """Smallest speed-up ratio (>=1.0) so the summed scene durations fit under limit."""
    def total(r):
        return sum(scene_duration(v / r) for v in voice_lens)

    if total(1.0) <= limit:
        return 1.0
    if total(MAX_SPEEDUP) > limit:
        raise SystemExit(
            f"Script cannot fit in {MAX_TOTAL:.0f}s even at {MAX_SPEEDUP:.1f}x voice speed; shorten the script."
        )
    lo, hi = 1.0, MAX_SPEEDUP
    for _ in range(40):
        mid = (lo + hi) / 2
        if total(mid) > limit:
            lo = mid
        else:
            hi = mid
    return hi


def build(scenes, clips, title):
    """Return (timeline dict for the renderer, voice start times, sfx events)."""
    t = 0.0
    voice_starts, sfx_events, out_scenes = [], [], []
    for sc, clip in zip(scenes, clips):
        dur = scene_duration(clip.duration)
        vstart = t + LEAD
        out_scenes.append({
            "index": sc.index,
            "start": t,
            "dur": dur,
            "badge": sc.badge,
            "banner": sc.banner,
            "visual": sc.visual,
            "captions": _captions(sc.vo, clip, vstart),
        })
        voice_starts.append(vstart)
        for s in sc.sfx:
            kind = sfx_kind(s)
            if kind:
                sfx_events.append((kind, t, 1.2))
        t += dur
    timeline = {"title": title, "duration": t, "scenes": out_scenes}
    return timeline, voice_starts, sfx_events
