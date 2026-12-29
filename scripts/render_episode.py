#!/usr/bin/env python3
"""Entry point: scene script -> Edge-TTS voiceover -> HTML5 canvas frames -> 1920x1080 30fps output.mp4.

Total video length is hard-capped at timeline.MAX_TOTAL (60s): if the voiceover would exceed it, the
voice clips are time-compressed (pitch preserved) before the timeline is built.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from episode import audio, render, timeline, voice  # noqa: E402
from episode.parser import parse_script  # noqa: E402

TMP = "tmp_render"
OUT = "output.mp4"


def main():
    started = time.monotonic()
    title = os.environ.get("TITLE", "").strip() or "EPISODE"
    text = os.environ.get("SCRIPT_TEXT", "").strip()
    if not text:
        raise SystemExit("SCRIPT_TEXT is empty.")
    os.makedirs(TMP, exist_ok=True)

    scenes = parse_script(text)
    print(f"Parsed {len(scenes)} scenes", flush=True)

    clips = [voice.synth_line(sc.vo, os.path.join(TMP, f"vo_{sc.index:02d}")) for sc in scenes]
    voice_total = sum(c.duration for c in clips)
    print(f"Voiceover total: {voice_total:.2f}s", flush=True)

    ratio = timeline.solve_ratio([c.duration for c in clips])
    if ratio > 1.0:
        print(f"Voiceover exceeds {timeline.MAX_TOTAL:.0f}s budget; compressing voice by {ratio:.3f}x", flush=True)
        clips = [voice.speed_clip(c, ratio, os.path.join(TMP, f"fit_{i:02d}")) for i, c in enumerate(clips)]

    tl, voice_starts, sfx_events = timeline.build(scenes, clips, title)
    if tl["duration"] > timeline.MAX_TOTAL + 1e-6:
        raise SystemExit(f"Timeline {tl['duration']:.2f}s exceeds {timeline.MAX_TOTAL:.0f}s cap")

    mix_path = os.path.join(TMP, "mix.wav")
    audio.build_mix([c.path for c in clips], voice_starts, sfx_events, tl["duration"], mix_path)

    with open(os.path.join(TMP, "timeline.json"), "w", encoding="utf-8") as fh:
        json.dump(tl, fh, indent=2)

    render.render_video(tl, mix_path, OUT)
    elapsed = time.monotonic() - started
    print(f"Wrote {OUT} ({tl['duration']:.1f}s, {len(scenes)} scenes) in {elapsed:.0f}s wall clock", flush=True)


if __name__ == "__main__":
    main()
