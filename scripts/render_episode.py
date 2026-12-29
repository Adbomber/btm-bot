#!/usr/bin/env python3
"""Entry point: scene script -> Edge-TTS voiceover -> HTML5 canvas frames -> 1920x1080 30fps output.mp4."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from episode import audio, render, timeline, voice  # noqa: E402
from episode.parser import parse_script  # noqa: E402

TMP = "tmp_render"
OUT = "output.mp4"


def main():
    title = os.environ.get("TITLE", "").strip() or "EPISODE"
    text = os.environ.get("SCRIPT_TEXT", "").strip()
    if not text:
        raise SystemExit("SCRIPT_TEXT is empty.")
    os.makedirs(TMP, exist_ok=True)

    scenes = parse_script(text)
    print(f"Parsed {len(scenes)} scenes", flush=True)

    clips = [voice.synth_line(sc.vo, os.path.join(TMP, f"vo_{sc.index:02d}")) for sc in scenes]
    tl, voice_starts, sfx_events = timeline.build(scenes, clips, title)

    mix_path = os.path.join(TMP, "mix.wav")
    audio.build_mix([c.path for c in clips], voice_starts, sfx_events, tl["duration"], mix_path)

    with open(os.path.join(TMP, "timeline.json"), "w", encoding="utf-8") as fh:
        json.dump(tl, fh, indent=2)

    render.render_video(tl, mix_path, OUT)
    print(f"Wrote {OUT} ({tl['duration']:.1f}s, {len(scenes)} scenes)", flush=True)


if __name__ == "__main__":
    main()
