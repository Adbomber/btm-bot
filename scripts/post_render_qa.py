#!/usr/bin/env python3
"""Post-render QA: contact sheet, ffmpeg technical checks, Gemini review -> qa_report.json.

Standard library only. Never fails the calling job: problems are printed as warnings and
whatever could be measured is still written to qa_report.json.
"""
import base64
import datetime as dt
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

VIDEO = "output.mp4"
SHEET = "qa_contact_sheet.jpg"
REPORT = "qa_report.json"
FRAMES_DIR = "qa_frames"
MODEL = "gemini-3.5-flash-lite"
MAX_SHEET_BYTES = 1024 * 1024
NONE_DETECTED = 0  # reported value when a technical check finds nothing

PROMPT = (
    "You are a blunt viral YouTube QA analyst. Review this 4x2 contact sheet of 8 frames sampled "
    "evenly from a short-form video (the first frame is at t=1s, the opening hook). Compare it "
    "against the benchmark styles: the Symbiote v3 style (dark navy #080B14 background, thick black "
    "ink outlines, cyan/amber/red rim lights, top-left skewed badges, 1-3 word bold caps banners, "
    "2-4 second cuts, red-vs-blue split choice frame) and the Born in Lore pacing. Be direct and "
    "specific; do not flatter.\n\n"
    "Technical measurements from ffmpeg: __TECH__\n\n"
    "Respond ONLY with a JSON object with exactly these keys:\n"
    "- title (string): a working title for the video\n"
    "- overall_score (string, e.g. \"7/10\")\n"
    "- hook_score (string, e.g. \"6/10\"), judging the opening frame(s)\n"
    "- benchmark (string, exactly \"Symbiote v3 / Born in Lore\")\n"
    "- summary (string, 1-2 sentences)\n"
    "- flaws (array of strings)\n"
    "- fixes (array of strings), each actionable\n"
)


def warn(msg):
    print(f"::warning::{msg}", flush=True)


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def probe():
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height:format=duration", "-of", "json", VIDEO])
    data = json.loads(r.stdout or "{}")
    duration = float(data.get("format", {}).get("duration") or 0)
    streams = data.get("streams") or [{}]
    w, h = streams[0].get("width"), streams[0].get("height")
    resolution = f"{w}x{h}" if w and h else None
    return duration, resolution


def extract_frames(duration):
    os.makedirs(FRAMES_DIR, exist_ok=True)
    n = 8
    if duration > 2:
        end = duration - 0.5
        step = (end - 1.0) / (n - 1)
        times = [1.0 + i * step for i in range(n)]
    else:
        times = [i * max(duration, 0.1) / n for i in range(n)]
    for i, t in enumerate(times):
        run(["ffmpeg", "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", VIDEO,
             "-frames:v", "1", "-vf", "scale=640:-2", "-q:v", "5", f"{FRAMES_DIR}/f{i}.jpg"])
    return sum(os.path.exists(f"{FRAMES_DIR}/f{i}.jpg") for i in range(n))


def build_sheet():
    for qv in (7, 10, 13):
        run(["ffmpeg", "-y", "-v", "error", "-start_number", "0", "-i", f"{FRAMES_DIR}/f%d.jpg",
             "-vf", "tile=4x2", "-frames:v", "1", "-q:v", str(qv), SHEET])
        if os.path.exists(SHEET) and os.path.getsize(SHEET) <= MAX_SHEET_BYTES:
            return True
    return os.path.exists(SHEET)


def detect_black():
    """Return list of black segments, or 0 when none are detected."""
    r = run(["ffmpeg", "-hide_banner", "-nostats", "-i", VIDEO, "-an",
             "-vf", "blackdetect=d=0.1:pix_th=0.10", "-f", "null", "-"])
    segments = []
    for s, e in re.findall(r"black_start:([\d.]+) black_end:([\d.]+)", r.stderr):
        segments.append({"start": float(s), "end": float(e), "duration": round(float(e) - float(s), 2)})
    return segments or NONE_DETECTED


def detect_silence(duration):
    """Return list of silence gaps, or 0 when none are detected."""
    r = run(["ffmpeg", "-hide_banner", "-nostats", "-i", VIDEO, "-vn",
             "-af", "silencedetect=n=-50dB:d=2", "-f", "null", "-"])
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", r.stderr)]
    ends = re.findall(r"silence_end: ([\d.]+) \| silence_duration: ([\d.]+)", r.stderr)
    gaps = []
    for i, s in enumerate(starts):
        if i < len(ends):
            e, d = float(ends[i][0]), float(ends[i][1])
        else:
            e, d = duration, max(duration - s, 0.0)
        gaps.append({"start": s, "end": round(e, 2), "duration": round(d, 2)})
    return gaps or NONE_DETECTED


def call_gemini(tech):
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    with open(SHEET, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    prompt = PROMPT.replace("__TECH__", json.dumps(tech))
    body = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
        ]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.4},
    }
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
           f"?key={key}")
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Gemini API returned HTTP {e.code}") from None
    except Exception as e:
        raise RuntimeError(f"Gemini API request failed ({type(e).__name__})") from None
    text = payload["candidates"][0]["content"]["parts"][0]["text"].strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    result = json.loads(text)
    if not isinstance(result, dict):
        raise RuntimeError("Gemini response was not a JSON object")
    return result


def normalize_review(raw):
    out = {}
    for k in ("title", "overall_score", "hook_score", "benchmark", "summary"):
        out[k] = str(raw.get(k, "")).strip()
    for k in ("flaws", "fixes"):
        v = raw.get(k, [])
        out[k] = [str(x) for x in v] if isinstance(v, list) else [str(v)]
    return out


def main():
    tech = {"duration": None, "resolution": None, "black_frames": NONE_DETECTED,
            "silence_gaps": NONE_DETECTED}
    report = {}
    ai_status = "skipped"
    try:
        if not os.path.exists(VIDEO):
            raise RuntimeError(f"{VIDEO} not found")
        try:
            duration, resolution = probe()
            tech["duration"] = round(duration, 2)
            tech["resolution"] = resolution
        except Exception as e:
            warn(f"ffprobe failed: {e}")
            duration = 0.0
        try:
            tech["black_frames"] = detect_black()
        except Exception as e:
            warn(f"blackdetect failed: {e}")
        try:
            tech["silence_gaps"] = detect_silence(duration)
        except Exception as e:
            warn(f"silencedetect failed: {e}")
        try:
            n = extract_frames(duration)
            if n < 8:
                warn(f"only {n}/8 frames extracted")
            if not build_sheet():
                raise RuntimeError("contact sheet was not created")
            if os.path.getsize(SHEET) > MAX_SHEET_BYTES:
                warn("contact sheet is over 1 MB")
        except Exception as e:
            warn(f"contact sheet step failed: {e}")
        try:
            if not os.path.exists(SHEET):
                raise RuntimeError("no contact sheet available for review")
            report.update(normalize_review(call_gemini(tech)))
            ai_status = "ok"
        except Exception as e:
            ai_status = f"unavailable: {e}"
            warn(f"Gemini review skipped: {e}")
    except Exception as e:
        ai_status = f"unavailable: {e}"
        warn(f"post-render QA error: {e}")
    finally:
        for k in ("title", "overall_score", "hook_score", "benchmark", "summary", "flaws", "fixes"):
            report.setdefault(k, [] if k in ("flaws", "fixes") else None)
        if not report.get("title"):
            report["title"] = os.environ.get("TITLE") or None
        if not report.get("benchmark"):
            report["benchmark"] = "Symbiote v3 / Born in Lore"
        report["run_id"] = os.environ.get("RUN_ID", "")
        report["generated_at"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        report["model"] = MODEL
        report["ai_status"] = ai_status
        report["technical"] = tech
        with open(REPORT, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BaseException as e:  # never fail the job
        warn(f"post-render QA crashed: {e}")
        sys.exit(0)
