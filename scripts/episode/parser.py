"""Scene script parser: BADGE/VO/VISUAL/BANNER/SFX tags, or auto-split of plain text into 5-6 scenes."""
import re
from dataclasses import dataclass, field

TAG_RE = re.compile(r"^\s*[-*]?\s*(BADGE|VO|VISUAL|BANNER|SFX)\s*[:\-]\s*(.*?)\s*$", re.I)
SCENE_WORD_RE = re.compile(r"^\s*scene\s*\d{1,2}\s*[.):\-]?\s*(.*?)\s*$", re.I)
SCENE_NUM_RE = re.compile(r"^\s*\d{1,2}\s*[.)]\s*(.*?)\s*$")

DEFAULT_VISUALS = [
    "rain-soaked city skyline at night, rim light",
    "close-up hero, rim light, speedlines",
    "embers drifting over a dark alley",
    "glowing control room, HUD screens",
    "rooftop showdown, lightning and speedlines",
    "final stand over a dark skyline",
]

BANNER_MAX_WORDS = 3


@dataclass
class Scene:
    index: int = 0
    badge: str = ""
    vo: str = ""
    visual: str = ""
    banner: str = ""
    sfx: list = field(default_factory=list)


def _clean(s):
    return re.sub(r"\s+", " ", s).strip()


def clamp_banner(text):
    """Impact banners are 1-3 words, bold ALL CAPS."""
    words = re.findall(r"[A-Za-z0-9']+", text or "")
    return " ".join(words[:BANNER_MAX_WORDS]).upper()


def parse_script(text):
    """Return a list of Scene objects. Falls back to auto_split when no VO tags exist."""
    scenes = []
    cur = None
    last = None

    def close():
        nonlocal cur
        if cur is not None and cur.vo:
            scenes.append(cur)
        cur = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            last = None
            continue
        head = SCENE_WORD_RE.match(line) or SCENE_NUM_RE.match(line)
        if head:
            close()
            last = None
            line = head.group(1)
            if not line:
                continue
        tag = TAG_RE.match(line)
        if tag:
            key = tag.group(1).upper()
            val = _clean(tag.group(2))
            if cur is None:
                cur = Scene()
            if key == "SFX":
                if val:
                    cur.sfx.append(val)
                last = "SFX"
                continue
            k = key.lower()
            if (k in ("vo", "badge") and cur.vo) or getattr(cur, k):
                close()
                cur = Scene()
            setattr(cur, k, val)
            last = k
        elif cur is not None and last in ("vo", "badge", "visual", "banner"):
            setattr(cur, last, _clean(getattr(cur, last) + " " + line))
    close()

    if not scenes:
        return auto_split(text)

    for i, sc in enumerate(scenes, 1):
        sc.index = i
        if not sc.badge:
            sc.badge = f"SCENE {i}/{len(scenes)}"
        if not sc.visual:
            sc.visual = DEFAULT_VISUALS[(i - 1) % len(DEFAULT_VISUALS)]
        sc.banner = clamp_banner(sc.banner)
    return scenes


def auto_split(text):
    """Split plain prose into 5 or 6 scenes, snapping cuts to sentence ends where possible."""
    words = _clean(text).split(" ")
    if len(words) < 5:
        raise ValueError("Script is too short to render (need at least 5 words).")
    n = 6 if len(words) >= 60 else 5
    ends = {i + 1 for i, w in enumerate(words) if re.search(r"[.!?][\"')\]]*$", w)}

    bounds = [0]
    for k in range(1, n):
        lo = bounds[-1] + 1
        hi = len(words) - (n - k)
        ideal = min(max(round(k * len(words) / n), lo), hi)
        tol = max(3, len(words) // (n * 3))
        cands = [e for e in ends if lo <= e <= hi and abs(e - ideal) <= tol]
        bounds.append(min(cands, key=lambda e: abs(e - ideal)) if cands else ideal)
    bounds.append(len(words))

    scenes = []
    for i in range(n):
        seg = words[bounds[i]:bounds[i + 1]]
        if i == 0:
            sfx = ["whoosh"]
        elif i == n - 1:
            sfx = ["boom"]
        else:
            sfx = []
        scenes.append(Scene(
            index=i + 1,
            badge=f"DAY 1 - SCENE {i + 1}",
            vo=" ".join(seg),
            visual=DEFAULT_VISUALS[i % len(DEFAULT_VISUALS)],
            banner=clamp_banner(" ".join(seg)),
            sfx=sfx,
        ))
    return scenes
