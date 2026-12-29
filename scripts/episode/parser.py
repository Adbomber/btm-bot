"""Strict tag-aware scene parser.

Only lines carrying an explicit tag (VO, BADGE, BANNER, VISUAL, SFX, TITLE) are read.
Headers, bullet spec lines, word counts and other markdown noise are ignored.
A scene is formed by the tag structure: a repeated VO/BADGE/etc. starts a new scene.
"""
import re
from dataclasses import dataclass, field

# Matches: "VO: x", "**VO:** x", "* **VO:** x", "- VO: x", "**VO**: x", "__VO:__ x"
TAG_RE = re.compile(
    r"^\s*(?:[-*+]\s+)?(?:\*\*|__)?\s*(BADGE|BANNER|VO|VISUAL|SFX|TITLE)\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?\s*(.*?)\s*$",
    re.I,
)
# Bare all-caps form for BADGE / BANNER only (e.g. "BADGE DAY 1"). Lowercase prose is never matched.
BARE_RE = re.compile(r"^\s*(?:[-*+]\s+)?(?:\*\*|__)?\s*(BADGE|BANNER)(?:\*\*|__)?\s+(\S.*?)\s*$")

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
    title: str = ""
    badge: str = ""
    vo: str = ""
    visual: str = ""
    banner: str = ""
    sfx: list = field(default_factory=list)


def _clean(s):
    """Collapse whitespace and strip markdown emphasis/code markers from a tag value."""
    s = re.sub(r"\*\*|__|`", "", s or "")
    return re.sub(r"\s+", " ", s).strip()


def clamp_banner(text):
    """Impact banners are 1-3 words, bold ALL CAPS."""
    words = re.findall(r"[A-Za-z0-9']+", text or "")
    return " ".join(words[:BANNER_MAX_WORDS]).upper()


def _match_tag(line):
    m = TAG_RE.match(line)
    if m:
        return m.group(1).upper(), m.group(2)
    m = BARE_RE.match(line)
    if m:
        return m.group(1).upper(), m.group(2)
    return None


def parse_script(text):
    """Return a list of Scene objects built only from recognized tags.

    Raises ValueError if no VO tags are found, so non-tagged text is never sent to TTS.
    """
    scenes = []
    cur = None

    def close():
        nonlocal cur
        if cur is not None and cur.vo:
            scenes.append(cur)
        cur = None

    for raw in text.splitlines():
        hit = _match_tag(raw)
        if hit is None:
            # Untagged lines (headers, spec bullets, word counts, prose) are ignored.
            continue
        key, val = hit
        val = _clean(val)
        if cur is None:
            cur = Scene()
        if key == "SFX":
            if val:
                cur.sfx.append(val)
            continue
        k = key.lower()
        # A repeated tag means the next scene has started.
        if (k == "vo" and cur.vo) or (k != "vo" and getattr(cur, k)):
            close()
            cur = Scene()
        setattr(cur, k, val)
    close()

    if not scenes:
        raise ValueError("No VO: tags found; refusing to synthesize untagged text.")

    for i, sc in enumerate(scenes, 1):
        sc.index = i
        if not sc.badge:
            sc.badge = f"SCENE {i}/{len(scenes)}"
        if not sc.visual:
            sc.visual = DEFAULT_VISUALS[(i - 1) % len(DEFAULT_VISUALS)]
        sc.banner = clamp_banner(sc.banner)
    return scenes
