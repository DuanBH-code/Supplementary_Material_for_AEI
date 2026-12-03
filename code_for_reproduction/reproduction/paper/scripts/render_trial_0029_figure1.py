"""Render a conference-style overview figure (Figure 1) of the trial_0029 policy.

The artwork is hand-laid SVG so that every module, tensor shape and arrow is
placed deliberately. Content follows the frozen historical implementation
``paper/evidence/trial_0029_rl.py`` (commit 3a8d7cd) and the saved-weight
audit: the attention-to-logit scale is learned, the distance scale is fixed at
0.5, and the two rescue/medical biases stay at 0 (drawn dashed).

Outputs ``paper/figures/12_trial_0029_figure1.{svg,png,pdf}``. PNG and PDF are
rasterised/printed by headless Google Chrome.
"""
from __future__ import annotations

import os
import random
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

# Version02 paths (2026-10-19 migration): outputs go to Version02/figures/.
ROOT = Path(__file__).resolve().parents[1]          # paper/Version02
OUT = ROOT / "figures"
STEM = "12_trial_0029_figure1"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

W, H = 1500, 668

SANS = "'Helvetica Neue', Helvetica, Arial, sans-serif"
SERIF = "'Times New Roman', Times, serif"

INK = "#1f2430"
MUTED = "#69707d"
LINE = "#4b5563"
ACCENT = "#ee7a12"
ACCENT_DARK = "#c45a00"
ENC_FILL, ENC_EDGE = "#e3edf9", "#4f7cb8"
POL_FILL, POL_EDGE = "#ece8f6", "#6a58a6"
GREY_FILL, GREY_EDGE = "#f1f2f4", "#9aa1ab"

UNIT_COLORS = {
    "drone": "#3d8fd6",
    "search": "#8a63c9",
    "rescue": "#22a184",
    "medical": "#e04f5f",
    "clearance": "#b07d3c",
}
UNIT_ORDER = ["drone"] * 3 + ["search"] * 2 + ["rescue"] * 4 + ["medical"] + ["clearance"] * 2

PANEL_FILLS = {
    "a": ("#f8f6f1", "#e3ddd0"),
    "b": ("#f4f7fc", "#d9e3f1"),
    "c": ("#f7f5fb", "#e2dcef"),
    "d": ("#f7f7f8", "#e2e4e8"),
    "e": ("#f7f7f8", "#e2e4e8"),
}

els: list[str] = []


def add(s: str) -> None:
    els.append(s)


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def rect(x, y, w, h, fill="none", stroke="none", sw=1.2, rx=6, dash=None, opacity=None, extra=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    o = f' opacity="{opacity}"' if opacity is not None else ""
    add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}{o} {extra}/>')


def text(x, y, s, size=14, anchor="middle", weight="normal", color=INK, family=SANS,
         style="normal", extra=""):
    add(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{family}" font-size="{size}" '
        f'text-anchor="{anchor}" font-weight="{weight}" font-style="{style}" fill="{color}" '
        f'{extra}>{esc(s)}</text>')


_TOKEN = re.compile(r"(\*[^*]+\*|_\{(?:[^{}]|\{[^{}]*\})*\}|\^\{(?:[^{}]|\{[^{}]*\})*\})")


def math(x, y, src, size=15, anchor="middle", color=INK, weight="normal", family=SANS):
    """Tiny markup: *x* italic serif variable, _{..} subscript, ^{..} superscript."""
    spans = []
    offset = 0.0
    for tok in _TOKEN.split(src):
        if not tok:
            continue
        if tok.startswith("_{") or tok.startswith("^{"):
            body = tok[2:-1]
            target = 0.32 * size if tok[0] == "_" else -0.42 * size
            sub_size = size * 0.68
            for part in re.split(r"(\*[^*]+\*)", body):
                if not part:
                    continue
                ital = part.startswith("*")
                content = part[1:-1] if ital else part
                if not ital:
                    content = content.replace(" ", "\u00a0")
                fam = SERIF if ital else family
                sty = "italic" if ital else "normal"
                dy = target - offset
                offset = target
                spans.append(f'<tspan dy="{dy:.2f}" font-size="{sub_size:.1f}" font-family="{fam}" '
                             f'font-style="{sty}">{esc(content)}</tspan>')
            continue
        ital = tok.startswith("*")
        content = tok[1:-1] if ital else tok
        if not ital:
            content = content.replace(" ", "\u00a0")
        fam = SERIF if ital else family
        sty = "italic" if ital else "normal"
        fs = size * 1.08 if ital else size
        dy = -offset
        offset = 0.0
        spans.append(f'<tspan dy="{dy:.2f}" font-size="{fs:.1f}" font-family="{fam}" '
                     f'font-style="{sty}">{esc(content)}</tspan>')
    add(f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" fill="{color}" xml:space="preserve" '
        f'font-weight="{weight}" font-family="{family}" font-size="{size}">{"".join(spans)}</text>')


def line(x1, y1, x2, y2, color=LINE, sw=1.4, dash=None, marker=None, opacity=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    o = f' opacity="{opacity}"' if opacity is not None else ""
    add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" '
        f'stroke-width="{sw}" stroke-linecap="round"{d}{m}{o}/>')


def path(d, color=LINE, sw=1.4, dash=None, marker=None, fill="none", opacity=None, cap="round",
         join="round", extra=""):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    o = f' opacity="{opacity}"' if opacity is not None else ""
    add(f'<path d="{d}" fill="{fill}" stroke="{color}" stroke-width="{sw}" stroke-linecap="{cap}" '
        f'stroke-linejoin="{join}"{ds}{m}{o} {extra}/>')


def circle(cx, cy, r, fill="none", stroke="none", sw=1.2, opacity=None, dash=None):
    o = f' opacity="{opacity}"' if opacity is not None else ""
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}"{o}{d}/>')


def trapezoid(x, y, w, h, fill, stroke, shrink=0.22, label=None, sub=None, size=13):
    """Narrowing block used for MLP encoders (left edge tall, right edge short)."""
    s = h * shrink
    add(f'<path d="M{x},{y} L{x + w},{y + s} L{x + w},{y + h - s} L{x},{y + h} Z" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.3" stroke-linejoin="round"/>')
    if label:
        math(x + w / 2, y + h / 2 + (size * 0.35 if not sub else -2), label, size=size)
    if sub:
        text(x + w / 2, y + h / 2 + size * 0.95, sub, size=size - 3, color=MUTED)


def plus_node(cx, cy, r=12, color=INK, fill="#ffffff"):
    circle(cx, cy, r, fill=fill, stroke=color, sw=1.6)
    line(cx - r * 0.55, cy, cx + r * 0.55, cy, color=color, sw=1.8)
    line(cx, cy - r * 0.55, cx, cy + r * 0.55, color=color, sw=1.8)


def panel(key, x, y, w, h, title):
    fill, edge = PANEL_FILLS[key]
    rect(x, y, w, h, fill=fill, stroke=edge, sw=1.2, rx=12)
    add(f'<text x="{x + 14:.2f}" y="{y + 25:.2f}" font-family="{SANS}" font-size="17" '
        f'fill="{INK}"><tspan font-weight="bold">({key})</tspan>'
        f'<tspan font-weight="bold" dx="6">{esc(title)}</tspan></text>')


# ---------------------------------------------------------------------------
# Icons
# ---------------------------------------------------------------------------

def unit_badge(cx, cy, kind, r=9.5, ring=True):
    c = UNIT_COLORS[kind]
    if ring:
        circle(cx, cy, r + 1.8, fill="#ffffff")
    circle(cx, cy, r, fill=c)
    w = "#ffffff"
    k = r / 9.5
    if kind == "drone":
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            line(cx, cy, cx + dx * 4.2 * k, cy + dy * 4.2 * k, color=w, sw=1.3 * k)
            circle(cx + dx * 4.6 * k, cy + dy * 4.6 * k, 2.1 * k, fill=c, stroke=w, sw=1.1 * k)
        circle(cx, cy, 1.6 * k, fill=w)
    elif kind == "search":
        circle(cx - 1.2 * k, cy - 1.2 * k, 3.4 * k, stroke=w, sw=1.6 * k)
        line(cx + 1.3 * k, cy + 1.3 * k, cx + 4.6 * k, cy + 4.6 * k, color=w, sw=1.9 * k)
    elif kind == "rescue":
        rect(cx - 5.4 * k, cy - 3.2 * k, 6.6 * k, 4.6 * k, fill=w, rx=0.8 * k)
        add(f'<path d="M{cx + 1.6 * k},{cy - 1.6 * k} L{cx + 3.9 * k},{cy - 1.6 * k} '
            f'L{cx + 5.6 * k},{cy + 0.2 * k} L{cx + 5.6 * k},{cy + 1.4 * k} L{cx + 1.6 * k},{cy + 1.4 * k} Z" '
            f'fill="{w}"/>')
        circle(cx - 3.0 * k, cy + 2.9 * k, 1.5 * k, fill=w)
        circle(cx + 3.4 * k, cy + 2.9 * k, 1.5 * k, fill=w)
    elif kind == "medical":
        rect(cx - 1.5 * k, cy - 5 * k, 3 * k, 10 * k, fill=w, rx=0.6)
        rect(cx - 5 * k, cy - 1.5 * k, 10 * k, 3 * k, fill=w, rx=0.6)
    elif kind == "clearance":
        add(f'<path d="M{cx},{cy - 6 * k} L{cx + 3.9 * k},{cy + 3.6 * k} L{cx - 3.9 * k},{cy + 3.6 * k} Z" '
            f'fill="{w}" stroke="{w}" stroke-width="{0.8 * k}" stroke-linejoin="round"/>')
        rect(cx - 2.6 * k, cy - 1.1 * k, 5.2 * k, 1.7 * k, fill=c, rx=0)
        rect(cx - 5.6 * k, cy + 3.6 * k, 11.2 * k, 1.9 * k, fill=w, rx=0.8 * k)


# ---------------------------------------------------------------------------
# Shared attention pattern (same matrix in panel b and panel c)
# ---------------------------------------------------------------------------

rng = random.Random(29)
PREFS = {
    "drone": [2, 7, 13, 21, 30],
    "search": [5, 11, 18, 26],
    "rescue": [3, 9, 15, 22, 28, 33],
    "medical": [9, 22],
    "clearance": [1, 17, 24],
}
ATTN = []
for u, kind in enumerate(UNIT_ORDER):
    row = [rng.random() * 0.28 for _ in range(36)]
    picks = rng.sample(PREFS[kind], k=min(3, len(PREFS[kind])))
    for j in picks:
        row[j] = 0.75 + rng.random() * 0.25
        for nb in (j - 1, j + 1):
            if 0 <= nb < 36:
                row[nb] = max(row[nb], 0.35 + rng.random() * 0.25)
    ATTN.append(row)


def lerp_color(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(a[i] + (b[i] - a[i]) * t):02x}" for i in range(3))


def heat(v):
    if v < 0.5:
        return lerp_color("#fff6ec", "#f9b366", v / 0.5)
    return lerp_color("#f9b366", "#c84f00", (v - 0.5) / 0.5)


def grid(x, y, rows, cols, cell, color_fn, stroke="#ffffff", sw=0.35, frame=INK):
    for r in range(rows):
        for c in range(cols):
            add(f'<rect x="{x + c * cell:.2f}" y="{y + r * cell:.2f}" width="{cell:.2f}" '
                f'height="{cell:.2f}" fill="{color_fn(r, c)}" stroke="{stroke}" stroke-width="{sw}"/>')
    rect(x, y, cols * cell, rows * cell, stroke=frame, sw=0.9, rx=0)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def defs():
    def arrow(mid, color, size=7):
        return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="{size}" '
                f'markerHeight="{size}" orient="auto-start-reverse" markerUnits="userSpaceOnUse">'
                f'<path d="M0,0.6 L10,5 L0,9.4 L2.6,5 Z" fill="{color}"/></marker>')

    add("<defs>")
    add(arrow("arr", LINE, 9))
    add(arrow("arr_s", LINE, 7))
    add(arrow("arr_acc", ACCENT, 14))
    add(arrow("arr_mut", "#9aa1ab", 8))
    add(arrow("arr_red", "#b23b3b", 9))
    for k, c in UNIT_COLORS.items():
        add(arrow(f"arr_{k}", c, 7))
    add("</defs>")


def hatched(x, y, w, h, stroke, sw=0.5, step=3.5):
    """Grey cell with diagonal strokes, drawn as plain vectors (no SVG pattern)."""
    add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="#e6e7ea"/>')
    t = -h
    while t < w:
        x1, y1 = x + t, y + h
        x2, y2 = x + t + h, y
        if x1 < x:
            y1 -= x - x1
            x1 = x
        if x2 > x + w:
            y2 += x2 - (x + w)
            x2 = x + w
        if x2 > x1:
            add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="#9ca2ab" '
                f'stroke-width="0.9"/>')
        t += step
    rect(x, y, w, h, stroke=stroke, sw=sw, rx=0)


def draw_panel_a():
    panel("a", 14, 44, 370, 468, "Post-earthquake rescue environment")
    mx, my, mw, mh = 28, 80, 342, 250
    rect(mx, my, mw, mh, fill="#efeae0", stroke="#d8d0c0", sw=1, rx=8)
    add(f'<clipPath id="mapclip"><rect x="{mx}" y="{my}" width="{mw}" height="{mh}" rx="8"/></clipPath>')
    add('<g clip-path="url(#mapclip)">')
    roads = [
        "M20 174 C 120 166, 250 188, 380 178",
        "M150 70 C 144 160, 160 250, 151 340",
        "M290 70 L 286 340",
        "M151 252 C 200 262, 240 290, 286 300",
        "M20 282 L 151 272",
    ]
    for d in roads:
        path(d, color="#d3cbbb", sw=12, cap="butt")
    for d in roads:
        path(d, color="#fbfaf6", sw=8.5, cap="butt")
    add("</g>")
    # Blocked road segment
    path("M281 222 L 293 222 L 291 246 L 279 246 Z", color="#b23b3b", sw=1, fill="#e8b2a6")
    for dx, dy in ((280, 226), (286, 233), (282, 240), (288, 228), (284, 244)):
        circle(dx, dy, 1.9, fill="#8b5a44")
    line(276, 228, 296, 241, color="#b23b3b", sw=2.2)
    line(296, 228, 276, 241, color="#b23b3b", sw=2.2)

    damage = {
        "intact": ("#e4e1da", "#bdb6aa"),
        "moderate": ("#e9cfae", "#c3a27c"),
        "severe": ("#dc9a83", "#b76f58"),
        "collapsed": ("#a8594a", "#7f3d31"),
    }
    buildings = [
        (44, 92, 38, 30, "intact", 0), (96, 94, 40, 24, "severe", 2), (48, 132, 32, 28, "moderate", 0),
        (94, 128, 38, 30, "collapsed", 3), (172, 92, 46, 30, "moderate", 1), (230, 94, 42, 26, "intact", 0),
        (176, 134, 32, 28, "collapsed", 2), (220, 132, 50, 28, "severe", 2), (304, 92, 52, 30, "intact", 0),
        (308, 132, 42, 28, "moderate", 1), (40, 196, 46, 32, "severe", 2), (100, 198, 36, 46, "intact", 0),
        (44, 292, 42, 28, "moderate", 1), (172, 200, 42, 34, "severe", 3), (232, 204, 38, 30, "intact", 0),
        (176, 290, 46, 28, "moderate", 0), (304, 196, 46, 38, "collapsed", 3), (310, 262, 42, 44, "intact", 0),
        (96, 296, 38, 26, "intact", 0),
    ]
    for (x, y, w, h, dmg, surv) in buildings:
        f, s = damage[dmg]
        rect(x, y, w, h, fill=f, stroke=s, sw=1, rx=2.5)
        if dmg == "collapsed":
            path(f"M{x + 4},{y + 5} L{x + w * 0.45},{y + h * 0.55} L{x + w * 0.3},{y + h * 0.7} "
                 f"L{x + w - 4},{y + h - 4}", color="#f3e6df", sw=1.1)
        for i in range(surv):
            sx = x + w - 6 - i * 7
            circle(sx, y + 6, 2.7, fill="#ffffff", stroke="#d23a3a", sw=1.4)

    # Drone scan footprints
    for (cx, cy) in ((116, 104), (246, 146), (326, 214)):
        circle(cx, cy, 21, fill=UNIT_COLORS["drone"], opacity=0.13)
        circle(cx, cy, 21, stroke=UNIT_COLORS["drone"], sw=0.9, dash="2.5 2.5", opacity=0.7)

    # Dispatch intents (dashed)
    path("M154 238 C 166 232, 180 226, 190 219", color=UNIT_COLORS["rescue"], sw=1.6, dash="3 2.4",
         marker="arr_rescue")
    path("M150 148 C 142 146, 138 144, 133 142", color=UNIT_COLORS["search"], sw=1.6, dash="3 2.4",
         marker="arr_search")
    path("M286 262 C 286 256, 286 252, 286 249", color=UNIT_COLORS["clearance"], sw=1.6, dash="3 2.4",
         marker="arr_clearance")
    path("M124 266 C 110 258, 90 238, 76 230", color=UNIT_COLORS["medical"], sw=1.6, dash="3 2.4",
         marker="arr_medical")

    placements = [
        ("drone", 116, 104), ("drone", 246, 146), ("drone", 326, 214),
        ("search", 151, 150), ("search", 210, 178),
        ("rescue", 104, 171), ("rescue", 288, 160), ("rescue", 152, 240), ("rescue", 248, 290),
        ("medical", 128, 270),
        ("clearance", 286, 270), ("clearance", 58, 175),
    ]
    for kind, x, y in placements:
        unit_badge(x, y, kind, r=8.2)

    # Legend
    labels = [("drone", "Drone ×3"), ("search", "Search ×2"), ("rescue", "Rescue ×4"),
              ("medical", "Medical ×1"), ("clearance", "Clearance ×2")]
    slots = [(34, 346), (146, 346), (258, 346), (34, 368), (146, 368)]
    for (kind, lab), (x, y) in zip(labels, slots):
        unit_badge(x + 7, y, kind, r=7.6, ring=False)
        text(x + 19, y + 4.5, lab, size=12, anchor="start", color=INK)
    circle(265, 368, 2.9, fill="#ffffff", stroke="#d23a3a", sw=1.5)
    text(277, 372.5, "survivor", size=12, anchor="start", color=INK)
    ly2 = 390
    items = [("intact", "intact"), ("moderate", "moderate"), ("severe", "severe"), ("collapsed", "collapsed")]
    text(34, ly2 + 4, "Damage:", size=11.5, anchor="start", color=MUTED)
    x = 86
    for key, lab in items:
        f, s = damage[key]
        rect(x, ly2 - 5, 12, 10, fill=f, stroke=s, sw=0.9, rx=1.5)
        text(x + 16, ly2 + 4, lab, size=11.5, anchor="start", color=INK)
        x += 16 + len(lab) * 6.0 + 9

    # Task chain
    ty = 420
    text(28, ty - 6, "Task chain per building", size=12.5, anchor="start", weight="bold", color=INK)
    chips = [("Scan", "drone"), ("Search", "search"), ("Discover", "search"),
             ("Triage", "medical"), ("Rescue", "rescue")]
    cw, gap = 54, 18
    x = 30
    for i, (lab, kind) in enumerate(chips):
        c = UNIT_COLORS[kind]
        rect(x, ty + 4, cw, 22, fill=lerp_color(c, "#ffffff", 0.82), stroke=c, sw=1.3, rx=11)
        text(x + cw / 2, ty + 19.5, lab, size=12, color=lerp_color(c, "#000000", 0.35), weight="bold")
        if i < len(chips) - 1:
            line(x + cw + 3, ty + 15, x + cw + gap - 3, ty + 15, color=LINE, sw=1.3, marker="arr_s")
        x += cw + gap
    c = UNIT_COLORS["clearance"]
    rect(30, ty + 36, 98, 22, fill=lerp_color(c, "#ffffff", 0.82), stroke=c, sw=1.3, rx=11)
    text(79, ty + 51.5, "Clear roads", size=12, color=lerp_color(c, "#000000", 0.35), weight="bold")
    text(136, ty + 51.5, "restores ground access along the chain", size=11.5, anchor="start",
         color=MUTED)
    text(28, ty + 79, "36 buildings · 100 survivors · 12 units · 240 steps (72 h)", size=11.5,
         anchor="start", color=MUTED)


def draw_panel_b():
    panel("b", 398, 44, 520, 468, "Entity-centric encoder")
    # --- Building tokens ---
    bx, by = 414, 104
    text(bx + 26, by - 8, "Buildings", size=13, weight="bold")
    for i in range(8):
        y = by + i * 15
        rect(bx, y, 52, 11, fill="#e9e4da", stroke="#b9ae9c", sw=0.9, rx=2.5)
        rect(bx + 2, y + 2, 18, 7, fill="#d7cbb7", rx=1.5)
        rect(bx + 21, y + 2, 16, 7, fill="#c9d7e8", rx=1.5)
        rect(bx + 38, y + 2, 12, 7, fill="#d9d1ea", rx=1.5)
    math(bx + 26, by + 136, "36 × 38", size=12, color=MUTED)
    text(bx + 26, by + 152, "18 obs", size=10.5, color=MUTED)
    text(bx + 26, by + 165, "+16 road ctx", size=10.5, color=MUTED)
    text(bx + 26, by + 178, "+4 derived", size=10.5, color=MUTED)

    # --- Unit tokens ---
    ux, uy = 414, 312
    text(ux + 26, uy - 8, "Units", size=13, weight="bold")
    for i, kind in enumerate(UNIT_ORDER):
        y = uy + i * 9.6
        rect(ux, y, 52, 7.2, fill=lerp_color(UNIT_COLORS[kind], "#ffffff", 0.45),
             stroke=UNIT_COLORS[kind], sw=0.8, rx=2)
    math(ux + 26, uy + 132, "12 × 17", size=12, color=MUTED)

    # --- Encoders ---
    trapezoid(476, by + 12, 34, 96, ENC_FILL, ENC_EDGE, label="*φ*_{b}", size=14)
    trapezoid(476, uy + 12, 34, 92, ENC_FILL, ENC_EDGE, label="*φ*_{u}", size=14)
    line(466, by + 60, 474, by + 60, sw=1.2)
    line(466, uy + 58, 474, uy + 58, sw=1.2)

    # --- Embeddings ---
    ex = 520
    for i in range(8):
        rect(ex, by + i * 15, 26, 11, fill="#bcd2ee", stroke=ENC_EDGE, sw=0.8, rx=2)
    for i, kind in enumerate(UNIT_ORDER):
        rect(ex, uy + i * 9.6, 26, 7.2, fill="#bcd2ee", stroke=UNIT_COLORS[kind], sw=1.0, rx=2)
    line(511, by + 60, 518, by + 60, sw=1.2)
    line(511, uy + 58, 518, uy + 58, sw=1.2)
    math(ex + 13, by + 136, "*h*_{b}", size=14)
    math(ex + 13, by + 151, "36×32", size=10.5, color=MUTED)
    math(ex + 13, uy + 132, "*h*_{u}", size=14)
    math(ex + 13, uy + 147, "12×64", size=10.5, color=MUTED)

    # --- Aux heads (stop-gradient) ---
    ax_, ay_ = 604, 104
    rect(ax_, ay_ - 4, 172, 54, fill=GREY_FILL, stroke=GREY_EDGE, sw=1.1, rx=7)
    text(ax_ + 86, ay_ + 12, "Aux. building heads", size=12.5, weight="bold")
    math(ax_ + 86, ay_ + 28, "sg(*h*_{b}) → 2 × 36 logits", size=11.5, color=INK)
    text(ax_ + 86, ay_ + 42, "BCE: trapped > 0, rescuable > 0", size=10.5, color=MUTED)
    path(f"M546 {by + 22} C 570 {by + 22}, 580 {ay_ + 23}, {ax_ - 2} {ay_ + 23}", sw=1.2, marker="arr_s",
         color="#8b929c")
    # stop-gradient tick
    cx, cy = 578, ay_ + 21
    circle(cx, cy, 5.5, fill="#ffffff", stroke="#8b929c", sw=1.1)
    line(cx - 3.5, cy + 3.5, cx + 3.5, cy - 3.5, color="#8b929c", sw=1.1)

    # --- Cross attention heatmap ---
    hx, hy, cell = 604, 236, 5.0
    text(hx + 88, hy - 30, "Unit → building cross-attention", size=12.5, weight="bold")
    math(hx + 90, hy - 12, "*A* = (*W*_{q}*h*_{u}) *h*_{b}^{⊤} / √32  ∈ ℝ^{12×36}", size=12.5)
    grid(hx, hy, 12, 36, cell, lambda r, c: heat(ATTN[r][c]))
    for r, kind in enumerate(UNIT_ORDER):
        rect(hx - 6, hy + r * cell + 0.6, 4, cell - 1.2, fill=UNIT_COLORS[kind], rx=0.8)
    # K from h_b, Q from h_u
    path(f"M546 {by + 80} C 575 {by + 80}, 585 {hy - 2}, {hx + 20} {hy - 2}", sw=1.2, marker="arr_s")
    text(560, by + 74, "K, V", size=11.5, color=MUTED, style="italic")
    path(f"M546 {uy + 30} C 575 {uy + 30}, 580 {hy + 30}, {hx - 9} {hy + 30}", sw=1.2, marker="arr_s")
    text(570, uy + 12, "Q", size=11.5, color=MUTED, style="italic")

    # softmax context
    sy = hy + 74
    rect(hx + 6, sy, 168, 24, fill=ENC_FILL, stroke=ENC_EDGE, sw=1.1, rx=6)
    math(hx + 90, sy + 16.5, "softmax(*A*) *h*_{b} → *W*_{o}  (12×16)", size=12)
    line(hx + 90, hy + 61, hx + 90, sy - 2, sw=1.2, marker="arr_s")

    # global branches
    gy = sy + 38
    pills = ["Unit–building dist.  12×36 → 64", "Roads  160×10 → 64", "Time / counts / resources → 32",
             "Pool(h_b) → 128   ·   Pool(h_u) → 64"]
    for i, lab in enumerate(pills):
        y = gy + i * 25
        rect(hx + 6, y, 168, 19, fill="#ffffff", stroke="#b4c3d8", sw=1, rx=9.5)
        if lab.startswith("Pool"):
            math(hx + 90, y + 13.5, "Pool(*h*_{b}) → 128  ·  Pool(*h*_{u}) → 64", size=11)
        else:
            text(hx + 90, y + 13.5, lab, size=11, color=INK)

    # --- Fusion bottleneck ---
    fx, fy, fw, fh = 806, 168, 30, 300
    rect(fx, fy, fw, fh, fill=ENC_FILL, stroke=ENC_EDGE, sw=1.3, rx=7)
    add(f'<g transform="translate({fx + fw / 2 + 5},{fy + fh / 2}) rotate(-90)">')
    add(f'<text x="0" y="0" text-anchor="middle" font-family="{SANS}" font-size="12.5" fill="{INK}">'
        f'<tspan font-weight="bold">Fusion</tspan><tspan dx="6">concat → Linear → LN</tspan></text>')
    add("</g>")
    for yy in (sy + 12, gy + 9, gy + 34, gy + 59, gy + 84):
        line(hx + 176, yy, fx - 2, yy, sw=1.1, marker="arr_s", color="#7d8794")

    # Output feature
    ox, oy = 862, 286
    rect(ox, oy, 40, 66, fill="#ffffff", stroke=ENC_EDGE, sw=1.3, rx=6)
    rect(ox + 6, oy + 6, 28, 12, fill=GREY_FILL, stroke=GREY_EDGE, sw=0.9, rx=3)
    text(ox + 20, oy + 15.5, "+72", size=9.5, color=MUTED)
    math(ox + 20, oy + 40, "*z*", size=15)
    math(ox + 20, oy + 55, "384", size=10.5, color=MUTED)
    line(fx + fw + 2, oy + 40, ox - 2, oy + 40, sw=1.3, marker="arr_s")
    path(f"M{ax_ + 172} {ay_ + 23} L 870 {ay_ + 23} C 880 {ay_ + 23}, 882 {ay_ + 30}, 882 {ay_ + 40} "
         f"L 882 {oy + 4}", sw=1.1, color="#8b929c", dash="3 2.5", marker="arr_mut")
    math(ox + 20, oy + 82, "*s* ∈ ℝ^{456}", size=12.5)


def draw_highway():
    # Attention-to-logit skip connection: leaves the attention map, rises above
    # the fusion block and lands on the building columns of the logits.
    y0 = 88
    start_x, start_y = 784, 260
    end_x = 1086
    d = (f"M{start_x} {start_y} C 796 {start_y}, 792 {y0 + 40}, 800 {y0 + 18} "
         f"C 806 {y0 + 4}, 816 {y0}, 840 {y0} L {end_x - 24} {y0} C {end_x - 6} {y0}, {end_x} {y0 + 6}, "
         f"{end_x} {y0 + 22} L {end_x} 138")
    path(d, color=ACCENT, sw=9, opacity=0.18, cap="round")
    path(d, color=ACCENT, sw=3.4, marker="arr_acc")
    # Label riding on the highway
    rect(866, y0 - 13, 178, 26, fill="#ffffff", stroke=ACCENT, sw=1.5, rx=13)
    text(955, y0 + 4.5, "attention-to-logit skip", size=12.5, weight="bold", color=ACCENT_DARK)


def draw_panel_c():
    panel("c", 932, 44, 554, 468, "Skip-connected masked policy head")
    cell = 3.5
    gx = 1022
    # alpha * A
    ay = 140
    rect(1100, 102, 128, 22, fill="#fff3e6", stroke=ACCENT, sw=1.2, rx=11)
    math(1164, 117.5, "×*α*  learned, 0.34–0.49", size=11.5, color=ACCENT_DARK)
    text(948, 112, "bypasses the", size=11, anchor="start", color=ACCENT_DARK, style="italic")
    text(948, 126, "fusion bottleneck", size=11, anchor="start", color=ACCENT_DARK, style="italic")
    grid(gx + cell, ay, 12, 36, cell, lambda r, c: heat(ATTN[r][c]), sw=0.2)
    hatched(gx, ay, cell, 12 * cell, stroke=INK, sw=0.6)
    math(gx - 8, ay + 26, "*α*·*A*", size=13, anchor="end", color=ACCENT_DARK)
    text(gx + 66, ay + 58, "building columns only (no-op = 0)", size=10.5, color=MUTED)

    # Actor
    s_y = 319
    line(904, s_y, 946, s_y, sw=1.4, marker="arr_s")
    trapezoid(950, 280, 50, 80, POL_FILL, POL_EDGE, label="Actor", sub="256-128", size=12.5)
    line(1001, s_y, 1018, s_y, sw=1.3, marker="arr_s")
    ly = s_y - 6 * cell
    rng_l = random.Random(7)
    base = [[rng_l.random() for _ in range(37)] for _ in range(12)]
    grid(gx, ly, 12, 37, cell,
         lambda r, c: lerp_color("#f3f0fa", "#7e69b8", base[r][c] * 0.85), sw=0.2)
    math(gx + 65, ly - 8, "*L*_{MLP} ∈ ℝ^{12×37}", size=12.5)

    # Critic
    trapezoid(950, 392, 50, 70, GREY_FILL, GREY_EDGE, label="Critic", sub="256-128", size=12)
    path(f"M926 {s_y} C 935 {s_y}, 936 427, 946 427", sw=1.2, marker="arr_s")
    line(1001, 427, 1018, 427, sw=1.2, marker="arr_s")
    circle(1042, 427, 19, fill="#ffffff", stroke=GREY_EDGE, sw=1.2)
    math(1042, 432, "*V*(*s*)", size=13)

    # Sum node
    px, py = 1182, s_y
    plus_node(px, py, r=13)
    line(gx + 37 * cell + 3, s_y, px - 15, py, sw=1.4, marker="arr_s")
    path(f"M{gx + 37 * cell + 3} {ay + 21} C {px - 10} {ay + 21}, {px} {ay + 60}, {px} {py - 16}",
         color=ACCENT, sw=2.6, marker="arr_acc")

    # Additional fixed / inactive biases (enter the sum from the upper right)
    bx0, bw = 1250, 222
    b1y, b2y = 168, 204
    rect(bx0, b1y - 12, bw, 24, fill="#ffffff", stroke="#7d8794", sw=1.1, rx=12)
    math(bx0 + bw / 2, b1y + 4, "−*η*·*D̃*   distance prior (*η* = 0.5, fixed)", size=11.5)
    rect(bx0, b2y - 12, bw, 24, fill="#ffffff", stroke="#a3a9b2", sw=1.1, rx=12, dash="3 2.5")
    math(bx0 + bw / 2, b2y + 4, "*β*·*U* + *γ*·σ(*H*)   rescue/medical rows", size=11.5, color=MUTED)
    text(bx0 + bw / 2, b2y + 28, "β = γ = 0 in all trained models (inactive)", size=10.5, color=MUTED,
         style="italic")
    path(f"M{bx0 - 2} {b1y} C {px + 30} {b1y}, {px + 10} {py - 40}, {px + 8} {py - 12}", sw=1.2,
         color="#7d8794", marker="arr_s")
    path(f"M{bx0 - 2} {b2y} C {px + 40} {b2y}, {px + 16} {py - 36}, {px + 11} {py - 9}", sw=1.1,
         color="#a3a9b2", dash="3 2.5")

    # Peer suppression
    sx, sy, sw_, sh = 1210, 284, 108, 70
    line(px + 14, py, sx - 2, py, sw=1.4, marker="arr_s")
    rect(sx, sy, sw_, sh, fill=POL_FILL, stroke=POL_EDGE, sw=1.3, rx=8)
    text(sx + sw_ / 2, sy + 17, "Same-type", size=12, weight="bold")
    text(sx + sw_ / 2, sy + 31, "peer suppression", size=11.5, weight="bold")
    # mini illustration: 4 rescue rows, highlight one
    for i in range(4):
        yy = sy + 40 + i * 6.2
        c = UNIT_COLORS["rescue"]
        rect(sx + 22, yy, 50, 4.4, fill=lerp_color(c, "#ffffff", 0.5 if i else 0.0), rx=1)
    path(f"M{sx + 78} {sy + 61} C {sx + 88} {sy + 56}, {sx + 88} {sy + 46}, {sx + 76} {sy + 42}",
         color=UNIT_COLORS["rescue"], sw=1.2, marker="arr_rescue")
    text(sx + 92, sy + 56, "−", size=13, color=UNIT_COLORS["rescue"], weight="bold")

    # Mask
    mx_ = 1330
    line(sx + sw_ + 2, py, mx_ - 2, py, sw=1.4, marker="arr_s")
    rect(mx_, sy, 60, sh, fill=POL_FILL, stroke=POL_EDGE, sw=1.3, rx=8)
    text(mx_ + 30, sy + 17, "Action", size=12, weight="bold")
    text(mx_ + 30, sy + 31, "mask", size=12, weight="bold")
    for r in range(3):
        for c in range(6):
            cx_, cy_ = mx_ + 9 + c * 7, sy + 40 + r * 7
            if (r * 7 + c * 3) % 5 in (0, 3):
                hatched(cx_, cy_, 7, 7, stroke=POL_EDGE)
            else:
                rect(cx_, cy_, 7, 7, fill="#ffffff", stroke=POL_EDGE, sw=0.5, rx=0)

    # Heads
    hx_ = 1402
    line(mx_ + 62, py, hx_ - 2, py, sw=1.4, marker="arr_s")
    rect(hx_, sy, 72, sh, fill=POL_EDGE, stroke=POL_EDGE, sw=1.3, rx=8)
    text(hx_ + 36, sy + 19, "12 ×", size=12, weight="bold", color="#ffffff")
    text(hx_ + 36, sy + 33, "Categorical", size=11, weight="bold", color="#ffffff")
    math(hx_ + 36, sy + 54, "*π*(*a*_{*u*} | *s*)", size=12.5, color="#ffffff")

    # Formula strip
    fx_c = 1342
    math(fx_c, 392,
         "*ℓ*_{*u*,*j*} ← *ℓ*_{*u*,*j*} − 0.3 · mean_{*v*∈𝒢(*u*)∖{*u*}} *ℓ*_{*v*,*j*}", size=12.5)
    text(fx_c, 410, "𝒢(u): other units of the same type (medical has no peer)", size=10.5,
         color=MUTED, style="italic")
    math(fx_c, 440, "*π*(*a* | *s*) = ∏_{*u*} *π*(*a*_{*u*} | *s*),   *a*_{*u*} ∈ {no-op, 1, …, 36}",
         size=12.5)
    text(fx_c, 458, "factorized heads; illegal actions masked to −∞", size=10.5, color=MUTED,
         style="italic")


def draw_action_loop():
    # Joint dispatch returns to the environment along the top margin.
    y = 22
    d = f"M1476 {319} L 1492 {319} L 1492 {y} L 199 {y} L 199 {42}"
    path(d, color=LINE, sw=1.6, marker="arr")
    rect(560, y - 12, 380, 24, fill="#ffffff", stroke="none", rx=4)
    math(750, y + 5, "joint dispatch  *a*_{*t*} = (*a*_{1}, …, *a*_{12})  →  environment step", size=13)
    # Observation into encoder
    path("M372 205 C 386 205, 392 164, 410 164", color=LINE, sw=1.6, marker="arr")
    path("M372 205 C 386 205, 392 362, 410 362", color=LINE, sw=1.6, marker="arr")
    rect(382, 196, 26, 18, fill="#ffffff", stroke="none", rx=3)
    math(395, 210, "*o*_{*t*}", size=14)


def draw_panel_d():
    panel("d", 14, 524, 370, 132, "Rescue ratio (100 paired scenarios)")
    rows = [("Initial RL (trial_0000)", 29.92, None, "#b8bec7"),
            ("Rule-based heuristic", 44.93, None, "#7d8794"),
            ("trial_0029 (best)", 48.51, 2.52, ACCENT)]
    x0, x1 = 172, 340
    scale = (x1 - x0) / 60.0
    line(x0 + 30 * scale, 552, x0 + 30 * scale, 632, color="#e1e4e8", sw=1, dash="2 2")
    for i, (lab, v, sd, col) in enumerate(rows):
        y = 566 + i * 26
        text(x0 - 8, y + 4.5, lab, size=12, anchor="end", weight="bold" if sd else "normal")
        rect(x0, y - 8, v * scale, 16, fill=col, rx=3)
        if sd:
            line(x0 + (v - sd) * scale, y, x0 + (v + sd) * scale, y, color=INK, sw=1.2)
            line(x0 + (v - sd) * scale, y - 4, x0 + (v - sd) * scale, y + 4, color=INK, sw=1.2)
            line(x0 + (v + sd) * scale, y - 4, x0 + (v + sd) * scale, y + 4, color=INK, sw=1.2)
        text(x0 + v * scale + (14 if sd else 5), y + 4.5, f"{v:.1f}%", size=12, anchor="start",
             weight="bold" if sd else "normal", color=ACCENT_DARK if sd else INK)
    line(x0, 552, x0, 632, color="#c7ccd3", sw=1)
    text(x0, 648, "0", size=10, color=MUTED)
    text(x0 + 30 * scale, 648, "30", size=10, color=MUTED)
    text(x0 + 60 * scale, 648, "60%", size=10, color=MUTED)


def draw_panel_e():
    panel("e", 398, 524, 1088, 132, "Training: MaskablePPO with training-only reward shaping")
    y, h = 562, 52
    boxes = [
        (414, 196, "Reward", "*r* = *r*_{obj} + *r*_{shape}^{†}", "+14 / rescue, −3 / death, terminal"),
        (628, 150, "On-policy rollouts", "4 envs × 512 steps", "action masks applied"),
        (796, 220, "PPO update", "clip 0.2 · GAE(*γ*=0.998, *λ*=0.95)", "entropy 0.01 · cosine lr 3e-4→5e-5"),
        (1034, 170, "Auxiliary BCE", "weight 0.05 on 2 building heads", "separate Adam step / rollout"),
        (1222, 250, "Checkpoint selection", "best val. rescue ratio, every 50k", "2M-step budget, 5 seeds"),
    ]
    for i, (x, w, title, l1, l2) in enumerate(boxes):
        fill, edge = ("#ffffff", "#aab2bd")
        rect(x, y, w, h, fill=fill, stroke=edge, sw=1.1, rx=7)
        text(x + w / 2, y + 16, title, size=12.5, weight="bold")
        math(x + w / 2, y + 32, l1, size=11.5)
        text(x + w / 2, y + 46, l2, size=10.5, color=MUTED)
        if i < len(boxes) - 1:
            nx = boxes[i + 1][0]
            line(x + w + 2, y + h / 2, nx - 2, y + h / 2, sw=1.3, marker="arr_s")
    text(414, 640, "† shaping: task-event bonuses (scan, search, discovery, triage, clearance), "
         "invalid-assignment, passivity and backlog penalties; evaluation uses r_obj only "
         "(deterministic actions).", size=10.5, anchor="start", color=MUTED)
    # Gradient back to the policy
    path("M906 560 C 906 540, 1000 530, 1040 512", color="#7d8794", sw=1.3, dash="4 3", marker="arr_s")
    math(948, 537, "∇*θ*", size=12, color=MUTED)


def build_svg() -> str:
    els.clear()
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    defs()
    rect(0, 0, W, H, fill="#ffffff", rx=0)
    draw_panel_a()
    draw_panel_b()
    draw_panel_c()
    draw_highway()
    draw_action_loop()
    draw_panel_d()
    draw_panel_e()
    add("</svg>")
    return "\n".join(els)


def render(svg: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / f"{STEM}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    html = (f"<!doctype html><html><head><meta charset='utf-8'><style>"
            f"@page {{ size: {W}px {H}px; margin: 0; }} html,body {{ margin:0; padding:0; }}"
            f"svg {{ display:block; }}</style></head><body>{svg}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "fig.html"
        html_path.write_text(html, encoding="utf-8")
        common = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                  "--no-first-run", "--no-default-browser-check", f"--user-data-dir={tmp}/profile"]
        png_path, pdf_path = OUT / f"{STEM}.png", OUT / f"{STEM}.pdf"
        _run_chrome(common + [f"--window-size={W},{H}", "--force-device-scale-factor=3",
                              f"--screenshot={png_path}", html_path.as_uri()], png_path)
        _run_chrome(common + ["--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
                              html_path.as_uri()], pdf_path)


def _run_chrome(cmd: list[str], output: Path, timeout_s: float = 90.0) -> None:
    """Run headless Chrome until ``output`` is written.

    Chrome on macOS writes the file but sometimes never exits, so wait for a
    stable file size and then terminate it.
    """
    output.unlink(missing_ok=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)
    last, stable, deadline = -1, 0, time.time() + timeout_s
    while time.time() < deadline and proc.poll() is None:
        size = output.stat().st_size if output.exists() else -1
        stable = stable + 1 if size > 0 and size == last else 0
        last = size
        if stable >= 3:
            break
        time.sleep(0.5)
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    if not output.exists() or output.stat().st_size == 0:
        raise RuntimeError(f"Chrome did not produce {output.name}")


if __name__ == "__main__":
    render(build_svg())
    print(f"wrote {OUT / STEM}.{{svg,png,pdf}}")
