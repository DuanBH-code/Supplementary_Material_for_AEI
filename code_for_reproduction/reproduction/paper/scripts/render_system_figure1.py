"""Render a conference-style overview figure (Figure 1) of the multi-agent research system.

Sized for a 16 cm wide column: the drawing uses a 1000-unit wide canvas, so
15.5 units ≈ 7 pt body text and 13.5 units ≈ 6 pt for the smallest tags.

(a) The research loop: five bounded LLM roles, the program-owned train/eval and
    finalize steps, and the two state stores (graph ledger, memory) sit on a
    fixed ring around the deterministic state machine.
(b) The recorded optimization graph from ``agent_logs/``.
(c) Candidate isolation and the code-identity chain, annotated with the
    recorded trial_0029 artifacts in ``run/agent_round_0029/trace``.

Visual helpers and Chrome export are shared with ``render_trial_0029_figure1.py``.
Outputs ``paper/figures/13_system_figure1.{svg,png,pdf}``.
"""
from __future__ import annotations

import json
import math as m
import re
import tempfile
from pathlib import Path

from render_trial_0029_figure1 import (
    CHROME, INK, MUTED, SANS, UNIT_COLORS, _run_chrome, add, circle, els, esc, line, path, rect,
    text, unit_badge,
)

# Version02 paths (2026-10-19 migration): inputs are local copies, outputs go to
# Version02/figures/. See Version02/DEPENDENCIES.md for the original locations.
ROOT = Path(__file__).resolve().parents[1]          # paper/Version02
OUT = ROOT / "figures"
LOGS = ROOT / "data" / "agent_logs"                 # copy of <repo>/agent_logs/
TRACE_0029 = ROOT / "data" / "round_0029_trace"     # copy of <repo>/run/agent_round_0029/trace/
STEM = "13_system_figure1"

W, H = 1000, 640
WIDTH_CM = 16.0
MONO = "Menlo, 'SF Mono', Consolas, monospace"

FS_TITLE, FS_BODY, FS_SMALL = 19, 15.5, 13.5

ROLE = {
    "summariser": "#9c6b00",
    "direction": "#3b78c4",
    "editor": "#e8771a",
    "checker": "#7b5cb8",
    "interpreter": "#1f9c86",
    "curator": "#c2507a",
}
SLATE = "#4b5563"
PROG_FILL, PROG_EDGE = "#eceff3", "#6b7280"
TRACK = "#9aa1ab"
FAIL = "#c0392b"
FIX = "#d08a10"
IDENT = "#b8860b"
ACCENT = "#ee7a12"
ICE = "#4a90c2"

PANEL_FILLS = {
    "a": ("#f6f7fb", "#dce1ea"),
    "b": ("#f8f6fb", "#e4ddef"),
    "c": ("#f6f8f7", "#dbe3df"),
}


def tint(color: str, t: float) -> str:
    """Blend ``color`` toward white by ``t`` (0 = color, 1 = white)."""
    c = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(v + (255 - v) * t):02x}" for v in c)


def label(x, y, s, size=FS_BODY, anchor="middle", color=INK, weight="normal", style="normal"):
    text(x, y, s, size=size, anchor=anchor, color=color, weight=weight, style=style)


def mono(x, y, s, size=FS_SMALL, anchor="middle", color=MUTED, weight="normal"):
    text(x, y, s, size=size, anchor=anchor, color=color, family=MONO, weight=weight)


def defs():
    def arrow(mid, color, size=10):
        return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="{size}" '
                f'markerHeight="{size}" orient="auto-start-reverse" markerUnits="userSpaceOnUse">'
                f'<path d="M0,0.6 L10,5 L0,9.4 L2.6,5 Z" fill="{color}"/></marker>')

    add("<defs>")
    add(arrow("arr", SLATE, 11))
    add(arrow("arr_track", TRACK, 12))
    add(arrow("arr_red", FAIL, 11))
    add(arrow("arr_fix", FIX, 11))
    add(arrow("arr_id", IDENT, 10))
    add(arrow("arr_acc", ACCENT, 11))
    for k, c in ROLE.items():
        add(arrow(f"arr_{k}", c, 10))
    for k, c in UNIT_COLORS.items():
        add(arrow(f"arr_{k}", c, 7))
    add("</defs>")


_SHADOW = 'filter="url(#shadow)"'


def vector_shadows(elements: list[str]) -> list[str]:
    """Replace the ``#shadow`` marker with an offset translucent copy so the PDF stays pure vector."""
    out = []
    for el in elements:
        if _SHADOW not in el:
            out.append(el)
            continue
        base = el.replace(_SHADOW, "")
        tag = base.split(" ", 1)[0]
        body = re.sub(r'\s(fill|stroke|stroke-width|fill-opacity|stroke-dasharray)="[^"]*"', "", base.split(" ", 1)[1])
        for dy, op in ((2.2, 0.07), (1.2, 0.10)):
            out.append(f'{tag} fill="#1f2430" fill-opacity="{op}" stroke="none" '
                       f'transform="translate(0 {dy})" {body}')
        out.append(base)
    return out


def panel(key, x, y, w, h, title):
    fill, edge = PANEL_FILLS[key]
    rect(x, y, w, h, fill=fill, stroke=edge, sw=1.2, rx=10)
    add(f'<text x="{x + 12:.2f}" y="{y + 24:.2f}" font-family="{SANS}" font-size="{FS_TITLE}" '
        f'fill="{INK}"><tspan font-weight="bold">({key})</tspan>'
        f'<tspan font-weight="bold" dx="5">{esc(title)}</tspan></text>')


# ---------------------------------------------------------------------------
# Icons (all drawn around a centre point and scaled by ``k``)
# ---------------------------------------------------------------------------

def role_glyph(cx, cy, kind, k=1.0, w="#ffffff", bg=None):
    c = bg or ROLE[kind]
    if kind == "summariser":
        rect(cx - 7.5 * k, cy - 9.5 * k, 15 * k, 19 * k, fill="none", stroke=w, sw=1.7 * k, rx=2.2 * k)
        for dy, lw in ((-4.2, 8.6), (0.0, 8.6), (4.2, 5.8)):
            line(cx - 4.3 * k, cy + dy * k, cx + (lw - 4.3) * k, cy + dy * k, color=w, sw=1.7 * k)
    elif kind == "direction":
        circle(cx, cy, 9.5 * k, stroke=w, sw=1.6 * k)
        add(f'<path d="M{cx + 5.5 * k},{cy - 5.5 * k} L{cx + 1.6 * k},{cy + 1.6 * k} L{cx - 1.6 * k},{cy - 1.6 * k} Z" '
            f'fill="{w}"/>')
        add(f'<path d="M{cx - 5.5 * k},{cy + 5.5 * k} L{cx + 1.6 * k},{cy + 1.6 * k} L{cx - 1.6 * k},{cy - 1.6 * k} Z" '
            f'fill="none" stroke="{w}" stroke-width="{1.2 * k}" stroke-linejoin="round"/>')
    elif kind == "editor":
        path(f"M{cx - 4 * k},{cy - 6 * k} L{cx - 10 * k},{cy} L{cx - 4 * k},{cy + 6 * k}", color=w, sw=2.2 * k)
        path(f"M{cx + 4 * k},{cy - 6 * k} L{cx + 10 * k},{cy} L{cx + 4 * k},{cy + 6 * k}", color=w, sw=2.2 * k)
        line(cx + 2 * k, cy - 8 * k, cx - 2 * k, cy + 8 * k, color=w, sw=2 * k)
    elif kind == "checker":
        add(f'<path d="M{cx},{cy - 10 * k} L{cx + 8.5 * k},{cy - 6.5 * k} L{cx + 8.5 * k},{cy + 0.5 * k} '
            f'Q{cx + 8.5 * k},{cy + 7.5 * k} {cx},{cy + 11 * k} Q{cx - 8.5 * k},{cy + 7.5 * k} {cx - 8.5 * k},{cy + 0.5 * k} '
            f'L{cx - 8.5 * k},{cy - 6.5 * k} Z" fill="{w}"/>')
        path(f"M{cx - 4.2 * k},{cy + 0.4 * k} L{cx - 1 * k},{cy + 3.8 * k} L{cx + 4.6 * k},{cy - 3.4 * k}",
             color=c, sw=2.2 * k)
    elif kind == "interpreter":
        for i, hgt in enumerate((6.0, 10.5, 15.0)):
            rect(cx - 8.5 * k + i * 6 * k, cy + 7.5 * k - hgt * k, 4.4 * k, hgt * k, fill=w, rx=0.8 * k)
        circle(cx + 6.5 * k, cy - 6 * k, 3.4 * k, stroke=w, sw=1.4 * k)
    elif kind == "curator":
        for o, op in ((5.0, 0.55), (0.0, 0.8), (-5.0, 1.0)):
            add(f'<path d="M{cx - 9.5 * k},{cy + o * k} L{cx},{cy + (o - 4.6) * k} L{cx + 9.5 * k},{cy + o * k} '
                f'L{cx},{cy + (o + 4.6) * k} Z" fill="{w}" fill-opacity="{op}" stroke="{c}" stroke-width="{0.9 * k}"/>')


def role_node(cx, cy, kind, r=24):
    c = ROLE[kind]
    circle(cx, cy, r + 4, fill=tint(c, 0.82))
    add(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{c}" filter="url(#shadow)"/>')
    role_glyph(cx, cy, kind, k=r / 20)


def chip_glyph(cx, cy, k=1.0, color=SLATE):
    s = 9 * k
    for i in (-1, 0, 1):
        o = i * 5 * k
        line(cx - s - 4 * k, cy + o, cx - s, cy + o, color=color, sw=1.6 * k)
        line(cx + s, cy + o, cx + s + 4 * k, cy + o, color=color, sw=1.6 * k)
        line(cx + o, cy - s - 4 * k, cx + o, cy - s, color=color, sw=1.6 * k)
        line(cx + o, cy + s, cx + o, cy + s + 4 * k, color=color, sw=1.6 * k)
    rect(cx - s, cy - s, 2 * s, 2 * s, fill=color, rx=2.5 * k)
    add(f'<path d="M{cx - 3 * k},{cy - 4.5 * k} L{cx + 4.5 * k},{cy} L{cx - 3 * k},{cy + 4.5 * k} Z" fill="#ffffff"/>')


def commit_glyph(cx, cy, k=1.0, color=SLATE):
    line(cx - 13 * k, cy, cx - 6 * k, cy, color=color, sw=2.4 * k)
    line(cx + 6 * k, cy, cx + 13 * k, cy, color=color, sw=2.4 * k)
    circle(cx, cy, 6 * k, fill="#ffffff", stroke=color, sw=2.4 * k)


def program_node(cx, cy, kind, s=44):
    add(f'<rect x="{cx - s / 2}" y="{cy - s / 2}" width="{s}" height="{s}" rx="9" fill="{PROG_FILL}" '
        f'stroke="{PROG_EDGE}" stroke-width="1.6" filter="url(#shadow)"/>')
    if kind == "train":
        chip_glyph(cx, cy, k=s / 44)
    else:
        commit_glyph(cx, cy, k=s / 44)


def cylinder(cx, cy, w, h, fill, stroke, glyph):
    x0, x1, ry = cx - w / 2, cx + w / 2, 6.5
    yt, yb = cy - h / 2 + ry, cy + h / 2 - ry
    add(f'<path d="M{x0},{yt} V{yb} A{w / 2},{ry} 0 0 0 {x1},{yb} V{yt}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1.5" filter="url(#shadow)"/>')
    add(f'<ellipse cx="{cx}" cy="{yt}" rx="{w / 2}" ry="{ry}" fill="{tint(fill, 0.35)}" stroke="{stroke}" '
        f'stroke-width="1.5"/>')
    gc = "#ffffff"
    gy = cy + 4
    if glyph == "graph":
        pts = [(cx - 9, gy + 6), (cx, gy - 6), (cx + 9, gy + 6), (cx + 1, gy + 8)]
        for a, b in ((0, 1), (1, 2), (1, 3)):
            line(*pts[a], *pts[b], color=gc, sw=1.4)
        for x, y in pts:
            circle(x, y, 2.6, fill=gc)
    else:
        for i in range(3):
            line(cx - 9, gy - 5 + i * 5.5, cx + (9 if i < 2 else 2), gy - 5 + i * 5.5, color=gc, sw=1.8)


def git_branch(cx, cy, k=1.0, color=SLATE):
    line(cx - 6 * k, cy - 11 * k, cx - 6 * k, cy + 11 * k, color=color, sw=2.4 * k)
    path(f"M{cx - 6 * k},{cy + 4 * k} C{cx - 6 * k},{cy - 3 * k} {cx + 7 * k},{cy - 2 * k} {cx + 7 * k},{cy - 9 * k}",
         color=color, sw=2.4 * k)
    for x, y in ((cx - 6 * k, cy - 11 * k), (cx - 6 * k, cy + 11 * k), (cx + 7 * k, cy - 10 * k)):
        circle(x, y, 3.6 * k, fill="#ffffff", stroke=color, sw=2.2 * k)


def doc(x, y, w, h, stroke, fill="#ffffff", dash=None, lines=3):
    f = w * 0.28
    d = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="M{x},{y} H{x + w - f} L{x + w},{y + f} V{y + h} H{x} Z" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1.5" stroke-linejoin="round"{d}/>')
    add(f'<path d="M{x + w - f},{y} V{y + f} H{x + w}" fill="none" stroke="{stroke}" stroke-width="1.2"{d}/>')
    for i in range(lines):
        lw = (w - 10) * (0.9 if i % 2 == 0 else 0.6)
        line(x + 5, y + f + 6 + i * (h - f - 10) / max(lines, 1), x + 5 + lw,
             y + f + 6 + i * (h - f - 10) / max(lines, 1), color=tint(stroke, 0.45), sw=1.6)


def lock(cx, cy, k=1.0, color="#7b8491"):
    path(f"M{cx - 3.6 * k},{cy - 1 * k} V{cy - 4.4 * k} A3.6 3.6 0 0 1 {cx + 3.6 * k},{cy - 4.4 * k} V{cy - 1 * k}",
         color=color, sw=1.8 * k)
    rect(cx - 5.4 * k, cy - 1.4 * k, 10.8 * k, 8.4 * k, fill=color, rx=1.6 * k)


def pencil(cx, cy, k=1.0, color=ACCENT):
    add(f'<path d="M{cx - 6 * k},{cy + 6 * k} L{cx - 5 * k},{cy + 2 * k} L{cx + 3.5 * k},{cy - 6.5 * k} '
        f'L{cx + 6.5 * k},{cy - 3.5 * k} L{cx - 2 * k},{cy + 5 * k} Z" fill="{color}" stroke="#ffffff" stroke-width="0.8"/>')


def check(cx, cy, k=1.0, color="#2e9d5b"):
    path(f"M{cx - 4 * k},{cy} L{cx - 1.3 * k},{cy + 3 * k} L{cx + 4.4 * k},{cy - 3.4 * k}", color=color, sw=2 * k)


def gear(cx, cy, r=9, color=SLATE):
    for i in range(8):
        add(f'<rect x="{cx - 2.1:.2f}" y="{cy - r - 2.6:.2f}" width="4.2" height="5" rx="0.8" fill="{color}" '
            f'transform="rotate({i * 45} {cx:.2f} {cy:.2f})"/>')
    circle(cx, cy, r, fill=color)
    circle(cx, cy, r * 0.42, fill="#ffffff")


def snowflake(cx, cy, r=10, color="#ffffff"):
    for a in (0, 60, 120):
        t = m.radians(a)
        dx, dy = r * m.cos(t), r * m.sin(t)
        line(cx - dx, cy - dy, cx + dx, cy + dy, color=color, sw=2)
        for sgn in (1, -1):
            bx, by = cx + sgn * dx * 0.6, cy + sgn * dy * 0.6
            for da in (40, -40):
                tt = t + m.radians(da) + (0 if sgn > 0 else m.pi)
                line(bx, by, bx + 3.6 * m.cos(tt), by + 3.6 * m.sin(tt), color=color, sw=1.6)


def hexagon(cx, cy, r, fill, stroke):
    pts = " ".join(f"{cx + r * m.cos(m.radians(60 * i + 30)):.2f},{cy + r * m.sin(m.radians(60 * i + 30)):.2f}"
                   for i in range(6))
    add(f'<polygon points="{pts}" fill="{fill}" stroke="{stroke}" stroke-width="1.6" filter="url(#shadow)"/>')


def star(cx, cy, r, fill, stroke="#ffffff"):
    pts = []
    for i in range(10):
        rr = r if i % 2 == 0 else r * 0.45
        a = -m.pi / 2 + i * m.pi / 5
        pts.append(f"{cx + rr * m.cos(a):.2f},{cy + rr * m.sin(a):.2f}")
    add(f'<polygon points="{" ".join(pts)}" fill="{fill}" stroke="{stroke}" stroke-width="1.2"/>')


def diamond(cx, cy, r, fill, stroke, sw=1.3):
    add(f'<path d="M{cx},{cy - r} L{cx + r},{cy} L{cx},{cy + r} L{cx - r},{cy} Z" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>')


def cross(cx, cy, r=4, color=FAIL, sw=2):
    path(f"M{cx - r},{cy - r} L{cx + r},{cy + r} M{cx + r},{cy - r} L{cx - r},{cy + r}", color=color, sw=sw)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_data() -> dict:
    graph = json.loads((LOGS / "optimization_graph.json").read_text())
    sota = json.loads((LOGS / "SOTA.json").read_text())
    baseline = json.loads((LOGS / "baseline_heuristic.json").read_text())
    failed = [json.loads(l) for l in (LOGS / "failed_rounds.jsonl").read_text().splitlines() if l.strip()]
    impl = json.loads((TRACE_0029 / "implementation_result.json").read_text())
    diff = json.loads((TRACE_0029 / "final_diff_summary.json").read_text())
    nodes = graph["nodes"]
    lineage = [sota["trial_id"]]
    while nodes[lineage[-1]]["parent_trial_id"]:
        lineage.append(nodes[lineage[-1]]["parent_trial_id"])
    return {"nodes": nodes, "edges": graph["edges"], "sota": sota, "baseline": baseline,
            "failed": failed, "lineage": set(lineage), "impl": impl, "diff": diff}


def round_of(trial_id: str) -> int:
    return int(trial_id.split("_")[1])


# ---------------------------------------------------------------------------
# Panel (a): research loop around the deterministic state machine
# ---------------------------------------------------------------------------

CX, CY, RX, RY = 392, 206, 150, 108

LOOP = [  # key, angle, type, kind, label lines, label side
    ("memory", 174, "store", "memory", ["Memory"], "left"),
    ("summariser", 212, "role", "summariser", ["RL-state", "summariser"], "left"),
    ("direction", 244, "role", "direction", ["Direction", "planner"], "above"),
    ("editor", 276, "role", "editor", ["Code", "editor"], "above"),
    ("checker", 308, "role", "checker", ["Contract", "checker"], "above"),
    ("train", 344, "prog", "train", ["Train &", "evaluate"], "right"),
    ("interpreter", 24, "role", "interpreter", ["Evaluation", "interpreter"], "below"),
    ("finalize", 64, "prog", "finalize", ["Finalise"], "below"),
    ("graph", 104, "store", "graph", ["Graph", "ledger"], "below"),
    ("curator", 140, "role", "curator", ["Memory", "curator"], "left"),
]
NODE_R = {"role": 22, "prog": 22, "store": 22}


def epoint(a):
    t = m.radians(a)
    return CX + RX * m.cos(t), CY + RY * m.sin(t)


def ring_segment(a0, a1, r0, r1, color=TRACK, sw=3, marker="arr_track", dash=None):
    if a1 <= a0:
        a1 += 360
    p0, p1 = epoint(a0), epoint(a1)
    pts = []
    steps = int((a1 - a0) * 6)
    for i in range(steps + 1):
        a = a0 + (a1 - a0) * i / steps
        p = epoint(a)
        if m.dist(p, p0) > r0 + 4 and m.dist(p, p1) > r1 + 6:
            pts.append(p)
    if len(pts) < 2:
        return
    d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    path(d, color=color, sw=sw, marker=marker, dash=dash)


def draw_panel_a():
    panel("a", 8, 8, 634, 374, "Autonomous research loop")

    # Research object inset
    label(76, 58, "Research object", size=FS_SMALL, weight="bold", color="#4b5563")
    x0, y0, w, h = 22, 66, 110, 70
    rect(x0, y0, w, h, fill="#fbfaf6", stroke="#ddd6c6", sw=1, rx=6)
    for r in range(2):
        line(x0 + 3, y0 + 26 + r * 22, x0 + w - 3, y0 + 26 + r * 22, color="#d6d0c2", sw=3)
    for c in range(3):
        line(x0 + 29 + c * 26, y0 + 3, x0 + 29 + c * 26, y0 + h - 3, color="#d6d0c2", sw=3)
    damage = ["#e6e2d8", "#efc9a0", "#9c4a3a", "#e6e2d8", "#d98d6b", "#e6e2d8",
              "#efc9a0", "#9c4a3a", "#e6e2d8", "#9c4a3a", "#e6e2d8", "#d98d6b"]
    for i, col in enumerate(damage):
        r, c = divmod(i, 4)
        rect(x0 + 6 + c * 26, y0 + 6 + r * 22, 18, 14, fill=col, stroke="#b9ae98", sw=0.6, rx=2)
    for kind, ux, uy in (("drone", x0 + 29, y0 + 26), ("rescue", x0 + 81, y0 + 48), ("medical", x0 + 55, y0 + 26)):
        unit_badge(ux, uy, kind, r=6.5)
    label(76, 152, "earthquake-rescue RL", size=FS_SMALL, color=MUTED)

    doc(30, 168, 30, 38, ACCENT, fill=tint(ACCENT, 0.85))
    pencil(56, 200, k=1.1)
    for i, dx in enumerate((72, 82, 92)):
        doc(dx, 172 - i * 2, 24, 32, "#9aa1ab", fill="#f4f5f7", lines=2)
    lock(110, 196, k=1.1)
    mono(45, 222, "rl.py", size=FS_SMALL, color=ACCENT, weight="bold")
    label(97, 222, "locked", size=FS_SMALL, color=MUTED)

    # Legend
    ly = 268
    circle(32, ly, 10, fill=ROLE["direction"])
    label(50, ly + 5, "LLM role", size=FS_SMALL, anchor="start", color="#4b5563")
    rect(22, ly + 22, 20, 20, fill=PROG_FILL, stroke=PROG_EDGE, sw=1.4, rx=4)
    label(50, ly + 37, "program step", size=FS_SMALL, anchor="start", color="#4b5563")
    add(f'<path d="M23,{ly + 60} V{ly + 76} A9,3.5 0 0 0 41,{ly + 76} V{ly + 60}" fill="#9aa1ab" stroke="{SLATE}" '
        f'stroke-width="1.2"/><ellipse cx="32" cy="{ly + 60}" rx="9" ry="3.5" fill="#c9ced6" stroke="{SLATE}" '
        f'stroke-width="1.2"/>')
    label(50, ly + 72, "state store", size=FS_SMALL, anchor="start", color="#4b5563")

    # Hub and spokes
    pos = {key: epoint(a) for key, a, *_ in LOOP}
    for key, a, typ, *_ in LOOP:
        x, y = pos[key]
        line(CX + (x - CX) * 0.42, CY + (y - CY) * 0.42, CX + (x - CX) * 0.8, CY + (y - CY) * 0.8,
             color="#c3c9d2", sw=1.3, dash="2 3")
    add(f'<rect x="{CX - 68}" y="{CY - 40}" width="136" height="80" rx="12" fill="#ffffff" '
        f'stroke="{SLATE}" stroke-width="1.6" filter="url(#shadow)"/>')
    gear(CX, CY - 17, r=9.5)
    label(CX, CY + 10, "Deterministic", weight="bold")
    label(CX, CY + 27, "state machine", weight="bold")

    # Ring track
    for i, (key, a, typ, *_) in enumerate(LOOP):
        nkey, na, ntyp, *_ = LOOP[(i + 1) % len(LOOP)]
        ring_segment(a, na, NODE_R[typ], NODE_R[ntyp])

    # Editor ⇄ checker fix loop (inside the ring)
    ex, ey = pos["editor"]
    kx, ky = pos["checker"]
    path(f"M{kx - 14},{ky + 20} Q{(ex + kx) / 2 + 4},{ey + 62} {ex + 8},{ey + 26}", color=ROLE["checker"],
         sw=1.8, dash="4 3", marker="arr_checker")
    label((ex + kx) / 2 + 6, ey + 46, "fix", size=FS_SMALL, color=ROLE["checker"], weight="bold")

    # Failure exit between checker and train
    fx, fy = epoint(326)
    path(f"M{fx + 2},{fy - 2} L{fx + 28},{fy - 20}", color=FAIL, sw=1.8, marker="arr_red")
    cross(fx + 37, fy - 27, r=5)
    label(fx + 58, fy - 56, "failed round", size=FS_SMALL, color=FAIL, weight="bold")
    label(fx + 58, fy - 40, "not in graph", size=FS_SMALL, color=FAIL)

    # Nodes and labels
    for key, a, typ, kind, lines, side in LOOP:
        x, y = pos[key]
        if typ == "role":
            role_node(x, y, kind)
        elif typ == "prog":
            program_node(x, y, kind)
        elif kind == "graph":
            cylinder(x, y, 44, 48, SLATE, "#2f3640", "graph")
        else:
            cylinder(x, y, 44, 48, ROLE["curator"], "#8f3358", "memory")
        r = NODE_R[typ] + 8
        n = len(lines)
        for j, s in enumerate(lines):
            if side == "above":
                lx, lyy, anc = x, y - r - 6 - (n - 1 - j) * 17, "middle"
            elif side == "below":
                lx, lyy, anc = x + (14 if key == "interpreter" else 0), y + r + 13 + j * 17, "middle"
            elif side == "left":
                lx, lyy, anc = x - r - 2, y + 5 - (n - 1) * 8.5 + j * 17, "end"
            else:
                lx, lyy, anc = x + r + 2, y + 5 - (n - 1) * 8.5 + j * 17, "start"
            label(lx, lyy, s, anchor=anc, weight="bold")


# ---------------------------------------------------------------------------
# Panel (b): recorded optimization graph
# ---------------------------------------------------------------------------

PX0, PX1, PY0, PY1 = 712, 978, 52, 236
VMIN, VMAX, RMAX = 0.28, 0.50, 60


def gx(r):
    return PX0 + r / RMAX * (PX1 - PX0)


def gy(v):
    return PY1 - (max(v, VMIN) - VMIN) / (VMAX - VMIN) * (PY1 - PY0)


def draw_panel_b(data):
    nodes, sota, baseline, lineage = data["nodes"], data["sota"], data["baseline"], data["lineage"]
    panel("b", 652, 8, 340, 374, "Optimisation graph")

    for v in (0.30, 0.40, 0.50):
        line(PX0, gy(v), PX1, gy(v), color="#e6e1ee", sw=1)
        label(PX0 - 5, gy(v) + 5, f"{v * 100:.0f}%", size=FS_SMALL, anchor="end", color=MUTED)
    for r in (0, 20, 40, 60):
        line(gx(r), PY1, gx(r), PY1 + 4, color=MUTED, sw=1)
        label(gx(r), PY1 + 18, str(r), size=FS_SMALL, color=MUTED)
    label(gx(30), PY1 + 36, "round", size=FS_SMALL, color=MUTED, style="italic")
    line(PX0, PY1, PX1, PY1, color="#9aa1ab", sw=1.1)
    add(f'<text x="668" y="{(PY0 + PY1) / 2:.1f}" font-family="{SANS}" font-size="{FS_SMALL}" fill="{MUTED}" '
        f'text-anchor="middle" transform="rotate(-90 668 {(PY0 + PY1) / 2:.1f})">mean rescue ratio</text>')

    hv = baseline["mean_rescue_ratio"]
    line(PX0, gy(hv), PX1, gy(hv), color=SLATE, sw=1.3, dash="5 3")
    label(PX1, gy(hv) + 16, "heuristic", size=FS_SMALL, anchor="end", color=SLATE)

    edges = []
    for e in data["edges"]:
        p, ch = nodes[e["parent_trial_id"]], nodes[e["child_trial_id"]]
        x1, y1 = gx(round_of(p["trial_id"])), gy(p["metrics"]["mean_rescue_ratio"])
        x2, y2 = gx(round_of(ch["trial_id"])), gy(ch["metrics"]["mean_rescue_ratio"])
        mx = (x1 + x2) / 2
        on = e["parent_trial_id"] in lineage and e["child_trial_id"] in lineage
        edges.append((on, f"M{x1:.1f},{y1:.1f} C{mx:.1f},{y1:.1f} {mx:.1f},{y2:.1f} {x2:.1f},{y2:.1f}"))
    for on, d in sorted(edges, key=lambda t: t[0]):
        path(d, color=ACCENT if on else "#c2c7d0", sw=2.6 if on else 0.9)

    for tid, n in nodes.items():
        if tid == sota["trial_id"]:
            continue
        v = n["metrics"]["mean_rescue_ratio"]
        x, y = gx(round_of(tid)), gy(v)
        col = ACCENT if tid in lineage else SLATE
        if n.get("round_intent") is None:
            rect(x - 4.5, y - 4.5, 9, 9, fill=SLATE, stroke="#ffffff", sw=1, rx=1.5)
        elif n["round_intent"] == "structural_exploration":
            diamond(x, y, 4.4, "#ffffff", col, sw=1.5)
        else:
            circle(x, y, 3.5, fill=col, stroke="#ffffff", sw=0.8)
        if v < VMIN:
            add(f'<path d="M{x - 3.5},{y + 6} L{x + 3.5},{y + 6} L{x},{y + 11} Z" fill="{SLATE}"/>')

    sx, sy = gx(round_of(sota["trial_id"])), gy(sota["mean_rescue_ratio"])
    star(sx, sy, 10, ACCENT)
    add(f'<text x="{sx - 13:.1f}" y="{sy - 2:.1f}" font-family="{SANS}" font-size="{FS_BODY}" text-anchor="end" '
        f'font-weight="bold" fill="{ACCENT}" stroke="#ffffff" stroke-width="4" stroke-linejoin="round" '
        f'paint-order="stroke">{sota["mean_rescue_ratio"] * 100:.1f}%</text>')

    fy = PY1 + 58
    label(PX0 - 5, fy + 5, "failed", size=FS_SMALL, anchor="end", color=FAIL)
    line(PX0, fy, PX1, fy, color=tint(FAIL, 0.75), sw=1, dash="2 3")
    for f in data["failed"]:
        cross(gx(round_of(f["trial_id"])), fy, r=4, sw=1.8)

    ly = fy + 32
    circle(668, ly - 4, 4, fill=SLATE)
    label(677, ly, "exploit", size=FS_SMALL, anchor="start", color="#4b5563")
    diamond(738, ly - 4, 4.6, "#ffffff", SLATE, sw=1.5)
    label(747, ly, "explore", size=FS_SMALL, anchor="start", color="#4b5563")
    star(814, ly - 5, 7, ACCENT)
    label(824, ly, "best", size=FS_SMALL, anchor="start", color="#4b5563")
    line(866, ly - 4, 890, ly - 4, color=ACCENT, sw=2.6)
    label(895, ly, "lineage", size=FS_SMALL, anchor="start", color="#4b5563")

    n_ok, n_fail = len(nodes) - 1, len(data["failed"])
    label(822, ly + 30, f"{n_ok} verified nodes · {n_fail} failed rounds", size=FS_SMALL, color="#4b5563",
          weight="bold")


# ---------------------------------------------------------------------------
# Panel (c): candidate isolation and code identity
# ---------------------------------------------------------------------------

def arrow_r(x0, x1, y, color=SLATE, marker="arr"):
    line(x0, y, x1, y, color=color, sw=1.8, marker=marker)


def draw_panel_c(data):
    impl, diff = data["impl"], data["diff"]
    node = data["nodes"][data["sota"]["trial_id"]]
    panel("c", 8, 392, 984, 240, "Candidate isolation and code identity in one round")
    label(978, 416, f"recorded example: {impl['trial_id']}", size=FS_SMALL, anchor="end", color=MUTED,
          style="italic")

    iy = 508
    ty, vy = 556, 573

    # Parent branch
    circle(62, iy, 26, fill=PROG_FILL, stroke=PROG_EDGE, sw=1.5)
    git_branch(62, iy, k=1.15)
    label(62, ty, "parent", weight="bold")
    mono(62, vy, impl["base_commit"][:7])
    arrow_r(92, 122, iy)

    # Cumulative candidate
    doc(128, iy - 24, 34, 46, PROG_EDGE)
    doc(194, iy - 24, 34, 46, ACCENT, fill=tint(ACCENT, 0.85))
    pencil(224, iy + 16, k=1.1)
    arrow_r(165, 190, iy, color=ACCENT, marker="arr_acc")
    label(178, ty, "candidate", weight="bold")
    mono(178, vy, f"rev 0→1 · +{diff['added_lines']} lines")
    arrow_r(236, 268, iy)

    # Gates
    gates = [("boundary", "fence"), ("syntax", "braces"), ("contract", "checker"), ("tests", "flask")]
    gx0 = [298, 360, 422, 484]
    for (name, icon), cx in zip(gates, gx0):
        llm = icon == "checker"
        if llm:
            add(f'<circle cx="{cx}" cy="{iy}" r="21" fill="{ROLE["checker"]}" filter="url(#shadow)"/>')
            role_glyph(cx, iy, "checker", k=0.95)
        else:
            add(f'<rect x="{cx - 21}" y="{iy - 21}" width="42" height="42" rx="8" fill="{PROG_FILL}" '
                f'stroke="{PROG_EDGE}" stroke-width="1.5" filter="url(#shadow)"/>')
            if icon == "fence":
                rect(cx - 11, iy - 11, 22, 22, stroke=SLATE, sw=2, rx=2, dash="4 3")
                doc(cx - 5, iy - 7, 10, 13, SLATE, lines=1)
            elif icon == "braces":
                text(cx, iy + 6, "{ }", size=17, weight="bold", color=SLATE, family=MONO)
            else:
                add(f'<path d="M{cx - 4},{iy - 12} V{iy - 3} L{cx - 11},{iy + 10} Q{cx - 12},{iy + 13} {cx - 8},{iy + 13} '
                    f'H{cx + 8} Q{cx + 12},{iy + 13} {cx + 11},{iy + 10} L{cx + 4},{iy - 3} V{iy - 12}" fill="none" '
                    f'stroke="{SLATE}" stroke-width="2" stroke-linejoin="round"/>')
                line(cx - 6, iy - 12, cx + 6, iy - 12, color=SLATE, sw=2)
                add(f'<path d="M{cx - 8},{iy + 5} H{cx + 8} L{cx + 10},{iy + 10} Q{cx + 10},{iy + 11} {cx + 8},{iy + 11} '
                    f'H{cx - 8} Q{cx - 10},{iy + 11} {cx - 10},{iy + 10} Z" fill="#2e9d5b"/>')
        label(cx, ty, name, size=FS_SMALL, weight="bold", color=ROLE["checker"] if llm else INK)
        if cx != gx0[-1]:
            arrow_r(cx + 23, cx + 39, iy)
    label(391, vy, "gates on every revision", size=FS_SMALL, color=MUTED)

    # Feedback loops above the gates
    path(f"M{gx0[2]},{iy - 24} C{gx0[2]},{iy - 52} 211,{iy - 52} 211,{iy - 28}", color=FIX, sw=1.8,
         marker="arr_fix")
    label(316, iy - 49, "fix → keep candidate", size=FS_SMALL, color=FIX, weight="bold")
    path(f"M{gx0[3]},{iy - 24} C{gx0[3]},{iy - 74} 145,{iy - 74} 145,{iy - 28}", color=FAIL, sw=1.8,
         marker="arr_red")
    label(316, iy - 70, "reject → roll back", size=FS_SMALL, color=FAIL, weight="bold")
    arrow_r(507, 540, iy)
    label(523, iy - 8, "pass", size=FS_SMALL, color="#2e9d5b", weight="bold")

    # Freeze
    add(f'<circle cx="574" cy="{iy}" r="24" fill="{ICE}" filter="url(#shadow)"/>')
    snowflake(574, iy, r=12)
    label(574, ty, "freeze", weight="bold")
    mono(574, vy, "final.diff")
    arrow_r(600, 630, iy)

    # Implementation identity
    hexagon(666, iy, 28, tint(IDENT, 0.15), IDENT)
    text(666, iy + 7, "#", size=22, weight="bold", color="#ffffff", family=MONO)
    label(666, ty, "impl. ID", weight="bold", color=IDENT)
    mono(666, vy, impl["implementation_id"].split(":")[-1][:8], color=IDENT)
    arrow_r(696, 726, iy)

    # Five seeds
    for i in range(5):
        tx = 734 + i * 21
        add(f'<rect x="{tx}" y="{iy - 17}" width="17" height="34" rx="4" fill="#ffffff" stroke="{PROG_EDGE}" '
            f'stroke-width="1.3" filter="url(#shadow)"/>')
        mono(tx + 8.5, iy - 3, str(i), size=FS_SMALL, color=SLATE)
        check(tx + 8.5, iy + 9, k=0.9)
    label(785, ty, "5-seed eval", weight="bold")
    mono(785, vy, "paired")
    arrow_r(840, 868, iy)

    # Commit and graph node
    circle(898, iy, 24, fill=PROG_FILL, stroke=PROG_EDGE, sw=1.5)
    commit_glyph(898, iy, k=1.15)
    label(898, ty, "commit", weight="bold")
    mono(898, vy, node["git_commit"][:7])
    arrow_r(924, 944, iy)
    star(962, iy, 16, ACCENT)
    label(962, ty, "node", weight="bold", color=ACCENT)

    # Identity thread
    thy = 604
    line(574, thy, 966, thy, color=IDENT, sw=2.6)
    for ax in (666, 785, 898, 962):
        line(ax, vy + 6, ax, thy - 7, color=IDENT, sw=1.3, dash="2.5 2.5")
        circle(ax, thy, 6.5, fill="#ffffff", stroke=IDENT, sw=1.8)
        text(ax, thy + 4.2, "#", size=FS_SMALL - 2, weight="bold", color=IDENT, family=MONO)
    label(560, thy + 5, "same ID re-checked at every hand-off", size=FS_SMALL, anchor="end", color=IDENT,
          weight="bold")


# ---------------------------------------------------------------------------

def build_svg(data) -> str:
    els.clear()
    h_cm = WIDTH_CM * H / W
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_CM}cm" height="{h_cm:.3f}cm" '
        f'viewBox="0 0 {W} {H}">')
    defs()
    rect(0, 0, W, H, fill="#ffffff", rx=0)
    draw_panel_a()
    draw_panel_b(data)
    draw_panel_c(data)
    add("</svg>")
    return "\n".join(vector_shadows(els))


def render(svg: str, stem: str = STEM, w: int = W, h: int = H) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{stem}.svg").write_text(svg, encoding="utf-8")
    h_cm = WIDTH_CM * h / w
    base = "html,body{margin:0;padding:0;} svg{display:block;}"
    png_html = (f"<!doctype html><html><head><meta charset='utf-8'><style>{base} "
                f"svg{{width:{w}px;height:{h}px;}}</style></head><body>{svg}</body></html>")
    pdf_html = (f"<!doctype html><html><head><meta charset='utf-8'><style>{base} "
                f"@page {{ size: {WIDTH_CM}cm {h_cm:.3f}cm; margin: 0; }}</style></head><body>{svg}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        common = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                  "--no-first-run", "--no-default-browser-check", f"--user-data-dir={tmp}/profile"]
        png_src, pdf_src = Path(tmp) / "png.html", Path(tmp) / "pdf.html"
        png_src.write_text(png_html, encoding="utf-8")
        pdf_src.write_text(pdf_html, encoding="utf-8")
        png_path, pdf_path = OUT / f"{stem}.png", OUT / f"{stem}.pdf"
        _run_chrome(common + [f"--window-size={w},{h}", "--force-device-scale-factor=3",
                              f"--screenshot={png_path}", png_src.as_uri()], png_path)
        _run_chrome(common + ["--no-pdf-header-footer", f"--print-to-pdf={pdf_path}",
                              pdf_src.as_uri()], pdf_path)


if __name__ == "__main__":
    render(build_svg(load_data()))
    print(f"wrote {OUT / STEM}.{{svg,png,pdf}}")
