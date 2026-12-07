"""Fig. 6 V2 of the trial_0029 dispatch policy, laid out on a 1000-unit canvas.

The 1000-unit width is the 160 mm print width, so 13.3 units is 6 pt. Content
follows ``render_trial_0029_figure1.py`` and the frozen trial_0029 audit:
learned attention-to-logit scale 0.34–0.49, fixed distance scale η = 0.5, and
inactive rescue/medical biases β = γ = 0. Colours match the V2 Okabe–Ito layer
(trial_0029 blue, heuristic orange, initial RL grey).

V3 (manuscript revision): realization-specific entity counts are not printed.
Per-type unit counts and the "36 buildings · 100 survivors · 12 units" line are
removed, and tensor shapes use the symbolic sizes B (buildings), U (units) and
R (road segments). The illustrative heat-map grids keep their drawn dimensions.

Rendered by ``render_schematics_v2.py`` (PNG at 1000 dpi and PPTX) as
``12_trial_0029_figure1_v5`` in the selected staging output directory.

V4 (2026-10-19): panel c addend bus now spans all three addend cards, so the
η·D̃ and β/γ drop lines meet it (in V3 the bus stopped at the plus node).

V5 (2026-10-26): panel b explicitly shows U×32 attention context followed
by Linear(32→16)+ReLU producing U×16. Downstream pills and the fusion bar
are shifted/extended to retain spacing; all other scientific content is unchanged.
Run this file directly with --out-dir to export SVG, PNG and editable PPTX.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# Read-only dependency root; all generated artifacts go to this staging folder.
PROJECT_ROOT = Path(os.environ.get(
    "NC_FIGURE_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[1]),
)).resolve()
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import render_trial_0029_figure1 as f

W, H = 1000, 932
FS = 13.3

INK = "#1F2430"
MUTED = "#5C6570"
LINE = "#4B5563"
BLUE = "#0072B2"
ORANGE = "#E69F00"
GRAY = "#8C8C8C"
WHITE = "#FFFFFF"
PANEL_FILL, PANEL_EDGE = "#F7F7F7", "#C8C8C8"
ENC_FILL, ENC_EDGE = "#E4F0FA", "#0072B2"
POL_FILL, POL_EDGE = "#EFEAF8", "#6A51A3"
CARD = "#FFFFFF"
DASH_EDGE = "#8C8C8C"

DAMAGE = {
    "intact": ("#F4F1EA", "#C8C2B6"),
    "moderate": ("#F6D48A", "#C4922A"),
    "severe": ("#E89A6A", "#C45C26"),
    "collapsed": ("#8C4A3A", "#5C2E24"),
}


def T(x, y, s, size=FS, anchor="middle", weight="normal", color=INK, style="normal"):
    f.text(x, y, s, size=size, anchor=anchor, weight=weight, color=color, style=style)


def M(x, y, src, size=FS, anchor="middle", color=INK, weight="normal"):
    f.math(x, y, src, size=size, anchor=anchor, color=color, weight=weight)


def panel(key, x, y, w, h, title):
    f.rect(x, y, w, h, fill=PANEL_FILL, stroke=PANEL_EDGE, sw=1.3, rx=12)
    f.add(f'<text x="{x + 12:.2f}" y="{y + 22:.2f}" font-family="{f.SANS}" font-size="16" fill="{INK}">'
          f'<tspan font-weight="bold">({key})</tspan>'
          f'<tspan font-weight="bold" dx="6">{f.esc(title)}</tspan></text>')


def chip(x, y, w, h, label, kind):
    c = f.UNIT_COLORS[kind]
    f.rect(x, y, w, h, fill=f.lerp_color(c, WHITE, 0.78), stroke=c, sw=1.3, rx=h / 2)
    T(x + w / 2, y + h * 0.70, label, weight="bold", color=f.lerp_color(c, "#000000", 0.42))
    return w


def heat_blue(v):
    if v < 0.5:
        return f.lerp_color("#F4F8FB", "#7EB6D9", v / 0.5)
    return f.lerp_color("#7EB6D9", "#0072B2", (v - 0.5) / 0.5)


def arrow(x1, y1, x2, y2, color=LINE, sw=1.4, marker="arr_s"):
    f.line(x1, y1, x2, y2, color=color, sw=sw, marker=marker)


# ---------------------------------------------------------------------------
# (a) Environment and task chain
# ---------------------------------------------------------------------------

def draw_a():
    x0, y0, w, h = 8, 8, 318, 400
    panel("a", x0, y0, w, h, "Environment and task chain")
    mx, my, mw, mh = 20, 42, 294, 128
    f.rect(mx, my, mw, mh, fill="#EFEAE0", stroke="#D8D0C0", sw=1, rx=6)
    roads = [
        (28, 100, 300, 100), (150, 50, 150, 160), (250, 50, 250, 160),
        (28, 150, 150, 150), (150, 70, 250, 130),
    ]
    for x1, y1, x2, y2 in roads:
        f.line(x1, y1, x2, y2, color="#D9D1C4", sw=8)
        f.line(x1, y1, x2, y2, color="#FBF9F4", sw=4.5)
    # Blocked segment on the right-hand road
    f.line(250, 118, 250, 148, color="#4D4D4D", sw=4)
    f.line(243, 122, 257, 142, color="#A50026", sw=1.8)
    f.line(257, 122, 243, 142, color="#A50026", sw=1.8)

    buildings = [
        (36, 58, 40, 26, "intact", 0), (86, 56, 36, 24, "severe", 2),
        (40, 112, 34, 24, "moderate", 1), (88, 116, 38, 22, "collapsed", 2),
        (168, 54, 44, 26, "moderate", 1), (214, 58, 28, 22, "intact", 0),
        (166, 118, 36, 26, "severe", 2), (214, 120, 28, 24, "collapsed", 1),
        (268, 78, 36, 24, "intact", 0), (268, 112, 34, 22, "severe", 1),
    ]
    for x, y, bw, bh, dmg, surv in buildings:
        fill, stroke = DAMAGE[dmg]
        f.rect(x, y, bw, bh, fill=fill, stroke=stroke, sw=1, rx=2)
        for i in range(surv):
            f.circle(x + bw - 7 - i * 8, y + 7, 2.6, fill=WHITE, stroke="#D55E00", sw=1.2)

    for cx, cy in ((104, 68), (190, 68), (286, 108)):
        f.circle(cx, cy, 16, fill=f.UNIT_COLORS["drone"], opacity=0.16)
        f.circle(cx, cy, 16, stroke=f.UNIT_COLORS["drone"], sw=0.9, dash="2.4 2.2", opacity=0.8)
    placements = [
        ("drone", 104, 68), ("drone", 190, 68), ("drone", 286, 108),
        ("search", 120, 128), ("search", 200, 100),
        ("rescue", 70, 128), ("rescue", 176, 136), ("rescue", 230, 136),
        ("medical", 150, 136), ("clearance", 250, 148), ("clearance", 60, 78),
    ]
    for kind, cx, cy in placements:
        f.unit_badge(cx, cy, kind, r=7.2, ring=False)
    f.rect(248, 46, 62, 18, fill=WHITE, stroke="#E4DFD4", sw=0.8, rx=4)
    M(279, 59, "*o*_{*t*}", size=FS, color=MUTED)

    # 3-column x 2-row strictly aligned entity legend
    col_x = (24, 118, 224)
    row_y = (186, 208)
    labels = [
        ("drone", "Drone", col_x[0], row_y[0]),
        ("search", "Search", col_x[1], row_y[0]),
        ("rescue", "Rescue", col_x[2], row_y[0]),
        ("medical", "Medical", col_x[0], row_y[1]),
        ("clearance", "Clearance", col_x[1], row_y[1]),
    ]
    for kind, lab, lx, ly in labels:
        f.unit_badge(lx + 7, ly, kind, r=6.4, ring=False)
        T(lx + 17, ly + 4, lab, anchor="start")
    f.circle(col_x[2] + 7, row_y[1], 3.4, fill=WHITE, stroke="#D55E00", sw=1.4)
    T(col_x[2] + 17, row_y[1] + 4, "Survivor", anchor="start")

    for i, (key, lab) in enumerate((("intact", "intact"), ("moderate", "moderate"),
                                    ("severe", "severe"), ("collapsed", "collapsed"))):
        col, row = i % 2, i // 2
        lx, ly = 24 + col * 150, 234 + row * 18
        fill, stroke = DAMAGE[key]
        f.rect(lx, ly - 8, 12, 11, fill=fill, stroke=stroke, sw=0.8, rx=1.5)
        T(lx + 16, ly + 2, lab, anchor="start")


def task_chain():
    T(24, 282, "Task chain per building", anchor="start", weight="bold")
    _chips(24, 290, [("Scan", "drone"), ("Search", "search"), ("Discover", "search")])
    _chips(24, 320, [("Triage", "medical"), ("Rescue", "rescue")])
    c = f.UNIT_COLORS["clearance"]
    f.rect(24, 350, 112, 24, fill=f.lerp_color(c, WHITE, 0.78), stroke=c, sw=1.3, rx=12)
    T(80, 366, "Clear roads", weight="bold", color=f.lerp_color(c, "#000000", 0.42))
    T(144, 366, "restores access", anchor="start", color=MUTED)


def _chips(x, y, items):
    gap = 16
    for i, (lab, kind) in enumerate(items):
        cw = 18 + len(lab) * 7.6
        chip(x, y, cw, 24, lab, kind)
        if i < len(items) - 1:
            arrow(x + cw + 2, y + 12, x + cw + gap - 3, y + 12)
        x += cw + gap


# ---------------------------------------------------------------------------
# (b) Encoders
# ---------------------------------------------------------------------------

def draw_b():
    panel("b", 334, 8, 658, 400, "Entity encoders and fused state")
    # Building tokens
    bx, by = 350, 52
    T(bx + 28, by - 4, "Buildings", weight="bold")
    for i in range(5):
        y = by + 6 + i * 15
        f.rect(bx, y, 56, 11, fill="#E9E4DA", stroke="#B9AE9C", sw=0.9, rx=2)
        f.rect(bx + 3, y + 2.5, 16, 6, fill="#D7CBB7", rx=1)
        f.rect(bx + 21, y + 2.5, 16, 6, fill="#C9D7E8", rx=1)
        f.rect(bx + 39, y + 2.5, 14, 6, fill="#DDD6EE", rx=1)
    M(bx + 28, by + 96, "*B* × 38", color=MUTED)
    T(bx + 28, by + 112, "18+16+4", color=MUTED)

    # Unit tokens
    uy = 188
    T(bx + 28, uy - 4, "Units", weight="bold")
    for i, kind in enumerate(f.UNIT_ORDER):
        y = uy + 6 + i * 11
        f.rect(bx, y, 56, 8, fill=f.lerp_color(f.UNIT_COLORS[kind], WHITE, 0.42),
               stroke=f.UNIT_COLORS[kind], sw=0.9, rx=2)
    M(bx + 28, uy + 150, "*U* × 17", color=MUTED)

    # Encoders and embeddings
    f.trapezoid(424, by + 10, 36, 70, ENC_FILL, ENC_EDGE, label="*φ*_{b}", size=FS)
    f.trapezoid(424, uy + 16, 36, 100, ENC_FILL, ENC_EDGE, label="*φ*_{u}", size=FS)
    arrow(408, by + 44, 422, by + 44)
    arrow(408, uy + 66, 422, uy + 66)
    ex = 474
    for i in range(5):
        f.rect(ex, by + 10 + i * 14, 24, 10, fill="#BCD6F0", stroke=ENC_EDGE, sw=0.8, rx=2)
    for i, kind in enumerate(f.UNIT_ORDER):
        f.rect(ex, uy + 16 + i * 8.4, 24, 6.6, fill="#BCD6F0", stroke=f.UNIT_COLORS[kind], sw=0.9, rx=1.5)
    arrow(462, by + 44, 472, by + 44)
    arrow(462, uy + 66, 472, uy + 66)
    M(ex + 12, by + 96, "*h*_{b}", color=INK)
    M(ex + 12, by + 112, "*B*×32", color=MUTED)
    M(ex + 12, uy + 132, "*h*_{u}", color=INK)
    M(ex + 12, uy + 148, "*U*×64", color=MUTED)

    # Auxiliary heads
    ax, ay = 560, 44
    f.rect(ax, ay, 250, 62, fill=CARD, stroke=DASH_EDGE, sw=1.1, rx=7)
    T(ax + 125, ay + 18, "Auxiliary building heads", weight="bold")
    M(ax + 125, ay + 36, "sg(*h*_{b}) → 2 × *B* logits", color=INK)
    T(ax + 125, ay + 52, "BCE: trapped, rescuable (current state)", color=MUTED)
    f.path(f"M498 {by + 28} C 520 {by + 28}, 530 {ay + 30}, {ax - 2} {ay + 30}",
           sw=1.2, marker="arr_s", color="#8C8C8C")
    f.circle(530, ay + 28, 6, fill=WHITE, stroke="#8C8C8C", sw=1.1)
    f.line(526, ay + 32, 534, ay + 24, color="#8C8C8C", sw=1.2)

    # Cross-attention
    T(ax + 118, 127, "Unit → building attention", weight="bold")
    M(ax + 118, 145, "*Q* = Linear_{64→32}(*h*_{u}),  *A* = *Q* *h*_{b}^{⊤} / √32", size=12.4, color=INK)
    hx, hy, cell = ax, 156, 4.0
    f.grid(hx, hy, 12, 36, cell, lambda r, c: heat_blue(f.ATTN[r][c]), sw=0.15)
    for r, kind in enumerate(f.UNIT_ORDER):
        f.rect(hx - 7, hy + r * cell + 0.5, 5, cell - 1, fill=f.UNIT_COLORS[kind], rx=0.6)
    M(hx + 72, hy + 12 * cell + 16, "*U* × *B*", color=MUTED)
    f.path(f"M498 {by + 70} C 530 {by + 70}, 540 {hy - 2}, {hx + 16} {hy - 2}", sw=1.2, marker="arr_s")
    T(530, 114, "K, V", color=MUTED, style="italic")
    f.path(f"M498 {uy + 40} C 528 {uy + 40}, 536 {hy + 24}, {hx - 9} {hy + 24}", sw=1.2, marker="arr_s")
    T(528, uy + 28, "Q", color=MUTED, style="italic")

    sy = hy + 12 * cell + 28
    # Frozen implementation: attention context is U×32, then Linear(32,16)
    # followed by ReLU. Show both steps rather than silently changing dimension.
    f.rect(hx, sy, 220, 46, fill=ENC_FILL, stroke=ENC_EDGE, sw=1.1, rx=6)
    M(hx + 110, sy + 17, "softmax(*A*) *h*_{b} → *U*×32", color=INK)
    M(hx + 110, sy + 35, "Linear(32→16) + ReLU → *U*×16", color=INK)
    arrow(hx + 72, hy + 12 * cell + 1, hx + 72, sy - 1)

    pills = [
        "Distances *U*×*B* → 64",
        "Roads *R*×10 → 64",
        "Time, counts, resources → 32",
        "Pool(h_b) 128 · Pool(h_u) 64",
    ]
    py = sy + 56
    for i, lab in enumerate(pills):
        y = py + i * 26
        f.rect(hx, y, 220, 22, fill=CARD, stroke="#B7C6D6", sw=1, rx=8)
        if lab.startswith("Pool"):
            M(hx + 110, y + 15.5, "Pool(*h*_{b}) 128 · Pool(*h*_{u}) 64")
        elif "*" in lab:
            M(hx + 110, y + 15.5, lab)
        else:
            T(hx + 110, y + 15.5, lab)
        arrow(hx + 222, y + 11, 812, y + 11, color="#7A8694")

    # Fusion and fused vector
    fx, fy, fw, fh = 816, 214, 26, 174
    f.rect(fx, fy, fw, fh, fill=ENC_FILL, stroke=ENC_EDGE, sw=1.2, rx=6)
    T(fx + 13, fy - 8, "Fusion", weight="bold")
    T(fx + 13, fy + fh + 16, "concat, LN", color=MUTED)
    arrow(hx + 222, sy + 35, fx - 1, sy + 35, color="#7A8694")

    zx, zy = 856, 214
    f.rect(zx, zy, 124, 108, fill=CARD, stroke=ENC_EDGE, sw=1.3, rx=6)
    T(zx + 46, zy + 20, "+72", color=MUTED)
    M(zx + 46, zy + 46, "*z* = 384", color=INK)
    M(zx + 46, zy + 72, "*s* ∈ ℝ^{456}", color=INK)
    T(zx + 46, zy + 92, "fused state", color=MUTED)
    arrow(fx + fw + 1, zy + 54, zx - 1, zy + 54)


# ---------------------------------------------------------------------------
# (c) Policy head
# ---------------------------------------------------------------------------

def draw_c():
    panel("c", 8, 416, 984, 270, "Attention skip, biases and masked heads")
    # Three addend cards
    cards_y = 452
    # α·A with a real 12×37 strip (hatched no-op column + 36 building columns)
    f.rect(24, cards_y, 300, 70, fill="#FFF8EE", stroke=ORANGE, sw=1.2, rx=8)
    cell = 2.15
    gx, gy = 36, cards_y + 18
    f.hatched(gx, gy, cell, 12 * cell, stroke=INK, sw=0.5, step=3.2)
    f.grid(gx + cell, gy, 12, 36, cell, lambda r, c: heat_blue(f.ATTN[r][c]), sw=0.1, frame=ORANGE)
    M(168, cards_y + 22, "*α*·*A*", anchor="start", color="#8A5A00", weight="bold")
    T(168, cards_y + 42, "α learned, 0.34–0.49", anchor="start", weight="bold", color="#8A5A00")
    T(168, cards_y + 60, "no-op column = 0", anchor="start", color=MUTED)

    f.rect(340, cards_y, 300, 70, fill=CARD, stroke=LINE, sw=1.1, rx=8)
    M(490, cards_y + 28, "−*η* · *d̃*    distance prior", color=INK)
    T(490, cards_y + 50, "η = 0.5, fixed", color=MUTED)

    f.rect(656, cards_y, 312, 70, fill=CARD, stroke=DASH_EDGE, sw=1.1, rx=8, dash="4 3")
    M(812, cards_y + 24, "*β*_{urg}·urg + *β*_{aux}·σ(*y*^{aux})", color=MUTED)
    T(812, cards_y + 44, "rescue / medical rows", color=MUTED)
    M(812, cards_y + 60, "*β*_{urg} = *β*_{aux} = 0, inactive", color=MUTED)

    # Actor and logit grid
    f.trapezoid(24, 560, 64, 72, POL_FILL, POL_EDGE, label="Actor", size=FS)
    T(56, 650, "256–128", color=MUTED)
    cell = 3.05
    lx, ly = 130, 566
    import random
    rng = random.Random(7)
    base = [[rng.random() for _ in range(37)] for _ in range(12)]
    f.grid(lx, ly, 12, 37, cell,
           lambda r, c: f.lerp_color("#F4F1FA", "#6A51A3", base[r][c] * 0.9), sw=0.12, frame=POL_EDGE)
    M(lx + 37 * cell / 2, ly + 12 * cell + 18, "*L*_{MLP}  *U*×(*B*+1)", color=INK)
    arrow(90, 596, lx - 2, 596)
    px, py = 268, 596
    # plus is further right — set after measuring grid end
    grid_right = lx + 37 * cell
    px = grid_right + 48
    f.plus_node(px, py, r=12, color=INK)
    arrow(grid_right + 2, py, px - 14, py)

    bus = 546
    # Bus spans all three addend cards so every drop line meets it (V3 fix:
    # previously ended at the plus node, leaving the η·D̃ and β/γ drops detached).
    f.line(174, bus, 812, bus, color=LINE, sw=1.3)
    arrow(px, bus, px, py - 14)
    for cx, color, dash in ((174, ORANGE, None), (490, LINE, None), (812, DASH_EDGE, "4 3")):
        f.line(cx, cards_y + 70, cx, bus, color=color, sw=1.5 if color == ORANGE else 1.15, dash=dash)

    # Peer, mask, heads
    sx = px + 28
    f.rect(sx, 568, 168, 64, fill=POL_FILL, stroke=POL_EDGE, sw=1.2, rx=8)
    T(sx + 84, 588, "Same-type peers", weight="bold")
    M(sx + 84, 608, "−0.3 · mean", color=INK)
    T(sx + 84, 624, "per building column", color=MUTED)
    arrow(px + 14, py, sx - 2, py)

    mx = sx + 184
    f.rect(mx, 568, 120, 64, fill=POL_FILL, stroke=POL_EDGE, sw=1.2, rx=8)
    T(mx + 60, 588, "Action mask", weight="bold")
    for r in range(2):
        for c in range(8):
            cx_, cy_ = mx + 14 + c * 12, 600 + r * 12
            if (r + c) % 3 == 0:
                f.hatched(cx_, cy_, 10, 10, stroke=POL_EDGE, sw=0.6, step=4)
            else:
                f.rect(cx_, cy_, 10, 10, fill=WHITE, stroke=POL_EDGE, sw=0.6, rx=1)
    arrow(sx + 170, py, mx - 2, py)

    hx = mx + 136
    f.rect(hx, 568, 150, 64, fill=POL_EDGE, stroke=POL_EDGE, sw=1.2, rx=8)
    M(hx + 75, 590, "*U* categorical", weight="bold", color=WHITE)
    M(hx + 75, 612, "*π*(*a*_{*u*} | *s*)", color=WHITE)
    arrow(mx + 122, py, hx - 2, py)
    M(860, 612, "*a*_{*t*} → env.", anchor="start", color=MUTED)

    M(500, 676, "*ℓ*^{peer}_{*u*,*j*} = *ℓ*_{*u*,*j*} − 0.3 · mean_{*v* ∈ 𝒢(*u*) ∖ {*u*}} *ℓ*_{*v*,*j*}",
      color=INK)


# ---------------------------------------------------------------------------
# (d) Rescue rates  (e) Training
# ---------------------------------------------------------------------------

def draw_d():
    panel("d", 8, 694, 360, 230, "Rescue rate")
    rows = [
        ("Initial RL", 29.92, None, GRAY),
        ("Expert heuristic", 44.93, None, ORANGE),
        ("trial_0029", 48.51, 2.52, BLUE),
    ]
    x0, x1 = 140, 300
    scale = (x1 - x0) / 60
    top, bot = 748, 860
    f.line(x0, top, x0, bot, color="#C8C8C8", sw=1)
    for tick, lab in ((0, "0"), (30, "30"), (60, "60%")):
        xx = x0 + tick * scale
        f.line(xx, bot, xx, bot + 4, color="#C8C8C8", sw=1)
        T(xx, bot + 18, lab, color=MUTED)
    for i, (lab, v, sd, col) in enumerate(rows):
        y = 770 + i * 32
        T(x0 - 8, y + 4, lab, anchor="end", weight="bold" if sd else "normal")
        f.rect(x0, y - 8, v * scale, 16, fill=col, rx=3)
        if sd:
            for xx in (v - sd, v + sd):
                f.line(x0 + xx * scale, y - 5, x0 + xx * scale, y + 5, color=INK, sw=1.2)
            f.line(x0 + (v - sd) * scale, y, x0 + (v + sd) * scale, y, color=INK, sw=1.2)
        T(x0 + (v + (sd or 0)) * scale + 8, y + 4, f"{v:.2f}", anchor="start",
          weight="bold" if sd else "normal", color=BLUE if sd else INK)
    T(20, 904, "Whisker: ±2.52 pp, pop. SD of", anchor="start", color=MUTED)
    T(20, 918, "five group means. 100 scenarios.", anchor="start", color=MUTED)


def draw_e():
    panel("e", 376, 694, 616, 230, "MaskablePPO training")
    rows = [
        "Reward    r = r_obj + r_shape†     +14 / rescue,  −3 / death",
        "Rollouts    4 envs × 512 steps, action masks applied",
        "PPO    clip 0.2 · ent. 0.01 · GAE(γ=0.998, λ=0.95) · lr 3e-4→5e-5",
        "Aux. BCE    weight 0.05 on 2 heads, separate Adam step",
        "Checkpoints    best val. rescue / 50k · 2M steps · 5 seeds",
    ]
    y = 732
    for i, lab in enumerate(rows):
        f.rect(390, y, 586, 30, fill=CARD, stroke="#B0B6BE", sw=1, rx=6)
        T(404, y + 20, f"{i + 1}   {lab}", anchor="start")
        y += 34
    T(390, 910, "† Shaping is training-only. Evaluation uses r_obj with greedy action selection.",
      anchor="start", color=MUTED)


def build_svg() -> str:
    f.SANS = "Arial, Helvetica, sans-serif"
    f.ACCENT = ORANGE
    f.UNIT_COLORS.update({
        "drone": "#3D8FD1", "search": "#6A51A3", "rescue": "#009E73",
        "medical": "#CC79A7", "clearance": "#9C6B00",
    })
    f.els.clear()
    f.add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
    f.defs()
    f.rect(0, 0, W, H, fill=WHITE, rx=0)
    draw_a()
    task_chain()
    draw_b()
    draw_c()
    draw_d()
    draw_e()
    f.add("</svg>")
    return "\n".join(f.els)


def export_staged(out_dir: Path) -> None:
    """Reuse established SVG/PPTX generation; rasterise with bundled sharp."""
    import hashlib
    import json
    import subprocess
    from PIL import Image
    import svg_to_pptx as s2p

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = "12_trial_0029_figure1_v5"
    svg = build_svg()
    svg_path = out_dir / f"{stem}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    dpi, width_cm = 1000, 16.0
    px_w = round(width_cm / 2.54 * dpi)
    px_h = round(H * px_w / W)
    import shutil as _shutil
    import tempfile as _tempfile
    node_env = os.environ.get("NC_NODE_RUNTIME") or _shutil.which("node")
    node_packages_env = os.environ.get("NC_NODE_PACKAGES", "")
    sharp_dir = Path(node_packages_env) / "sharp" if node_packages_env else None
    png_path = out_dir / f"{stem}.png"
    renderer_used = "headless Chrome"
    if node_env and sharp_dir and sharp_dir.exists():
        subprocess.run([
            str(node_env), str(Path(__file__).with_name("rasterize_svg.mjs")),
            str(sharp_dir), str(svg_path),
            str(png_path), str(px_w), str(px_h), str(dpi),
        ], check=True, timeout=60)
        renderer_used = "Node sharp/libvips (SVG rasterisation)"
    else:
        scale = px_w / W
        html = (
            "<!doctype html><html><head><meta charset='utf-8'><style>"
            f"html,body{{margin:0;padding:0;background:#fff}} svg{{display:block;width:{W}px;height:{H}px}}"
            f"</style></head><body>{svg}</body></html>"
        )
        with _tempfile.TemporaryDirectory() as tmp:
            src_html = Path(tmp) / "fig.html"
            src_html.write_text(html, encoding="utf-8")
            raw_png = Path(tmp) / "raw.png"
            f._run_chrome(
                [
                    f.CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                    "--no-first-run", "--no-default-browser-check",
                    f"--user-data-dir={tmp}/profile",
                    f"--window-size={W},{H}",
                    f"--force-device-scale-factor={scale:.6f}",
                    f"--screenshot={raw_png}", src_html.as_uri(),
                ],
                raw_png,
                timeout_s=180,
            )
            Image.open(raw_png).convert("RGB").crop((0, 0, px_w, px_h)).save(
                png_path, dpi=(dpi, dpi), optimize=True
            )
    im = Image.open(out_dir / f"{stem}.png")
    shapes = s2p.convert_svg(
        svg, out_dir / f"{stem}.pptx", width_cm,
        "Optimised reinforcement-learning dispatch policy",
    )
    dependencies = [
        PROJECT_ROOT / "scripts/render_trial_0029_figure1_v2.py",
        PROJECT_ROOT / "scripts/render_trial_0029_figure1.py",
        PROJECT_ROOT / "scripts/svg_to_pptx.py",
        PROJECT_ROOT.parent / "trajectory/policies/trial_0029.py",
    ]
    manifest = {
        "output_stem": stem, "canvas": [W, H], "png_pixels": list(im.size),
        "dpi": dpi, "width_cm": width_cm, "pptx_shape_count": shapes,
        "renderer": renderer_used,
        "frozen_implementation_locator": "reproduction/trajectory/policies/trial_0029.py",
        "dependency_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in dependencies if p.is_file()
        },
        "outputs_sha256": {
            f"{stem}.{ext}":
            hashlib.sha256((out_dir / f"{stem}.{ext}").read_bytes()).hexdigest()
            for ext in ("svg", "png", "pptx")
        },
    }
    (out_dir / "figure_v5_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_dir": str(out_dir), "png_pixels": list(im.size),
                      "pptx_shapes": shapes}, ensure_ascii=False))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "figures")
    args = parser.parse_args()
    export_staged(args.out_dir.resolve())
