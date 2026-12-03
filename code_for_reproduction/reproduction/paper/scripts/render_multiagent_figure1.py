"""Render a Figure 1 that focuses on the agents of the autonomous research system.

16 cm wide, same type scale and icon language as ``render_system_figure1.py``:

(a) One research round as a chain of seven roles (five bounded LLM agents and
    two program steps) invoked by the deterministic orchestrator, with the
    artifact each role hands to the next, the editor–checker fix loop and the
    memory that closes the loop to the next round.
(b) Division of labour: LLM roles reason and propose, programs act; strict
    schemas sit between them.
(c) Cooperation across rounds: the alternating intent schedule, rewritten
    memory and the append-only graph.

Outputs ``paper/figures/14_multiagent_figure1.{svg,png,pdf}``.
"""
from __future__ import annotations

from render_system_figure1 import (
    ACCENT, FAIL, FS_BODY, FS_SMALL, MONO, PROG_EDGE, PROG_FILL, ROLE, SLATE, WIDTH_CM, add, check,
    circle, commit_glyph, cross, cylinder, defs, doc, gear, label, line, lock, panel, path, pencil,
    program_node, rect, render, role_glyph, role_node, text, tint, vector_shadows, els, chip_glyph,
)
from render_trial_0029_figure1 import MUTED

STEM = "14_multiagent_figure1"
W, H = 1000, 640

CARDS = [  # kind, type, stage, name, function, hand-off artifact
    ("summariser", "role", "S1·S5", ("RL-state", "summariser"), ("summarises", "rl.py state"), "RL summary"),
    ("direction", "role", "S2", ("Direction", "planner"), ("reads memory,", "plans edit"), "edit plan"),
    ("editor", "role", "S3a", ("Code", "editor"), ("edits rl.py by", "exact replace"), "diff"),
    ("checker", "role", "S3b", ("Contract", "checker"), ("reviews diff", "against plan"), "verdict"),
    ("train", "prog", "S4", ("Train &", "evaluate"), ("5 seeds × 20", "paired runs"), "metrics"),
    ("interpreter", "role", "S6", ("Evaluation", "interpreter"), ("explains why", "metrics moved"), "diagnosis"),
    ("finalize", "prog", "S7", ("Finalise", "& record"), ("verifies IDs,", "commits + logs"), "graph node"),
    ("curator", "role", "S8", ("Memory", "curator"), ("distils lessons", "into advice"), "advice"),
]
CW, CX0, CSTEP = 106, 20, 122
CY0, CY1 = 96, 270


def card_x(i):
    return CX0 + i * CSTEP


def terminal_icon(cx, cy, k=1.0, color=SLATE):
    rect(cx - 11 * k, cy - 9 * k, 22 * k, 18 * k, fill=color, rx=3 * k)
    path(f"M{cx - 6 * k},{cy - 3 * k} L{cx - 2 * k},{cy} L{cx - 6 * k},{cy + 3 * k}", color="#ffffff", sw=1.6 * k)
    line(cx, cy + 4 * k, cx + 6 * k, cy + 4 * k, color="#ffffff", sw=1.6 * k)


def forbidden(cx, cy, r=14):
    circle(cx, cy, r, stroke=FAIL, sw=2.2)
    line(cx - r * 0.7, cy + r * 0.7, cx + r * 0.7, cy - r * 0.7, color=FAIL, sw=2.2)


def shield_icon(cx, cy, k=1.0, color=SLATE):
    add(f'<path d="M{cx},{cy - 10 * k} L{cx + 8.5 * k},{cy - 6.5 * k} L{cx + 8.5 * k},{cy + 0.5 * k} '
        f'Q{cx + 8.5 * k},{cy + 7.5 * k} {cx},{cy + 11 * k} Q{cx - 8.5 * k},{cy + 7.5 * k} {cx - 8.5 * k},{cy + 0.5 * k} '
        f'L{cx - 8.5 * k},{cy - 6.5 * k} Z" fill="{color}"/>')
    path(f"M{cx - 4.2 * k},{cy + 0.4 * k} L{cx - 1 * k},{cy + 3.8 * k} L{cx + 4.6 * k},{cy - 3.4 * k}",
         color="#ffffff", sw=2 * k)


# ---------------------------------------------------------------------------
# Panel (a): role chain in one round
# ---------------------------------------------------------------------------

def draw_panel_a():
    panel("a", 8, 8, 984, 370, "Role collaboration in one research round")
    lx = 650
    circle(lx, 27, 7, fill=ROLE["direction"])
    label(lx + 12, 32, "LLM agent", size=FS_SMALL, anchor="start", color="#4b5563")
    rect(lx + 88, 20, 14, 14, fill=PROG_FILL, stroke=PROG_EDGE, sw=1.3, rx=3)
    label(lx + 108, 32, "program", size=FS_SMALL, anchor="start", color="#4b5563")
    line(lx + 172, 27, lx + 200, 27, color=SLATE, sw=1.8, marker="arr")
    label(lx + 206, 32, "validated hand-off", size=FS_SMALL, anchor="start", color="#4b5563")

    # Orchestrator bar
    add(f'<rect x="20" y="44" width="960" height="30" rx="8" fill="{tint(SLATE, 0.88)}" stroke="{SLATE}" '
        f'stroke-width="1.4" filter="url(#shadow)"/>')
    gear(38, 59, r=7.5)
    add(f'<text x="54" y="64" font-family="Helvetica Neue, Helvetica, Arial, sans-serif" font-size="{FS_BODY}" '
        f'fill="#1f2430"><tspan font-weight="bold">Deterministic orchestrator</tspan>'
        f'<tspan dx="10" font-size="{FS_SMALL}" fill="#4b5563">fixed stage order · bounded context in · '
        f'strict schema out</tspan></text>')
    cross(758, 59, r=4.5)
    label(770, 64, "failed stage → restore & log", size=FS_SMALL, anchor="start", color=FAIL, weight="bold")

    for i, (kind, typ, stage, name, func, out) in enumerate(CARDS):
        x = card_x(i)
        cx = x + CW / 2
        col = ROLE.get(kind, SLATE)
        line(cx, 75, cx, CY0 - 10, color=SLATE, sw=1.3, dash="2.5 2.5", marker="arr")
        if typ == "role":
            add(f'<rect x="{x}" y="{CY0}" width="{CW}" height="{CY1 - CY0}" rx="10" fill="#ffffff" '
                f'stroke="{col}" stroke-width="1.6" filter="url(#shadow)"/>')
            rect(x + 1, CY0 + 1, CW - 2, 46, fill=tint(col, 0.9), rx=9)
            role_node(cx, CY0 + 40, kind, r=21)
        else:
            add(f'<rect x="{x}" y="{CY0}" width="{CW}" height="{CY1 - CY0}" rx="10" fill="{PROG_FILL}" '
                f'stroke="{PROG_EDGE}" stroke-width="1.4" stroke-dasharray="5 3" filter="url(#shadow)"/>')
            program_node(cx, CY0 + 40, kind, s=42)
        rect(cx - 21, CY0 - 9, 42, 18, fill=SLATE if typ == "prog" else col, rx=9)
        label(cx, CY0 + 4.5, stage, size=FS_SMALL, color="#ffffff", weight="bold")
        label(cx, CY0 + 88, name[0], weight="bold")
        label(cx, CY0 + 105, name[1], weight="bold")
        label(cx, CY0 + 127, func[0], size=FS_SMALL, color="#4b5563")
        label(cx, CY0 + 143, func[1], size=FS_SMALL, color="#4b5563")
        pill_c = col if typ == "role" else SLATE
        rect(x + 6, CY1 - 26, CW - 12, 19, fill=tint(pill_c, 0.86), stroke=tint(pill_c, 0.45), sw=0.9, rx=9.5)
        label(cx, CY1 - 12, out, size=FS_SMALL, color=pill_c, weight="bold")
        if i < len(CARDS) - 1:
            line(x + CW + 2, CY1 - 16, card_x(i + 1) - 2, CY1 - 16, color=SLATE, sw=1.9, marker="arr")

    # Editor ⇄ checker fix loop (S3a ⇄ S3b)
    ex, kx = card_x(2) + CW / 2, card_x(3) + CW / 2
    path(f"M{kx - 10},{CY1 + 1} C{kx - 10},{CY1 + 26} {ex + 10},{CY1 + 26} {ex + 10},{CY1 + 3}",
         color=ROLE["checker"], sw=1.9, dash="4 3", marker="arr_checker")
    label((ex + kx) / 2, CY1 + 15, "fix · ≤10 turns", size=FS_SMALL, color=ROLE["checker"], weight="bold")

    # S5 refresh cue between S4 and S6
    tx_mid = (card_x(4) + CW + card_x(5)) / 2
    rect(tx_mid - 46, CY1 + 6, 92, 18, fill=tint(ROLE["summariser"], 0.88), stroke=tint(ROLE["summariser"], 0.45), sw=0.9, rx=9)
    label(tx_mid, CY1 + 19.5, "S5: refresh", size=FS_SMALL, color=ROLE["summariser"], weight="bold")

    # Stores and the loop to the next round
    fx = card_x(6) + CW / 2
    ux = card_x(7) + CW / 2
    sy = 310
    cylinder(fx, sy, 40, 42, SLATE, "#2f3640", "graph")
    label(fx, sy + 39, "graph ledger", size=FS_SMALL, color=SLATE, weight="bold")
    line(fx, CY1 + 1, fx, sy - 24, color=SLATE, sw=1.8, marker="arr")
    cylinder(ux, sy, 40, 42, ROLE["curator"], "#8f3358", "memory")
    label(ux, sy + 39, "memory", size=FS_SMALL, color=ROLE["curator"], weight="bold")
    line(ux, CY1 + 1, ux, sy - 24, color=ROLE["curator"], sw=1.8, marker="arr_curator")
    path(f"M{fx + 22},{sy - 6} C{fx + 48},{sy - 6} {ux - 46},{CY1 + 20} {ux - 30},{CY1 + 3}", color=SLATE, sw=1.4,
         dash="3 3", marker="arr")

    dx = card_x(1) + CW / 2
    path(f"M{ux + 21},{sy} H974 V364 H{dx} V{CY1 + 3}", color=ROLE["curator"], sw=2.2, marker="arr_curator")
    msg = "next round: advice selects the parent trial and the change to try"
    rect(235, 355, 488, 18, fill="#f6f7fb", rx=4)
    label(479, 369, msg, size=FS_SMALL, color=ROLE["curator"], weight="bold")


# ---------------------------------------------------------------------------
# Panel (b): LLMs reason, programs act
# ---------------------------------------------------------------------------

def draw_panel_b():
    panel("b", 8, 388, 488, 244, "LLMs reason, programs act")

    # LLM side (all 6 roles)
    for i, k in enumerate(ROLE):
        circle(24 + i * 9, 432, 5.2, fill=ROLE[k], stroke="#ffffff", sw=1)
    label(82, 437, "LLM agents", weight="bold", anchor="start")
    verbs = [("summariser", "summarise"), ("direction", "plan"), ("editor", "edit"), ("checker", "review"),
             ("interpreter", "explain"), ("curator", "distil")]
    for i, (k, v) in enumerate(verbs):
        y = 456 + i * 23
        circle(30, y, 9.2, fill=ROLE[k])
        role_glyph(30, y, k, k=0.44)
        label(44, y + 4.5, v, size=FS_SMALL, anchor="start", weight="bold", color=ROLE[k])
    doc(116, 466, 22, 28, "#9aa1ab", lines=2)
    forbidden(127, 480)
    terminal_icon(160, 480)
    forbidden(160, 480)
    circle(127, 528, 13, fill=PROG_FILL, stroke=PROG_EDGE, sw=1)
    commit_glyph(127, 528, k=0.75)
    forbidden(127, 528)
    lock(160, 528, k=1.2, color=SLATE)
    forbidden(160, 528)
    label(144, 566, "no file, shell,", size=FS_SMALL, color=FAIL)
    label(144, 582, "Git or ledger", size=FS_SMALL, color=FAIL)
    label(144, 598, "access", size=FS_SMALL, color=FAIL)

    # Schema gate
    gx = 238
    add(f'<rect x="{gx - 30}" y="448" width="60" height="146" rx="12" fill="#ffffff" stroke="{SLATE}" '
        f'stroke-width="1.6" filter="url(#shadow)"/>')
    shield_icon(gx, 478, k=1.2)
    label(gx, 512, "strict", size=FS_SMALL, weight="bold")
    label(gx, 528, "schema", size=FS_SMALL, weight="bold")
    label(gx, 548, "+ budget", size=FS_SMALL, color=MUTED)
    line(186, 470, gx - 32, 470, color=SLATE, sw=1.8, marker="arr")
    line(gx + 32, 470, 300, 470, color=SLATE, sw=1.8, marker="arr")
    line(300, 572, gx + 32, 572, color=SLATE, sw=1.8, marker="arr")
    line(gx - 32, 572, 186, 572, color=SLATE, sw=1.8, marker="arr")
    label(gx, 440, "proposals →", size=FS_SMALL, color=SLATE, weight="bold")
    label(gx, 614, "← bounded context", size=FS_SMALL, color=SLATE, weight="bold")

    # Program side
    gear(318, 432, r=7)
    label(332, 437, "Programs", weight="bold", anchor="start")
    acts = [("pencil", "write candidate"), ("shield", "run gates"), ("chip", "train & evaluate"),
            ("commit", "commit & record"), ("lock", "isolate & restore")]
    for i, (icon, v) in enumerate(acts):
        y = 462 + i * 26
        rect(312, y - 11, 22, 22, fill=PROG_FILL, stroke=PROG_EDGE, sw=1.2, rx=5)
        if icon == "pencil":
            pencil(323, y, k=1.0, color=SLATE)
        elif icon == "shield":
            shield_icon(323, y, k=0.7)
        elif icon == "chip":
            chip_glyph(323, y, k=0.42)
        elif icon == "commit":
            commit_glyph(323, y, k=0.55)
        else:
            lock(323, y + 1, k=0.9, color=SLATE)
        label(342, y + 5, v, anchor="start", color="#1f2430")
    label(312, 602, "only programs change state", size=FS_SMALL, anchor="start", color=SLATE, weight="bold")


# ---------------------------------------------------------------------------
# Panel (c): cooperation across rounds
# ---------------------------------------------------------------------------

def mini_dag(cx, cy, n):
    pts = [(cx - 30, cy + 10), (cx - 12, cy - 6), (cx + 6, cy + 10), (cx + 22, cy - 8), (cx + 34, cy + 8)]
    parents = [None, 0, 1, 1, 3]
    for i in range(1, n):
        line(*pts[parents[i]], *pts[i], color="#b9bfca" if i < n - 1 else ACCENT, sw=1.6)
    for i in range(n):
        new = i == n - 1
        circle(*pts[i], 4.6 if new else 3.8, fill=ACCENT if new else SLATE, stroke="#ffffff", sw=0.8)


def draw_panel_c():
    panel("c", 506, 388, 486, 244, "Cooperation across rounds")
    tiles = [(592, "round t", "exploit", ROLE["direction"], 3),
             (749, "round t+1", "explore", ROLE["checker"], 4),
             (906, "round t+2", "exploit", ROLE["direction"], 5)]
    ty0, ty1 = 434, 504
    for i, (cx, name, intent, icol, n) in enumerate(tiles):
        add(f'<rect x="{cx - 52}" y="{ty0}" width="104" height="{ty1 - ty0}" rx="10" fill="#ffffff" '
            f'stroke="{PROG_EDGE}" stroke-width="1.4" filter="url(#shadow)"/>')
        label(cx, ty0 + 22, name, weight="bold")
        for j, k in enumerate(ROLE):
            circle(cx - 37.5 + j * 15, ty0 + 46, 6.2, fill=ROLE[k])
        rect(cx - 34, ty1 + 8, 68, 20, fill=tint(icol, 0.85), stroke=tint(icol, 0.4), sw=0.9, rx=10)
        label(cx, ty1 + 23, intent, size=FS_SMALL, color=icol, weight="bold")
        add(f'<rect x="{cx - 50}" y="552" width="100" height="44" rx="8" fill="#ffffff" stroke="#d5dae1" '
            f'stroke-width="1"/>')
        mini_dag(cx - 2, 574, n)
        line(cx, ty1 + 30, cx, 550, color=SLATE, sw=1.4, dash="2.5 2.5", marker="arr")
        if i < 2:
            mx = (cx + tiles[i + 1][0]) / 2
            cylinder(mx, 469, 26, 32, ROLE["curator"], "#8f3358", "memory")
            line(cx + 53, 469, mx - 15, 469, color=ROLE["curator"], sw=1.8, marker="arr_curator")
            line(mx + 15, 469, tiles[i + 1][0] - 54, 469, color=ROLE["curator"], sw=1.8, marker="arr_curator")
            label(mx, 446, "advice", size=FS_SMALL, color=ROLE["curator"], weight="bold")
            line(cx + 52, 574, tiles[i + 1][0] - 52, 574, color=SLATE, sw=1.4, marker="arr")
    label(749, 618, "memory is rewritten each round; the graph only grows (new node in orange)",
          size=FS_SMALL, color="#4b5563")


def build_svg() -> str:
    els.clear()
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_CM}cm" height="{WIDTH_CM * H / W:.3f}cm" '
        f'viewBox="0 0 {W} {H}">')
    defs()
    rect(0, 0, W, H, fill="#ffffff", rx=0)
    draw_panel_a()
    draw_panel_b()
    draw_panel_c()
    add("</svg>")
    return "\n".join(vector_shadows(els))


if __name__ == "__main__":
    render(build_svg(), stem=STEM, w=W, h=H)
    print(f"wrote paper/figures/{STEM}.{{svg,png,pdf}}")
