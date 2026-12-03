"""Render a Figure 1 that illustrates the urban earthquake-rescue environment.

16 cm wide, same type scale and icon language as ``render_system_figure1.py``.
The map in panel (a) is not drawn by hand: it is a live snapshot of
``QuakeRescueEnv`` (seed 0) after 10 steps of the frozen expert heuristic, on
the cached OSM scene of HIT's first campus.

(a) Real 2 km x 2 km OSM scene: epicenter and attenuation rings, the sampled
    target buildings coloured by damage state, blocked/cleared road segments,
    the base and the units with their remaining routes.
(b) The five heterogeneous unit types: role, mobility and the resource that
    limits them, with the per-step travel distance.
(c) Survivor life cycle (hidden -> discovered -> rescued / dead) and the
    injury-dependent energy decay that sets the deadlines.
(d) The Gymnasium MDP interface: dict observation, centralized dispatcher,
    masked MultiDiscrete action (real mask from the snapshot) and reward.

V2 of ``render_env_figure1.py`` with the same data binding and a revised visual
layer: monotone damage scale (light yellow to dark red), dark-grey blocked roads,
clearing roads in the clearance-unit colour, Okabe-Ito based unit and survivor
colours, and layouts that hold a 6 pt text floor. Exported to PNG/PPTX by
``render_schematics_v2.py`` as ``paper/figures/15_env_figure1_v3``.

V3 (manuscript revision): the realization-specific entity counts (target-building
count, per-type unit counts, per-damage-state building counts) are no longer
printed; tensor shapes in panel (d) use the symbolic sizes B (buildings),
U (units) and R (road segments).
"""
from __future__ import annotations

import json
import math as m
import os
import sys
from collections import Counter
from pathlib import Path

from render_system_figure1 import (
    FS_BODY, FS_SMALL, PANEL_FILLS, SLATE, WIDTH_CM, add, circle, label, line, path, rect, render, star,
    text, tint, unit_badge, vector_shadows, els,
)
from render_trial_0029_figure1 import INK, MUTED, SANS, UNIT_COLORS, esc, math

# Version02 note (2026-10-19 migration): the environment snapshot imports the
# project simulator (<repo>/scripts/quake_rescue_env.py, heuristic.py) and reads the
# cached OSM scene (<repo>/cache/). These are registered external dependencies; they
# are read only. ROOT is the repository root, not a paper version directory.
ROOT = Path(__file__).resolve().parents[3]          # repository root
sys.path.insert(0, str(ROOT))
from scripts.heuristic import _expert_actions  # noqa: E402
from scripts.quake_rescue_env import EnvConfig, QuakeRescueEnv  # noqa: E402

STEM = "15_env_figure1_v3"
W, H = 1000, 640
SEED, SNAP_STEP = 0, 1
FS_TITLE = 19

PANEL_FILLS.update({k: ("#F7F7F7", "#C8C8C8") for k in "abcd"})

DS_COLORS = ["#FFE38A", "#FDB44E", "#F46D43", "#C51B1B", "#67001F"]
DS_NAMES = ["none", "slight", "moderate", "severe", "collapse"]
BLOCK = "#4D4D4D"
CLEARED = "#9C6B00"
QUAKE = "#A50026"
UNIT_NAMES = {"drone": "Drone", "search": "Search", "rescue": "Rescue", "medical": "Medical",
              "clearance": "Clearance"}
SURV = {"hidden": "#9aa1ab", "discovered": "#E69F00", "rescued": "#009E73", "dead": "#2b2f36",
        "triage": "#CC79A7"}
INJURY = {"severe": "#D55E00", "moderate": "#E69F00", "mild": "#0072B2"}


# ---------------------------------------------------------------------------
# Environment snapshot
# ---------------------------------------------------------------------------

def snapshot() -> dict:
    os.chdir(ROOT)
    env = QuakeRescueEnv(EnvConfig(seed=SEED))
    epi = {}
    sample = env._sample_epicenter

    def record():
        epi["xy"] = sample()
        return epi["xy"]

    env._sample_epicenter = record
    obs, _ = env.reset(seed=SEED)
    injuries = Counter(s.injury_level for s in env.survivors)
    blocked0 = env.initial_blocked_road_count
    planned: dict[int, list] = {}
    assign = env._assign_unit

    def record_route(unit, building):
        start = unit.position
        ok = assign(unit, building)
        if ok:
            planned[unit.id] = [start] + list(unit.route)
        return ok

    env._assign_unit = record_route
    mask = actions = None
    for _ in range(SNAP_STEP):
        planned.clear()
        mask = env.get_action_mask(flat=False)
        actions = _expert_actions(obs, action_masks=mask.reshape(-1))
        obs, *_ = env.step(actions)
    scene = json.loads(Path(env.cfg.scenario_file).read_text())
    target_ids = {b.osm_id: b for b in env.buildings}
    pos = env.road_node_positions
    return {
        "extent": env.spatial_extent_m,
        "epicenter": epi["xy"],
        "base": env.base,
        "context": [b["footprint"] for b in scene["buildings"] if b["id"] not in target_ids],
        "targets": [(b, next(s["footprint"] for s in scene["buildings"] if s["id"] == b.osm_id))
                    for b in env.buildings],
        "roads": [(pos[s["from"]], pos[s["to"]], s) for s in env.road_segments],
        "units": env.units,
        "survivors": env.survivors,
        "injuries": injuries,
        "blocked0": blocked0,
        "n_roads": len(env.road_segments),
        "mask": mask,
        "actions": actions,
        "segments": env.road_segment_map,
        "planned": dict(planned),
        "time_h": env.current_time * env.cfg.real_hours_per_step,
        "rescued": env.rescued_count,
        "discovered": sum(s.discovered for s in env.survivors),
        "n_survivors": env.survivor_count,
        "cfg": env.cfg,
    }


# ---------------------------------------------------------------------------
# Glyphs
# ---------------------------------------------------------------------------

def person(cx, cy, k=1.0, color=SLATE):
    circle(cx, cy - 5.2 * k, 3.1 * k, fill=color)
    add(f'<path d="M{cx - 5.4 * k:.2f},{cy + 6.5 * k:.2f} L{cx - 5.4 * k:.2f},{cy + 2.2 * k:.2f} '
        f'Q{cx - 5.4 * k:.2f},{cy - 1.2 * k:.2f} {cx:.2f},{cy - 1.2 * k:.2f} '
        f'Q{cx + 5.4 * k:.2f},{cy - 1.2 * k:.2f} {cx + 5.4 * k:.2f},{cy + 2.2 * k:.2f} '
        f'L{cx + 5.4 * k:.2f},{cy + 6.5 * k:.2f} Z" fill="{color}"/>')


def base_icon(cx, cy, k=1.0):
    add(f'<rect x="{cx - 9 * k:.2f}" y="{cy - 9 * k:.2f}" width="{18 * k:.2f}" height="{18 * k:.2f}" '
        f'rx="{3.5 * k:.2f}" fill="{INK}" stroke="#ffffff" stroke-width="{1.4 * k:.2f}" filter="url(#shadow)"/>')
    line(cx - 3.6 * k, cy - 5.5 * k, cx - 3.6 * k, cy + 5.8 * k, color="#ffffff", sw=1.5 * k)
    add(f'<path d="M{cx - 3.6 * k:.2f},{cy - 5.5 * k:.2f} L{cx + 5 * k:.2f},{cy - 3 * k:.2f} '
        f'L{cx - 3.6 * k:.2f},{cy - 0.4 * k:.2f} Z" fill="#ffffff"/>')


def epicenter_icon(cx, cy, r=8.5):
    circle(cx, cy, r + 3.5, fill="#ffffff", opacity=0.9)
    star(cx, cy, r, fill=QUAKE, stroke="#ffffff")


def mini_tensor(x, y, w, h, color, rows=3, cols=4):
    rect(x, y, w, h, fill=tint(color, 0.82), stroke=color, sw=1.1, rx=2)
    for i in range(1, rows):
        line(x, y + i * h / rows, x + w, y + i * h / rows, color=tint(color, 0.45), sw=0.7)
    for j in range(1, cols):
        line(x + j * w / cols, y, x + j * w / cols, y + h, color=tint(color, 0.45), sw=0.7)


def net_glyph(cx, cy, k=1.0, color="#ffffff"):
    layers = [(-13, (-7, 0, 7)), (0, (-10, -3.3, 3.3, 10)), (13, (-4, 4))]
    for (x0, ys0), (x1, ys1) in zip(layers, layers[1:]):
        for y0 in ys0:
            for y1 in ys1:
                line(cx + x0 * k, cy + y0 * k, cx + x1 * k, cy + y1 * k, color=color, sw=0.6 * k, opacity=0.75)
    for x0, ys in layers:
        for y0 in ys:
            circle(cx + x0 * k, cy + y0 * k, 2.4 * k, fill=color)


def arrow(x1, y1, x2, y2, color=SLATE, sw=1.6, marker="arr", dash=None):
    line(x1, y1, x2, y2, color=color, sw=sw, marker=marker, dash=dash)


def defs():
    def mk(mid, color, size=10):
        return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.6" refY="5" markerWidth="{size}" '
                f'markerHeight="{size}" orient="auto-start-reverse" markerUnits="userSpaceOnUse">'
                f'<path d="M0,0.6 L10,5 L0,9.4 L2.6,5 Z" fill="{color}"/></marker>')

    add("<defs>")
    add(mk("arr", SLATE, 10))
    add(mk("arr_s", SLATE, 8))
    add(mk("arr_dead", SURV["dead"], 9))
    add(mk("arr_triage", SURV["triage"], 9))
    for k, c in UNIT_COLORS.items():
        add(mk(f"arr_{k}", c, 8))
    add("</defs>")


def panel(key, x, y, w, h, title):
    fill, edge = PANEL_FILLS[key]
    rect(x, y, w, h, fill=fill, stroke=edge, sw=1.2, rx=10)
    add(f'<text x="{x + 12:.2f}" y="{y + 24:.2f}" font-family="{SANS}" font-size="{FS_TITLE}" '
        f'fill="{INK}"><tspan font-weight="bold">({key})</tspan>'
        f'<tspan font-weight="bold" dx="5">{esc(title)}</tspan></text>')


# ---------------------------------------------------------------------------
# Panel (a): OSM map snapshot
# ---------------------------------------------------------------------------

MX, MY, MS = 22, 44, 452


def rings(fp):
    """Footprints are stored as [ring, ...] or as a single ring of points."""
    if fp and isinstance(fp[0][0], (int, float)):
        return [fp]
    return fp


def draw_panel_a(s):
    panel("a", 8, 8, 480, 624, "Urban earthquake scene on a real OSM map")
    ext = s["extent"]
    k = MS / ext

    def P(xy):
        return MX + xy[0] * k, MY + (ext - xy[1]) * k

    def poly(fp):
        return " ".join("M" + " L".join(f"{P(p)[0]:.1f},{P(p)[1]:.1f}" for p in r) + " Z" for r in rings(fp))

    rect(MX, MY, MS, MS, fill="#efece4", stroke="#d6d0c2", sw=1, rx=6)
    add(f'<clipPath id="mapclip"><rect x="{MX}" y="{MY}" width="{MS}" height="{MS}" rx="6"/></clipPath>')
    add('<g clip-path="url(#mapclip)">')

    ex, ey = P(s["epicenter"])
    for i, rr in enumerate((560, 400, 250, 120)):
        circle(ex, ey, rr * k, fill=QUAKE, opacity=0.035 + 0.02 * i)
    for rr in (250, 560):
        circle(ex, ey, rr * k, stroke=QUAKE, sw=0.9, dash="4 3", opacity=0.55)

    ctx = " ".join(poly(fp) for fp in s["context"])
    add(f'<path d="{ctx}" fill="#d9d4c8" stroke="none"/>')

    width = {"trunk": 3.0, "trunk_link": 2.2, "primary": 2.6, "primary_link": 2.0, "secondary": 2.0,
             "tertiary": 1.5}
    for blocked_pass in (False, True):
        for a, b, seg in s["roads"]:
            if bool(seg["blocked"]) != blocked_pass:
                continue
            (x1, y1), (x2, y2) = P(a), P(b)
            w = width.get(seg["highway"], 0.9)
            if seg["blocked"]:
                line(x1, y1, x2, y2, color=BLOCK, sw=max(w, 1.5) + 0.3)
            elif seg.get("cleared"):
                line(x1, y1, x2, y2, color=CLEARED, sw=w + 1.6)
            else:
                line(x1, y1, x2, y2, color="#ffffff", sw=w + 1.2)
                line(x1, y1, x2, y2, color="#b9b3a6", sw=w * 0.45)

    by_seg = {id(seg): (a, b) for a, b, seg in s["roads"]}
    for u in s["units"]:
        if u.type == "clearance" and u.target_road_key is not None:
            (x1, y1), (x2, y2) = (P(p) for p in by_seg[id(s["segments"][u.target_road_key])])
            line(x1, y1, x2, y2, color="#ffffff", sw=5.2)
            line(x1, y1, x2, y2, color=CLEARED, sw=3.4, dash="4 2.5")

    for b, fp in s["targets"]:
        c = DS_COLORS[b.damage_state]
        add(f'<path d="{poly(fp)}" fill="{c}" stroke="{tint(c, -0.0)}" stroke-width="0.6"/>')
        bx, by = P((b.x, b.y))
        circle(bx, by, 4.6, fill=c, stroke="#ffffff", sw=1.1)
        if b.damage_state == 4:
            circle(bx, by, 7.6, stroke=c, sw=1.2)

    # Units: route planned by the latest dispatch, then a badge at the current position.
    for u in s["units"]:
        pts = [P(p) for p in s["planned"].get(u.id, [])]
        if len(pts) < 2:
            continue
        d = "M" + " L".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        c = UNIT_COLORS[u.type]
        path(d, color="#ffffff", sw=4.0, opacity=0.9)
        path(d, color=c, sw=2.0, dash="4.5 2.5" if u.type == "drone" else None, marker=f"arr_{u.type}")
    true = [P(u.position) for u in s["units"]]
    pos = [list(p) for p in true]
    for _ in range(200):
        for i in range(len(pos)):
            for j in range(i + 1, len(pos)):
                vx, vy = pos[j][0] - pos[i][0], pos[j][1] - pos[i][1]
                dist = m.hypot(vx, vy)
                if dist < 15.5:
                    if dist < 1e-6:
                        vx, vy, dist = m.cos(i + j), m.sin(i + j), 1.0
                    push = (15.5 - dist) / 2
                    pos[i][0] -= vx / dist * push
                    pos[i][1] -= vy / dist * push
                    pos[j][0] += vx / dist * push
                    pos[j][1] += vy / dist * push
    for u, (tx, ty), (ux, uy) in zip(s["units"], true, pos):
        if m.hypot(ux - tx, uy - ty) > 4:
            line(tx, ty, ux, uy, color=UNIT_COLORS[u.type], sw=0.9)
            circle(tx, ty, 1.8, fill=UNIT_COLORS[u.type])
    for u, (ux, uy) in zip(s["units"], pos):
        unit_badge(ux, uy, u.type, r=6.6)

    bx, by = P(s["base"])
    base_icon(bx, by, k=0.95)
    epicenter_icon(ex, ey)
    add("</g>")

    for tx, anchor, s_, col in ((bx - 13, "end", "Base", INK), (ex + 13, "start", "Epicentre", QUAKE)):
        y_ = (by if s_ == "Base" else ey) + 4.5
        add(f'<text x="{tx:.2f}" y="{y_:.2f}" font-family="{SANS}" font-size="{FS_SMALL}" font-weight="bold" '
            f'text-anchor="{anchor}" fill="{col}" stroke="#ffffff" stroke-width="3" paint-order="stroke">{s_}</text>')

    # Map furniture: timestamp, scale bar, north arrow.
    # Box sized to the bold header (~215 units in Arial at FS_SMALL) plus 8-unit padding each side.
    rect(MX + 8, MY + 8, 240, 40, fill="#ffffff", stroke="#d6d0c2", sw=0.9, rx=6, opacity=0.94)
    t_h = s["time_h"]
    when = f"{t_h * 60:.0f} min" if t_h < 1 else f"{t_h:.0f} h"
    head = "first dispatch" if SNAP_STEP == 1 else f"step {SNAP_STEP}"
    label(MX + 16, MY + 24, f"{head} · {when} after quake", size=FS_SMALL, anchor="start", weight="bold")
    label(MX + 16, MY + 40, f"{s['n_survivors']} survivors in this realisation",
          size=FS_SMALL - 1, anchor="start", color=MUTED)
    # Scale-bar box: labels are centred on the 0 and 500 m ticks, so pad by half a label width
    # ("500 m" is ~37 units) plus a margin on each side.
    sx, sy = MX + MS - 150, MY + MS - 16
    rect(sx - 14, sy - 20, 500 * k + 42, 30, fill="#ffffff", stroke="#d6d0c2", sw=0.9, rx=6, opacity=0.94)
    rect(sx, sy, 500 * k / 2, 4, fill=INK, rx=0)
    rect(sx + 500 * k / 2, sy, 500 * k / 2, 4, fill="#ffffff", stroke=INK, sw=0.8, rx=0)
    label(sx, sy - 5, "0", size=FS_SMALL - 2, anchor="middle")
    label(sx + 500 * k, sy - 5, "500 m", size=FS_SMALL - 2, anchor="middle")
    nx, ny = MX + MS - 18, MY + 26
    circle(nx, ny, 13, fill="#ffffff", stroke="#d6d0c2", sw=0.9, opacity=0.94)
    add(f'<path d="M{nx},{ny - 9} L{nx + 5},{ny + 5} L{nx},{ny + 2} L{nx - 5},{ny + 5} Z" fill="{INK}"/>')
    label(nx, ny - 15, "N", size=FS_SMALL - 2, weight="bold")
    # ODbL attribution for the OpenStreetMap basemap (lower left; the scale bar sits lower right).
    add(f'<text x="{MX + 6}" y="{MY + MS - 7}" font-family="{SANS}" font-size="{FS_SMALL - 2}" '
        f'text-anchor="start" fill="{MUTED}" stroke="#ffffff" stroke-width="3" '
        f'paint-order="stroke">© OpenStreetMap contributors</text>')

    # Legend under the map.
    ly = MY + MS + 22
    label(MX + 2, ly, "Target-building damage state", size=FS_SMALL, anchor="start", weight="bold")
    for i, (c, n) in enumerate(zip(DS_COLORS, DS_NAMES)):
        x = MX + 4 + i * 91
        circle(x + 6, ly + 19, 6, fill=c, stroke="#ffffff", sw=1)
        if i == 4:
            circle(x + 6, ly + 19, 9, stroke=c, sw=1.1)
        label(x + 19, ly + 17, f"DS{i}", size=FS_SMALL - 1, anchor="start", weight="bold")
        label(x + 19, ly + 31, n, size=FS_SMALL - 1.5, anchor="start", color=MUTED)

    ly2 = ly + 54
    x = MX + 4
    line(x, ly2, x + 24, ly2, color="#ffffff", sw=4)
    line(x, ly2, x + 24, ly2, color="#b9b3a6", sw=1.2)
    label(x + 30, ly2 + 4.5, "open road", size=FS_SMALL - 1, anchor="start")
    x += 104
    line(x, ly2, x + 24, ly2, color=BLOCK, sw=2.4)
    label(x + 30, ly2 + 4.5, f"blocked ({s['blocked0']} of {s['n_roads']})", size=FS_SMALL - 1, anchor="start")
    x += 170
    line(x, ly2, x + 24, ly2, color=CLEARED, sw=3.4, dash="4 2.5")
    label(x + 30, ly2 + 4.5, "clearing", size=FS_SMALL - 1, anchor="start")
    x += 88
    path(f"M{x},{ly2} L{x + 22},{ly2}", color=UNIT_COLORS["rescue"], sw=2, marker="arr_rescue")
    label(x + 28, ly2 + 4.5, "route", size=FS_SMALL - 1, anchor="start")

    ly3 = ly2 + 26
    x = MX + 4
    for t in ("drone", "search", "rescue", "medical", "clearance"):
        unit_badge(x + 6, ly3, t, r=6.6)
        label(x + 17, ly3 + 4.5, UNIT_NAMES[t].lower(), size=FS_SMALL - 1, anchor="start")
        x += 30 + len(UNIT_NAMES[t]) * 6.6
    path(f"M{x + 2},{ly3} L{x + 24},{ly3}", color=UNIT_COLORS["drone"], sw=2, dash="4 2.5",
         marker="arr_drone")
    label(x + 30, ly3 + 4.5, "flight", size=FS_SMALL - 1, anchor="start")


# ---------------------------------------------------------------------------
# Panel (b): heterogeneous units
# ---------------------------------------------------------------------------

def draw_panel_b(s):
    x0, y0, w, h = 496, 8, 496, 204
    panel("b", x0, y0, w, h, "Heterogeneous rescue units")
    cfg = s["cfg"]
    pool = cfg.resource_pool
    speed = {
        "drone": cfg.drone_moving_speed, "search": cfg.bot_moving_speed, "rescue": cfg.rescue_moving_speed,
        "medical": cfg.rescue_moving_speed * 1.05, "clearance": cfg.rescue_moving_speed * 0.85,
    }
    rows = [  # type, role line 1, role line 2, mobility, limit
        ("drone", "aerial scan", "partial detection", "air", "battery"),
        ("search", "ground search", "full detection", "road", "battery"),
        ("rescue", "extraction", "saves victims", "road", "fatigue"),
        ("medical", "triage", "slows decay", "road", "fatigue"),
        ("clearance", "road clearing", "reopens roads", "road", "fatigue"),
    ]
    label(x0 + w - 12, y0 + 23, "all units start at the base", size=FS_SMALL, anchor="end", color=MUTED)
    cw, gap = 88, 5
    cx0 = x0 + 12
    cy, ch = y0 + 36, 158
    for i, (t, r1, r2, mob, lim) in enumerate(rows):
        x = cx0 + i * (cw + gap)
        c = UNIT_COLORS[t]
        add(f'<rect x="{x}" y="{cy}" width="{cw}" height="{ch}" rx="8" fill="#ffffff" stroke="{tint(c, 0.35)}" '
            f'stroke-width="1.3" filter="url(#shadow)"/>')
        rect(x + 1, cy + 1, cw - 2, 40, fill=tint(c, 0.88), rx=7)
        unit_badge(x + cw / 2, cy + 21, t, r=13)
        label(x + cw / 2, cy + 58, UNIT_NAMES[t], weight="bold")
        label(x + cw / 2, cy + 76, r1, size=FS_SMALL, color=INK)
        label(x + cw / 2, cy + 91, r2, size=FS_SMALL - 1.5, color=MUTED)
        # mobility / limiting resource tags
        tag_c = UNIT_COLORS["drone"] if mob == "air" else SLATE
        rect(x + 3, cy + 100, 33, 17, fill=tint(tag_c, 0.86), rx=8.5)
        label(x + 19.5, cy + 112.5, mob, size=13.3, color=tag_c)
        lim_c = "#2B7A55" if lim == "battery" else "#8C4A1E"
        rect(x + 38, cy + 100, 47, 17, fill=tint(lim_c, 0.86), rx=8.5)
        label(x + 61.5, cy + 112.5, lim, size=13.3, color=lim_c)
        # speed bar
        bw = (cw - 14) * speed[t] / cfg.drone_moving_speed
        rect(x + 7, cy + 127, cw - 14, 6, fill="#eceef1", rx=3)
        rect(x + 7, cy + 127, max(bw, 6), 6, fill=c, rx=3)
        label(x + cw / 2, cy + 150, f"{speed[t]:g} m/step", size=FS_SMALL - 1.5, color=MUTED)


# ---------------------------------------------------------------------------
# Panel (c): survivor life cycle and deadlines
# ---------------------------------------------------------------------------

def draw_panel_c(s):
    x0, y0, w, h = 496, 220, 496, 206
    panel("c", x0, y0, w, h, "Survivor life cycle and deadlines")
    cfg = s["cfg"]

    # State chain
    ny = y0 + 98
    nodes = {"hidden": (x0 + 38, ny), "discovered": (x0 + 142, ny), "rescued": (x0 + 246, ny)}
    dead = (x0 + 142, y0 + 176)
    names = {"hidden": "hidden", "discovered": "discovered", "rescued": "rescued"}
    for key, (cx, cy) in nodes.items():
        c = SURV[key]
        circle(cx, cy, 19, fill=tint(c, 0.85), stroke=c, sw=1.5)
        person(cx, cy + 1, k=1.35, color=c)
        label(cx, cy + 34, names[key], size=FS_SMALL, weight="bold", color=c if key != "hidden" else SLATE)
    hx, hy = nodes["hidden"]
    text(hx + 9, hy - 6, "?", size=13, weight="bold", color="#ffffff")
    rxx, ryy = nodes["rescued"]
    circle(rxx + 13, ryy - 13, 6.5, fill=SURV["rescued"], stroke="#ffffff", sw=1.2)
    path(f"M{rxx + 10},{ryy - 13} L{rxx + 12.4},{ryy - 10.6} L{rxx + 16.2},{ryy - 15.4}", color="#ffffff", sw=1.5)
    # dead node
    c = SURV["dead"]
    circle(*dead, 15, fill=tint(c, 0.8), stroke=c, sw=1.4)
    path(f"M{dead[0] - 5},{dead[1] - 5} L{dead[0] + 5},{dead[1] + 5} M{dead[0] + 5},{dead[1] - 5} "
         f"L{dead[0] - 5},{dead[1] + 5}", color=c, sw=2.2)
    label(dead[0] + 22, dead[1] + 4.5, "dead (energy = 0)", size=FS_SMALL, anchor="start", weight="bold", color=c)

    # transitions
    dx = nodes["discovered"][0]
    mid1, mid2 = (hx + dx) / 2, (dx + rxx) / 2
    arrow(hx + 22, ny, dx - 23, ny)
    unit_badge(mid1 - 9, ny - 13, "drone", r=7)
    unit_badge(mid1 + 9, ny - 13, "search", r=7)
    label(mid1, ny + 17, "detect", size=FS_SMALL - 2, color=MUTED)
    arrow(dx + 22, ny, rxx - 23, ny)
    unit_badge(mid2, ny - 13, "rescue", r=7)
    label(mid2, ny + 17, "extract", size=FS_SMALL - 2, color=MUTED)
    # triage self-loop above "discovered"
    path(f"M{dx - 10},{ny - 22} C{dx - 24},{ny - 60} {dx + 24},{ny - 60} {dx + 11},{ny - 23}",
         color=SURV["triage"], sw=1.6, marker="arr_triage")
    unit_badge(dx, ny - 52, "medical", r=7)
    label(dx + 13, ny - 48, "triage", size=FS_SMALL - 2, anchor="start", color=SURV["triage"], weight="bold")
    # deaths
    path(f"M{hx},{ny + 22} C{hx + 4},{dead[1] - 2} {hx + 50},{dead[1]} {dead[0] - 19},{dead[1]}",
         color=c, sw=1.3, dash="3.5 2.5", marker="arr_dead")
    arrow(dx, ny + 42, dx, dead[1] - 18, color=c, sw=1.3, marker="arr_dead", dash="3.5 2.5")

    # Energy curves
    gx0, gy0, gw, gh = x0 + 316, y0 + 46, 164, 116
    steps_h = cfg.real_hours_per_step
    T = cfg.episode_real_hours
    X = lambda t_h: gx0 + gw * t_h / T  # noqa: E731
    Y = lambda e: gy0 + gh * (1 - e)  # noqa: E731
    rect(gx0, gy0, gw, gh, fill="#ffffff", stroke="#d8dbe0", sw=0.9, rx=0)
    for e in (0.25, 0.5, 0.75):
        line(gx0, Y(e), gx0 + gw, Y(e), color="#eef0f2", sw=0.8)
    for t_h in (24, 48):
        line(X(t_h), gy0, X(t_h), gy0 + gh, color="#eef0f2", sw=0.8)
    label(gx0 - 5, gy0 + 4, "1", size=FS_SMALL - 2, anchor="end", color=MUTED)
    label(gx0 - 5, gy0 + gh + 3, "0", size=FS_SMALL - 2, anchor="end", color=MUTED)
    for t_h in (0, 24, 48, 72):
        label(X(t_h), gy0 + gh + 14, f"{t_h}", size=FS_SMALL - 2, color=MUTED)
    label(gx0 + gw / 2, gy0 + gh + 29, "hours after quake", size=FS_SMALL - 1.5, color=MUTED)
    add(f'<text x="{gx0 - 16}" y="{gy0 + gh / 2}" font-family="{SANS}" font-size="{FS_SMALL - 1.5}" '
        f'fill="{MUTED}" text-anchor="middle" transform="rotate(-90 {gx0 - 16} {gy0 + gh / 2})">energy</text>')

    decay = {"severe": cfg.survivor_decay_severe, "moderate": cfg.survivor_decay_moderate,
             "mild": cfg.survivor_decay_mild}
    e0 = {"severe": 0.3, "moderate": 0.6, "mild": 0.9}
    for kind in ("mild", "moderate", "severe"):
        t_end = min(e0[kind] / decay[kind] * steps_h, T)
        e_end = max(e0[kind] - decay[kind] * t_end / steps_h, 0.0)
        line(X(0), Y(e0[kind]), X(t_end), Y(e_end), color=INJURY[kind], sw=2)
    # severe + triage at 3 h, still dying later
    t_tri = 3.0
    e_tri = e0["severe"] - decay["severe"] * t_tri / steps_h + 0.08
    t_die = t_tri + e_tri / (decay["severe"] * 0.35) * steps_h
    path(f"M{X(t_tri)},{Y(e_tri - 0.08)} L{X(t_tri)},{Y(e_tri)} L{X(t_die)},{Y(0)}",
         color=INJURY["severe"], sw=1.5, dash="4 2.5")
    circle(X(t_tri), Y(e_tri), 2.6, fill=SURV["triage"])
    # severe extracted at 4.5 h after triage: energy rises at rescue_rate per step
    t_r0 = 4.5
    e_r0 = e_tri - decay["severe"] * 0.35 * (t_r0 - t_tri) / steps_h
    t_r1 = t_r0 + (1 - e_r0) / cfg.rescue_rate * steps_h
    path(f"M{X(t_r0)},{Y(e_r0)} L{X(t_r1)},{Y(1.0)}", color=SURV["rescued"], sw=2)
    circle(X(t_r1), Y(1.0), 3.2, fill=SURV["rescued"], stroke="#ffffff", sw=0.8)
    for t_h, e in ((7.5, 0.0), (t_die, 0.0)):
        path(f"M{X(t_h) - 3},{Y(e) - 3} L{X(t_h) + 3},{Y(e) + 3} M{X(t_h) + 3},{Y(e) - 3} L{X(t_h) - 3},{Y(e) + 3}",
             color=SURV["dead"], sw=1.6)

    inj = s["injuries"]
    label(X(T) - 3, Y(0.85) - 5, f"mild ({inj['mild']})", size=FS_SMALL - 2, anchor="end",
          color=INJURY["mild"], weight="bold")
    label(X(T) - 3, Y(0.43), f"moderate ({inj['moderate']})", size=FS_SMALL - 2, anchor="end",
          color=INJURY["moderate"], weight="bold")
    label(X(10), Y(0.27), f"severe ({inj['severe']})", size=FS_SMALL - 2, anchor="start",
          color=INJURY["severe"], weight="bold")
    label(X(23), Y(0.05), "+ triage", size=FS_SMALL - 2, anchor="start", color=SURV["triage"])
    label(X(8), Y(0.95) + 4, "rescued", size=FS_SMALL - 2, anchor="start", color=SURV["rescued"],
          weight="bold")


# ---------------------------------------------------------------------------
# Panel (d): MDP interface
# ---------------------------------------------------------------------------

def draw_panel_d(s):
    x0, y0, w, h = 496, 434, 496, 198
    panel("d", x0, y0, w, h, "Gymnasium MDP interface")
    cfg = s["cfg"]
    label(x0 + w - 12, y0 + 23, f"Δt = 18 min · {cfg.max_time:.0f} steps = {cfg.episode_real_hours:.0f} h",
          size=FS_SMALL, anchor="end", color=MUTED)

    # Observation stack
    ox = x0 + 14
    label(ox, y0 + 47, "observation", size=FS_SMALL, anchor="start", weight="bold")
    math(ox + 82, y0 + 47, "*o*_{*t*}", size=FS_SMALL, anchor="start", color=MUTED)
    obs_rows = [("buildings", "B×18", "#CC79A7"), ("units", "U×17", "#0072B2"), ("roads", "R×10", BLOCK),
                ("distance", "(B+U)²", "#6A51A3"), ("global", "8 + 5", SLATE)]
    for i, (name, shape, c) in enumerate(obs_rows):
        yy = y0 + 55 + i * 18.5
        mini_tensor(ox, yy, 22, 13, c)
        label(ox + 28, yy + 10.5, name, size=FS_SMALL - 1, anchor="start")
        text(ox + 138, yy + 10.5, shape, size=FS_SMALL - 2, anchor="end", color=MUTED,
             family="Menlo, 'SF Mono', Consolas, monospace")

    # Policy
    px, py, pw, ph = x0 + 170, y0 + 56, 70, 56
    arrow(ox + 144, py + ph / 2, px - 4, py + ph / 2)
    add(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="#3b4a63" filter="url(#shadow)"/>')
    net_glyph(px + pw / 2, py + ph / 2, k=1.15)
    label(px + pw / 2, py + ph + 15, "dispatcher", size=FS_SMALL, weight="bold")
    math(px + pw / 2, py + ph + 31, "*π*_{*θ*}(*a*_{*t*} | *o*_{*t*})", size=FS_SMALL - 1)

    # Action mask grid
    mask, acts = s["mask"], s["actions"]
    cell = 4.85
    gx, gy = x0 + 298, y0 + 58
    gw, gh = mask.shape[1] * cell, mask.shape[0] * cell
    arrow(px + pw + 4, py + ph / 2, gx - 12, py + ph / 2)
    label(gx - 8, y0 + 47, "masked action", size=FS_SMALL, anchor="start", weight="bold")
    math(gx + gw + 2, y0 + 47, "*a*_{*t*} ∈ {0,…,*B*}^{*U*}", size=FS_SMALL - 1, anchor="end", color=MUTED)
    for u in range(mask.shape[0]):
        ut = s["units"][u].type
        circle(gx - 6, gy + u * cell + cell / 2 - 0.3, 1.9, fill=UNIT_COLORS[ut])
        for a in range(mask.shape[1]):
            if a == acts[u] and (a > 0 or not mask[u, 1:].any()):
                fill = "#E69F00"
            elif mask[u, a]:
                fill = tint(UNIT_COLORS[ut], 0.4) if a > 0 else "#b8bec8"
            else:
                fill = "#e6e8ec"
            add(f'<rect x="{gx + a * cell:.2f}" y="{gy + u * cell:.2f}" width="{cell - 0.7:.2f}" '
                f'height="{cell - 0.7:.2f}" fill="{fill}"/>')
    label(gx + cell / 2, gy + gh + 12, "no-op", size=FS_SMALL - 2, color=MUTED)
    math(gx + cell * 20, gy + gh + 12, "*B* target buildings", size=FS_SMALL - 2, color=MUTED)
    lx, ly = gx - 2, gy + gh + 29
    for fill, name in ((tint(UNIT_COLORS["rescue"], 0.4), "legal"), ("#e6e8ec", "masked"),
                       ("#E69F00", "chosen")):
        rect(lx, ly - 8.5, 9, 9, fill=fill, rx=1)
        label(lx + 13, ly, name, size=FS_SMALL - 2, anchor="start", color=MUTED)
        lx += 22 + len(name) * 7.4

    # Transition and reward
    ry = y0 + 172
    rect(x0 + 14, ry - 14, 468, 25, fill="#ffffff", stroke="#cfd8d3", sw=0.9, rx=12.5)
    math(x0 + w / 2, ry + 3.5, f"env.step(*a*_{{*t*}})  →  *o*_{{*t*+1}},   *r*_{{*t*}} = "
         f"{cfg.reward_per_rescue:.0f}·Δrescued − {abs(cfg.reward_per_death):.0f}·Δdead  (+ terminal bonus)",
         size=FS_SMALL - 1)


# ---------------------------------------------------------------------------

def build_svg(s) -> str:
    els.clear()
    h_cm = WIDTH_CM * H / W
    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH_CM}cm" height="{h_cm:.3f}cm" '
        f'viewBox="0 0 {W} {H}">')
    defs()
    rect(0, 0, W, H, fill="#ffffff", rx=0)
    draw_panel_a(s)
    draw_panel_b(s)
    draw_panel_c(s)
    draw_panel_d(s)
    add("</svg>")
    return "\n".join(vector_shadows(els))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        SNAP_STEP = int(sys.argv[1])
        STEM = f"{STEM}_t{SNAP_STEP}"
    render(build_svg(snapshot()), stem=STEM, w=W, h=H)
    print(f"wrote paper/figures/{STEM}.{{svg,png,pdf}}")
