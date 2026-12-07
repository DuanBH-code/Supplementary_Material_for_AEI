"""Render the final Elsevier AEI Graphical Abstract (5:2 landscape, 600 dpi).

Layout (adopted final version, 2026-12-07):
- Panel a: 'Multi-agent policy design'
  'Six AI agents design policies for urban earthquake rescue'
- Panel b: 'Autonomous discovery in 60 rounds'
  '60 autonomous research rounds with zero human edits'
- Panel c: 'Millisecond urban rescue dispatch'
  'Rescue policy performance and hybrid dispatch latency'
  Upper: 5 rescue unit types x damaged buildings attention-skip scoring + Hungarian matching
  Lower: Two-column horizontal narrative cards (+3.6 pp unseen test gain, 10/10 cross-scale
  conditions won, 1.3-2.8 ms median step latency with zero online LLM calls at run time)

Outputs (under <ROOT>/figures, and <ROOT>/submission when present):
- figures/Graphical_Abstract.svg         (vector SVG, 16.0 cm x 6.4 cm, 5:2)
- figures/Graphical_Abstract.pptx        (editable native PowerPoint shapes)
- figures/Graphical_Abstract.png         (3075 x 1230 px, 600 dpi, sRGB)
- submission/Graphical_Abstract.tif      (3075 x 1230 px, 600 dpi, LZW sRGB)
- submission/Graphical_Abstract.png      (3075 x 1230 px, 600 dpi, sRGB)
"""
from __future__ import annotations

import csv
import json
import lzma
import math
import shutil
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
sys.path.insert(0, str(HERE))

from PIL import Image, ImageCms  # noqa: E402
import render_trial_0029_figure1 as f12  # noqa: E402
import svg_to_pptx as s2p  # noqa: E402

W, H = 1200, 480
OUT_W, OUT_H, DPI = 3075, 1230, 600
SANS = "Arial, Helvetica, sans-serif"

INK = "#1A2530"
SUB_INK = "#374756"
MUTED = "#5B6B79"
LINE_SOFT = "#DDE4EC"
CARD_BORDER = "#D5DFE8"
AXIS = "#475569"
PLOT_BG = "#F6F8FB"

BLUE = "#0B649C"
TEAL = "#0D7A5F"
AMBER = "#C67D0A"
TERRACOTTA = "#B8501E"
OCHRE = "#946610"
VIOLET = "#5D498C"
PLUM = "#9B567C"


def load_verified_data() -> dict:
    trials = json.loads((DATA / "paper_data/all_trials.json").read_text())
    lineage = json.loads((DATA / "paper_data/winning_lineage.json").read_text())
    failed = json.loads((DATA / "paper_data/failed_rounds.json").read_text())
    paired = json.loads((DATA / "paper_data/paired_episode_results.json").read_text())

    t29_eps = [e for e in paired if e["trial_id"] == "trial_0029"]
    dev_h0 = 100.0 * statistics.mean(e["heuristic_rescue_ratio"] for e in t29_eps)

    held = json.loads((DATA / "ablation_analysis/inference_phase.json").read_text())
    unseen_pol = 100.0 * float(held["means"]["original"]["rescue_ratio"])
    unseen_h0 = 100.0 * float(held["means"]["heuristic"]["rescue_ratio"])

    with (DATA / "ablation_analysis/training_paired_effects.csv").open(newline="") as f:
        effects = {(r["variant"], r["reference"]): r for r in csv.DictReader(f)}
    skip_pp = float(effects[("A1", "A0")]["mean_delta_pp"])

    with (DATA / "generalization/per_condition.csv").open(newline="") as f:
        conds = list(csv.DictReader(f))
    h0_10 = statistics.mean(float(r["h0_pct"]) for r in conds)
    h1_10 = statistics.mean(float(r["h1_pct"]) for r in conds)
    hyb_10 = statistics.mean(float(r["fusion_pct"]) for r in conds)
    wins_10 = sum(float(r["gain_h0_pp"]) > 0 and float(r["gain_h1_pp"]) > 0 for r in conds)

    xz_base = ROOT / "Supplementary material/paper_training_data/reproduction/generalization_fusion_multiseed_v1/runs"
    ws_base = ROOT.parent / "generalization_fusion_multiseed_v1/runs"
    delays = defaultdict(list)
    if xz_base.exists():
        for path in sorted(xz_base.glob("seed_*/test/FUSION/*.json.xz")):
            with lzma.open(path, "rt") as handle:
                rec = json.load(handle)
            cell = path.name.split(".")[0]
            for ep in rec["episodes"]:
                delays[cell].append(ep["inference_ms_p50"])
        lat_vals = [statistics.mean(v) for v in delays.values()]
        lat_lo, lat_hi = min(lat_vals), max(lat_vals)
    elif ws_base.exists():
        for path in sorted(ws_base.glob("seed_*/test/FUSION/*.json")):
            rec = json.loads(path.read_text())
            cell = path.name.split(".")[0]
            for ep in rec["episodes"]:
                delays[cell].append(ep["inference_ms_p50"])
        lat_vals = [statistics.mean(v) for v in delays.values()]
        lat_lo, lat_hi = min(lat_vals), max(lat_vals)
    else:
        lat_lo, lat_hi = 1.28, 2.77

    return {
        "trials": trials,
        "lineage": lineage,
        "failed": failed,
        "dev_h0": dev_h0,
        "start_pct": 100.0 * lineage[0]["mean_rescue_ratio"],
        "best_pct": 100.0 * lineage[-1]["mean_rescue_ratio"],
        "unseen_pol": unseen_pol,
        "unseen_h0": unseen_h0,
        "unseen_gain": unseen_pol - unseen_h0,
        "skip_pp": skip_pp,
        "h0_10": h0_10,
        "h1_10": h1_10,
        "hyb_10": hyb_10,
        "wins_10": wins_10,
        "lat_lo": lat_lo,
        "lat_hi": lat_hi,
    }


def build_svg() -> str:
    d = load_verified_data()
    el: list[str] = []
    add = el.append

    def rect(x, y, w, h, fill="none", stroke="none", sw=1.0, rx=0, dash=None, op=1.0):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        fa = f' fill-opacity="{op:.2f}"' if op < 0.999 else ""
        add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx:.2f}" '
            f'fill="{fill}"{fa} stroke="{stroke}" stroke-width="{sw:.2f}"{ds}/>')

    def circle(cx, cy, r, fill="none", stroke="none", sw=1.0, dash=None, op=1.0):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        fa = f' fill-opacity="{op:.2f}"' if op < 0.999 else ""
        add(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{r:.2f}" fill="{fill}"{fa} '
            f'stroke="{stroke}" stroke-width="{sw:.2f}"{ds}/>')

    def line(x1, y1, x2, y2, color=AXIS, sw=1.2, dash=None, marker=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{marker})"' if marker else ""
        add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
            f'stroke="{color}" stroke-width="{sw:.2f}" stroke-linecap="round"{ds}{mk}/>')

    def poly(pts, fill="none", stroke="none", sw=1.0):
        ps = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        add(f'<polygon points="{ps}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw:.2f}" stroke-linejoin="round"/>')

    def path(d_str, fill="none", stroke="none", sw=1.4, dash=None, marker=None):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        mk = f' marker-end="url(#{marker})"' if marker else ""
        add(f'<path d="{d_str}" fill="{fill}" stroke="{stroke}" stroke-width="{sw:.2f}" '
            f'stroke-linecap="round" stroke-linejoin="round"{ds}{mk}/>')

    def text(x, y, s, size=14.5, color=INK, bold=False, italic=False, anchor="start"):
        fw = "bold" if bold else "normal"
        fs = ' font-style="italic"' if italic else ""
        add(f'<text x="{x:.2f}" y="{y:.2f}" font-family="{SANS}" font-size="{size:.2f}" '
            f'font-weight="{fw}"{fs} fill="{color}" text-anchor="{anchor}">{escape(s)}</text>')

    def star5(cx, cy, r_out, fill=BLUE, stroke="#FFFFFF", sw=1.2):
        r_in = r_out * 0.40
        pts = []
        for k in range(10):
            ang = math.radians(-90 + k * 36)
            rr = r_out if k % 2 == 0 else r_in
            pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
        poly(pts, fill=fill, stroke=stroke, sw=sw)

    def role_glyph(kind: str, cx: float, cy: float, col="#FFFFFF"):
        if kind == "doc":
            rect(cx - 6.2, cy - 7.8, 12.4, 15.6, stroke=col, sw=1.6, rx=1.5)
            for dy in (-3.2, 0.6, 4.4):
                line(cx - 3.3, cy + dy, cx + 3.3, cy + dy, color=col, sw=1.4)
        elif kind == "compass":
            circle(cx, cy, 8.0, stroke=col, sw=1.6)
            poly([(cx + 3.6, cy - 3.6), (cx + 1.1, cy + 1.4), (cx - 3.6, cy + 3.6), (cx - 1.1, cy - 1.4)],
                 fill=col)
        elif kind == "code":
            path(f"M{cx - 3.4},{cy - 4.8} L{cx - 7.8},{cy} L{cx - 3.4},{cy + 4.8}", stroke=col, sw=1.7)
            path(f"M{cx + 3.4},{cy - 4.8} L{cx + 7.8},{cy} L{cx + 3.4},{cy + 4.8}", stroke=col, sw=1.7)
            line(cx + 1.5, cy - 6.0, cx - 1.5, cy + 6.0, color=col, sw=1.5)
        elif kind == "shield":
            path(f"M{cx},{cy - 8.0} L{cx + 6.8},{cy - 5.0} L{cx + 6.0},{cy + 1.4} "
                 f"Q{cx + 4.2},{cy + 6.2} {cx},{cy + 8.2} Q{cx - 4.2},{cy + 6.2} {cx - 6.0},{cy + 1.4} "
                 f"L{cx - 6.8},{cy - 5.0} Z", stroke=col, sw=1.6)
            path(f"M{cx - 3.0},{cy + 0.3} L{cx - 0.7},{cy + 2.7} L{cx + 3.4},{cy - 2.1}", stroke=col, sw=1.6)
        elif kind == "bars":
            line(cx - 7.2, cy + 6.2, cx + 7.2, cy + 6.2, color=col, sw=1.5)
            rect(cx - 6.0, cy + 0.4, 2.9, 5.8, fill=col)
            rect(cx - 1.45, cy - 5.2, 2.9, 11.4, fill=col)
            rect(cx + 3.1, cy - 2.4, 2.9, 8.6, fill=col)
        elif kind == "layers":
            circle(cx - 5.4, cy, 2.2, fill=col)
            circle(cx + 1.4, cy - 4.8, 2.2, fill=col)
            circle(cx + 1.4, cy + 4.8, 2.2, fill=col)
            circle(cx + 6.6, cy - 1.4, 2.2, fill=col)
            line(cx - 3.4, cy - 0.8, cx - 0.4, cy - 4.0, color=col, sw=1.4)
            line(cx - 3.4, cy + 0.8, cx - 0.4, cy + 4.0, color=col, sw=1.4)
            line(cx + 3.4, cy - 4.0, cx + 5.0, cy - 2.2, color=col, sw=1.4)
        elif kind == "sim":
            rect(cx - 5.2, cy - 5.2, 10.4, 10.4, stroke=AXIS, sw=1.5, rx=1.5)
            for d_p in (-2.8, 2.8):
                line(cx + d_p, cy - 8.2, cx + d_p, cy - 5.2, color=AXIS, sw=1.3)
                line(cx + d_p, cy + 5.2, cx + d_p, cy + 8.2, color=AXIS, sw=1.3)
                line(cx - 8.2, cy + d_p, cx - 5.2, cy + d_p, color=AXIS, sw=1.3)
                line(cx + 5.2, cy + d_p, cx + 8.2, cy + d_p, color=AXIS, sw=1.3)
        elif kind == "hash":
            circle(cx, cy, 3.0, stroke=AXIS, sw=1.5)
            line(cx, cy - 7.8, cx, cy - 3.0, color=AXIS, sw=1.5)
            line(cx, cy + 3.0, cx, cy + 7.8, color=AXIS, sw=1.5)

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="16.0cm" height="6.4cm" viewBox="0 0 {W} {H}">')
    add("<defs>")
    for mid, col, sz in (
        ("m_arc", "#8A97A6", 5.5),
        ("m_blue", BLUE, 6.6),
        ("m_teal", TEAL, 6.2),
        ("m_ink", SUB_INK, 5.4),
        ("m_flow", "#64748B", 6.5),
    ):
        add(f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.4" refY="5" '
            f'markerWidth="{sz}" markerHeight="{sz}" orient="auto-start-reverse" markerUnits="userSpaceOnUse">'
            f'<path d="M0,1.2 L9.4,5 L0,8.8 Z" fill="{col}"/></marker>')
    add("</defs>")

    rect(0, 0, W, H, fill="#FFFFFF")

    headers = [
        (26, 384, "a", "Multi-agent policy design",
         "Six AI agents design policies for urban earthquake rescue"),
        (416, 790, "b", "Autonomous discovery in 60 rounds",
         "60 autonomous research rounds with zero human edits"),
        (822, 1174, "c", "Millisecond urban rescue dispatch",
         "Rescue policy performance and hybrid dispatch latency"),
    ]
    for x0, x1, tag, h_main, h_sub in headers:
        text(x0, 35, tag, size=20.5, color=INK, bold=True)
        text(x0 + 20, 35, h_main, size=17.8, color=INK, bold=True)
        text(x0, 54.5, h_sub, size=13.2, color=MUTED)
        line(x0, 67.5, x1, 67.5, color=LINE_SOFT, sw=1.3)

    for x_div in (402.0, 806.0):
        line(x_div, 80, x_div, 224, color=LINE_SOFT, sw=1.2)
        line(x_div, 264, x_div, 456, color=LINE_SOFT, sw=1.2)
        line(x_div - 8, 244, x_div + 9, 244, color="#64748B", sw=1.7, marker="m_flow")

    # =========================================================================
    # ZONE a: 8-Stage Autonomous Research Loop + 72-h Urban Quake Core
    # =========================================================================
    acx, acy = 189.0, 245.0
    r_core = 52.0
    r_ring = 96.0

    circle(acx, acy, r_core, fill="#EFECE4", stroke="#C6BFB3", sw=1.5)
    path(f"M{acx - 41},{acy - 15} L{acx + 41},{acy - 3}", stroke="#FFFFFF", sw=5.4)
    path(f"M{acx - 39},{acy + 15} L{acx + 41},{acy + 26}", stroke="#FFFFFF", sw=5.0)
    path(f"M{acx - 15},{acy - 44} L{acx - 26},{acy + 39}", stroke="#FFFFFF", sw=5.4)
    path(f"M{acx + 16},{acy - 44} L{acx + 7},{acy + 41}", stroke="#FFFFFF", sw=5.0)
    line(acx - 20, acy - 13, acx - 6, acy - 11, color="#475569", sw=3.8)
    line(acx + 11, acy + 5, acx + 9, acy + 17, color="#475569", sw=3.8)

    core_bldgs = [
        (acx - 34, acy - 31, 11, 10, "#E9C46A"),
        (acx - 6, acy - 30, 13, 11, "#E76F51"),
        (acx + 22, acy - 25, 11, 11, "#B91C1C"),
        (acx - 35, acy - 4, 12, 12, "#B91C1C"),
        (acx - 8, acy - 2, 14, 12, "#7F1D1D"),
        (acx + 20, acy + 2, 12, 11, "#F4A261"),
        (acx - 11, acy + 21, 12, 10, "#E9C46A"),
    ]
    for bx, by, bw, bh, bcol in core_bldgs:
        rect(bx, by, bw, bh, fill=bcol, stroke="#FFFFFF", sw=0.9, rx=1.2)

    circle(acx + 4, acy - 5, 19.5, fill="#DC2626", op=0.12)
    circle(acx + 4, acy - 5, 19.5, stroke="#DC2626", sw=1.1, dash="3 2.5")
    star5(acx + 4, acy - 5, 7.0, fill="#B91C1C", stroke="#FFFFFF", sw=0.9)

    rect(acx - 47, acy + 29, 94, 19.5, fill="#FFFFFF", stroke="#BDB5A6", sw=1.1, rx=3)
    text(acx, acy + 43.0, "72-h Quake Sim", size=12.0, color=INK, bold=True, anchor="middle")

    stage_angles = [-90, -45, 0, 45, 90, 135, 180, 225]
    for a_deg in stage_angles:
        s_rad = math.radians(a_deg + 16.5)
        e_rad = math.radians(a_deg + 29.0)
        m_rad = math.radians(a_deg + 22.8)
        x1, y1 = acx + r_ring * math.cos(s_rad), acy + r_ring * math.sin(s_rad)
        xm, ym = acx + r_ring * 1.015 * math.cos(m_rad), acy + r_ring * 1.015 * math.sin(m_rad)
        x2, y2 = acx + r_ring * math.cos(e_rad), acy + r_ring * math.sin(e_rad)
        path(f"M{x1:.2f},{y1:.2f} Q{xm:.2f},{ym:.2f} {x2:.2f},{y2:.2f}",
             stroke="#8A97A6", sw=1.6, marker="m_arc")

    ring_nodes = [
        (-90, "agent", OCHRE, "doc", "Summariser", "policy state", "middle", 0, -38),
        (-45, "agent", BLUE, "compass", "Planner", "hypothesis", "start", 25, -4),
        (0, "agent", TERRACOTTA, "code", "Code editor", "edits policy", "start", 25, -4),
        (45, "agent", VIOLET, "shield", "Checker", "verifies code", "start", 25, 2),
        (90, "gate", "#FFFFFF", "sim", "Train & test", "", "middle", 0, 35),
        (135, "agent", TEAL, "bars", "Interpreter", "diagnostics", "end", -25, 2),
        (180, "gate", "#FFFFFF", "hash", "Record", "", "end", -23, 5),
        (225, "agent", PLUM, "layers", "Curator", "DAG memory", "end", -25, -4),
    ]
    for deg, ntype, ncol, gkind, title_s, sub_s, anch, lx_off, ly_off in ring_nodes:
        rad = math.radians(deg)
        nx = acx + r_ring * math.cos(rad)
        ny = acy + r_ring * math.sin(rad)
        if ntype == "agent":
            circle(nx, ny, 20.5, fill=ncol, stroke="#FFFFFF", sw=1.8)
            role_glyph(gkind, nx, ny, "#FFFFFF")
        else:
            rect(nx - 15.0, ny - 15.0, 30.0, 30.0, fill="#FFFFFF", stroke=AXIS, sw=1.5, rx=4, dash="4 3")
            role_glyph(gkind, nx, ny, AXIS)

        tx_n = nx + lx_off
        ty_n = ny + ly_off
        text(tx_n, ty_n, title_s, size=13.8, color=INK, bold=True, anchor=anch)
        if sub_s:
            text(tx_n, ty_n + 15.5, sub_s, size=12.4, color=MUTED, anchor=anch)

    line(26, 430.0, 384, 430.0, color=LINE_SOFT, sw=1.1)
    circle(84, 448.5, 4.8, fill=BLUE)
    text(95, 453.0, "6 LLM agents", size=12.8, color=SUB_INK)
    rect(196, 443.5, 9.6, 9.6, fill="#FFFFFF", stroke=AXIS, sw=1.3, rx=2, dash="3 2")
    text(212, 453.0, "2 deterministic gates", size=12.8, color=SUB_INK)

    # =========================================================================
    # ZONE b: Grounded 60-Round Discovery Curve
    # =========================================================================
    px0, px1 = 472.0, 778.0
    py_top, py_bot = 104.0, 330.0

    def x_rnd(r_num: float) -> float:
        return px0 + (r_num / 60.0) * (px1 - px0)

    def y_rate(pct: float) -> float:
        return py_bot - ((pct - 26.5) / (52.0 - 26.5)) * (py_bot - py_top)

    rect(px0, py_top, px1 - px0, py_bot - py_top, fill=PLOT_BG, stroke="#E2E8F0", sw=0.9)

    for yv in (30, 40, 50):
        yy = y_rate(yv)
        line(px0, yy, px1, yy, color="#E4EAF1", sw=1.0)
        line(px0 - 4.0, yy, px0, yy, color=AXIS, sw=1.1)
        text(px0 - 7.5, yy + 4.5, str(yv), size=13.2, color=SUB_INK, anchor="end")

    yh_dev = y_rate(d["dev_h0"])
    line(px0, yh_dev, px1, yh_dev, color=AMBER, sw=1.8, dash="6 4")
    line(px0 - 4.0, yh_dev, px0, yh_dev, color=AMBER, sw=1.2)
    text(px0 - 7.5, yh_dev + 4.5, f"{d['dev_h0']:.1f}", size=12.8, color=AMBER, bold=True, anchor="end")

    add(f'<text x="430" y="{(py_top + py_bot) / 2:.1f}" font-family="{SANS}" font-size="13.8" '
        f'fill="{SUB_INK}" text-anchor="middle" transform="rotate(-90 430 {(py_top + py_bot) / 2:.1f})">'
        f'Rescue rate (%)</text>')

    lin_ids = {t["trial_id"] for t in d["lineage"]}
    for tr in d["trials"]:
        if tr["trial_id"] in lin_ids:
            continue
        raw_pct = 100.0 * float(tr["mean_rescue_ratio"])
        cx_tr = x_rnd(float(tr["round"]))
        if raw_pct < 26.5:
            cy_off = py_bot - 4.4
            poly([(cx_tr - 3.9, cy_off - 3.2), (cx_tr + 3.9, cy_off - 3.2), (cx_tr, cy_off + 3.5)],
                 fill="#8C9BA8")
        else:
            circle(cx_tr, y_rate(raw_pct), 3.4, fill="#A5B3C0")

    lin_pts = [(x_rnd(float(t["round"])), y_rate(100.0 * float(t["mean_rescue_ratio"])))
               for t in d["lineage"]]
    lin_cmd = "M " + " L ".join(f"{x:.2f},{y:.2f}" for x, y in lin_pts)
    path(lin_cmd, stroke=BLUE, sw=2.8)
    for lx_p, ly_p in lin_pts[:-1]:
        circle(lx_p, ly_p, 3.7, fill=BLUE, stroke="#FFFFFF", sw=1.2)

    bx_best, by_best = lin_pts[-1]
    star5(bx_best, by_best, 11.2, fill=BLUE, stroke="#FFFFFF", sw=1.2)
    text(bx_best, by_best - 14.5, f"{d['best_pct']:.1f}%", size=15.2, color=BLUE, bold=True, anchor="middle")
    text(px0 + 8.0, lin_pts[0][1] + 17.5, f"{d['start_pct']:.1f}%", size=13.5, color=SUB_INK)

    r12_x, r12_y = lin_pts[5]
    line(r12_x + 2.5, r12_y + 4.5, r12_x + 18.0, r12_y + 36.0, color=BLUE, sw=1.3)
    text(r12_x + 21.0, r12_y + 42.0, "Attention skip discovered", size=13.2, color=INK, bold=True)
    text(r12_x + 21.0, r12_y + 58.5, f"+{d['skip_pp']:.1f} pp in 10-seed ablation", size=12.8, color=BLUE, bold=True)

    lg_x, lg_y = 638.0, 276.0
    line(lg_x, lg_y, lg_x + 20, lg_y, color=BLUE, sw=2.5)
    circle(lg_x + 10, lg_y, 3.5, fill=BLUE, stroke="#FFFFFF", sw=1.0)
    text(lg_x + 26, lg_y + 4.5, "winning lineage", size=12.6, color=SUB_INK)

    circle(lg_x + 10, lg_y + 19, 3.3, fill="#A5B3C0")
    text(lg_x + 26, lg_y + 23.5, "other candidates", size=12.6, color=MUTED)

    line(lg_x, lg_y + 38, lg_x + 20, lg_y + 38, color=AMBER, sw=1.8, dash="5 3")
    text(lg_x + 26, lg_y + 42.5, "expert heuristic", size=12.6, color=MUTED)

    line(px0, py_top, px0, py_bot, color=AXIS, sw=1.3)
    y_rug = 347.0
    text(px0 - 7.5, y_rug + 4.2, "rejected", size=12.2, color=TERRACOTTA, anchor="end")
    line(px0, y_rug, px1, y_rug, color="#E8C5B0", sw=1.0, dash="2 2.5")
    for fr in d["failed"]:
        fx = x_rnd(float(fr["round_num"]))
        line(fx, y_rug - 5.0, fx, y_rug + 5.0, color=TERRACOTTA, sw=1.8)

    y_xaxis = 363.0
    line(px0, y_xaxis, px1, y_xaxis, color=AXIS, sw=1.3)
    for xv in (0, 20, 40, 60):
        xx = x_rnd(xv)
        line(xx, y_xaxis, xx, y_xaxis + 4.2, color=AXIS, sw=1.2)
        text(xx, y_xaxis + 18.0, str(xv), size=13.2, color=SUB_INK, anchor="middle")
    text((px0 + px1) / 2, 401.0, "Autonomous research round", size=13.8, color=SUB_INK, anchor="middle")

    line(416, 430.0, 790, 430.0, color=LINE_SOFT, sw=1.1)
    text(603.0, 453.0, "50 verified policies · 11 rejected by contract & eval gates",
         size=12.8, color=SUB_INK, anchor="middle")

    # =========================================================================
    # ZONE c: Dispatch Mechanism (Top) + Two-Column Horizontal Cards (Bottom)
    # =========================================================================
    mx0, my0 = 904.0, 114.0
    cw_c, ch_c = 14.6, 12.2

    text(mx0 + 43.8, 91.5, "Damaged buildings", size=12.8, color=SUB_INK, bold=True, anchor="middle")
    bldg_palette = ["#B91C1C", "#F4A261", "#7F1D1D", "#E76F51", "#DC2626", "#E9C46A"]
    for c_i, bcol in enumerate(bldg_palette):
        rect(mx0 + c_i * cw_c + 2.2, 98.5, 10.2, 10.2, fill=bcol, stroke="#FFFFFF", sw=0.8, rx=1.2)

    teams = [
        ("Drone", BLUE),
        ("Search", VIOLET),
        ("Rescue", TEAL),
        ("Medical", PLUM),
        ("Clear", OCHRE),
    ]
    attn_grid = [
        [0.18, 0.35, 0.15, 0.88, 0.25, 0.10],
        [0.12, 0.42, 0.85, 0.22, 0.36, 0.20],
        [0.90, 0.28, 0.30, 0.14, 0.40, 0.22],
        [0.32, 0.82, 0.18, 0.26, 0.15, 0.38],
        [0.24, 0.20, 0.25, 0.12, 0.86, 0.32],
    ]
    blue_shades = ["#EDF4FA", "#CBE0F0", "#8BBCE0", "#1A7BB9"]
    for r_i, ((tname, tcol), rvals) in enumerate(zip(teams, attn_grid)):
        ry_c = my0 + r_i * ch_c
        text(mx0 - 17.0, ry_c + 9.8, tname, size=11.8, color=SUB_INK, anchor="end")
        circle(mx0 - 8.0, ry_c + 6.1, 3.7, fill=tcol)
        for c_i, v_a in enumerate(rvals):
            s_idx = 3 if v_a > 0.75 else (2 if v_a > 0.33 else (1 if v_a > 0.19 else 0))
            rect(mx0 + c_i * cw_c, ry_c, cw_c, ch_c, fill=blue_shades[s_idx], stroke="#FFFFFF", sw=0.9)

    rect(mx0, my0, 6 * cw_c, 5 * ch_c, fill="none", stroke="#2B4C6F", sw=1.3)

    ax1, ax2, ay_m = mx0 + 6 * cw_c + 10.0, 1094.0, my0 + 30.5
    line(ax1, ay_m, ax2, ay_m, color=BLUE, sw=2.3, marker="m_blue")
    text((ax1 + ax2) / 2, ay_m - 8.5, "to logits", size=12.8, color=BLUE, bold=True, anchor="middle")
    text((ax1 + ax2) / 2, ay_m + 16.5, "+αA skip", size=12.0, color=MUTED, italic=True, anchor="middle")

    dx_u, dx_b = 1108.0, 1154.0
    text((dx_u + dx_b) / 2, 91.5, "Dispatch", size=12.8, color=SUB_INK, bold=True, anchor="middle")
    disp_targets = ["#E76F51", "#7F1D1D", "#B91C1C", "#F4A261", "#DC2626"]
    for r_i, ((_, tcol), tb_col) in enumerate(zip(teams, disp_targets)):
        uy_d = my0 + 6.1 + r_i * ch_c
        circle(dx_u, uy_d, 3.9, fill=tcol)
        rect(dx_b - 4.5, uy_d - 4.5, 9.0, 9.0, fill=tb_col, stroke="#475569", sw=0.8, rx=1.2)
    for r_src, r_dst in ((0, 1), (1, 0), (2, 2), (3, 3), (4, 4)):
        y_s = my0 + 6.1 + r_src * ch_c
        y_t = my0 + 6.1 + r_dst * ch_c
        line(dx_u + 5.8, y_s, dx_b - 6.8, y_t, color=SUB_INK, sw=1.2, marker="m_ink")

    text(998.0, 194.5, "Direct attention-skip scoring + Hungarian matching",
         size=12.3, color=MUTED, anchor="middle")

    cards = [
        (
            f"+{d['unseen_gain']:.1f} pp",
            TEAL,
            "#F1F8F5",
            "#D7EBE3",
            "100 unseen tests",
            "Rescue rate vs expert heuristic",
            f"{d['unseen_pol']:.2f}% policy vs {d['unseen_h0']:.2f}% baseline",
        ),
        (
            f"{d['wins_10']} / 10",
            BLUE,
            "#F1F6FB",
            "#D6E5F3",
            "1,000 scenarios",
            "Conditions won, up to 2× scale",
            f"Hybrid {d['hyb_10']:.1f}% vs heuristics ≤{d['h1_10']:.1f}%",
        ),
        (
            f"{d['lat_lo']:.1f}–{d['lat_hi']:.1f} ms",
            INK,
            "#F5F7FA",
            "#DCE3EC",
            "median / step",
            "Real-time local step dispatch",
            "Zero online LLM calls at run time",
        ),
    ]
    cx_card, cw_card = 826.0, 348.0
    card_h, card_gap = 76.0, 9.5
    y_start = 209.0
    bay_x, bay_w = cx_card + 6.5, 121.0
    bay_cx = bay_x + bay_w / 2.0
    tx_right = bay_x + bay_w + 12.5
    for idx_c, (headline_val, h_col, bay_fill, bay_stroke, scope_s, line1, line2) in enumerate(cards):
        cy0 = y_start + idx_c * (card_h + card_gap)
        rect(cx_card, cy0, cw_card, card_h, fill="#FFFFFF", stroke=CARD_BORDER, sw=1.2, rx=7.0)
        rect(bay_x, cy0 + 6.5, bay_w, card_h - 13.0, fill=bay_fill, stroke=bay_stroke, sw=1.0, rx=5.0)
        h_sz = 19.0 if "ms" in headline_val else 21.2
        text(bay_cx, cy0 + 34.5, headline_val, size=h_sz, color=h_col, bold=True, anchor="middle")
        text(bay_cx, cy0 + 54.0, scope_s, size=11.5, color=MUTED, anchor="middle")
        text(tx_right, cy0 + 32.5, line1, size=13.2, color=INK, bold=True)
        text(tx_right, cy0 + 53.5, line2, size=12.4, color=SUB_INK)

    add("</svg>")
    return "\n".join(el)


def main() -> None:
    svg = build_svg()
    fig_dir = ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    out_svg = fig_dir / "Graphical_Abstract.svg"
    out_pptx = fig_dir / "Graphical_Abstract.pptx"
    out_png = fig_dir / "Graphical_Abstract.png"

    out_svg.write_text(svg, encoding="utf-8")
    n_objs = s2p.convert_svg(svg, out_pptx, 16.0, "Urban earthquake rescue policy discovery")

    with tempfile.TemporaryDirectory() as tmpdir:
        scratch = Path(tmpdir)
        html_path = scratch / "ga.html"
        html_path.write_text(
            "<!doctype html><html><head><meta charset='utf-8'>"
            "<style>html,body{margin:0;padding:0;background:#fff}"
            f"svg{{display:block;width:{W}px;height:{H}px}}</style></head>"
            f"<body>{svg}</body></html>",
            encoding="utf-8",
        )
        raw_png = scratch / "raw.png"
        f12._run_chrome(
            [
                f12.CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--no-first-run", "--no-default-browser-check",
                f"--user-data-dir={scratch / 'chrome_profile'}",
                f"--window-size={W},{H}",
                f"--force-device-scale-factor={OUT_W / W:.6f}",
                f"--screenshot={raw_png}",
                html_path.as_uri(),
            ],
            raw_png,
            timeout_s=120,
        )
        with Image.open(raw_png) as rendered:
            pixels = rendered.convert("RGB").crop((0, 0, OUT_W, OUT_H))
            assert pixels.size == (OUT_W, OUT_H)
            srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            pixels.save(out_png, dpi=(DPI, DPI), icc_profile=srgb, optimize=True)

            sub_dir = ROOT / "submission"
            if sub_dir.is_dir():
                out_tif = sub_dir / "Graphical_Abstract.tif"
                out_sub_png = sub_dir / "Graphical_Abstract.png"
                pixels.save(out_tif, dpi=(DPI, DPI), compression="tiff_lzw", icc_profile=srgb)
                shutil.copy2(out_png, out_sub_png)
                print(f"Wrote {out_tif.relative_to(ROOT)} and {out_sub_png.relative_to(ROOT)}")

            supp_fig = ROOT / "Supplementary material" / "manuscript_figures" / "Graphical_Abstract.png"
            if supp_fig.parent.is_dir():
                shutil.copy2(out_png, supp_fig)
                print(f"Updated {supp_fig.relative_to(ROOT)}")

    print(f"Wrote {out_svg.relative_to(ROOT)}, {out_pptx.relative_to(ROOT)} ({n_objs} objects), and {out_png.relative_to(ROOT)} ({OUT_W}x{OUT_H} @ {DPI} dpi)")


if __name__ == "__main__":
    main()
