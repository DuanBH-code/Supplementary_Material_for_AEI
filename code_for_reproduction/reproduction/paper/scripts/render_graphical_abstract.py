"""Render an original Elsevier-compliant 5:2 Graphical Abstract for AEI.

Specifications (Elsevier official Graphical Abstract policy):
- Exact 5:2 aspect ratio (1250 x 500 SVG -> 3000 x 1200 px PNG at 600 dpi; min 1328 x 531 px, >=300 dpi).
- 100% original vector artwork (no third-party map tiles or copied manuscript panels).
- Arial/Helvetica sans-serif, high legibility when scaled to 500 x 200 px preview window.
- No "Graphical Abstract" title or excessive outer margin.

Outputs:
- submission/Graphical_Abstract.png (3000 x 1200 px, 600 dpi)
- figures/graphical_abstract.svg
- figures/graphical_abstract.pptx
"""
from __future__ import annotations

import math as m
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(HERE))

from PIL import Image  # noqa: E402
import render_trial_0029_figure1 as f12  # noqa: E402
import svg_to_pptx as s2p  # noqa: E402

W, H = 1250, 500
PNG_W, PNG_H, DPI = 3000, 1200, 600
SANS = "Arial, Helvetica, sans-serif"

# Shared Okabe-Ito palette
BLUE = "#0072B2"
SKY = "#3D8FD1"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
GREEN = "#009E73"
PURPLE = "#6A51A3"
PINK = "#CC79A7"
OCHRE = "#9C6B00"
INK = "#1B2430"
MUTED = "#4B5563"
SLATE = "#475569"

ROLES = [
    ("Summariser", OCHRE, 210),
    ("Planner", BLUE, 270),
    ("Editor", VERMILION, 330),
    ("Checker", PURPLE, 30),
    ("Interpreter", GREEN, 90),
    ("Curator", PINK, 150),
]


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_svg() -> str:
    el: list[str] = []
    add = el.append

    def rect(x, y, w, h, fill="none", stroke="none", sw=1.5, rx=10, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def circle(cx, cy, r, fill="none", stroke="none", sw=1.5):
        add(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def line(x1, y1, x2, y2, color=SLATE, sw=2.0, marker=None, dash=None):
        mk = f' marker-end="url(#{marker})"' if marker else ""
        d = f' stroke-dasharray="{dash}"' if dash else ""
        add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{d}{mk}/>')

    def text(x, y, s, size=18, color=INK, weight="normal", anchor="middle"):
        add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{SANS}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{esc(s)}</text>')

    def arrow_chevron(x, cy, color=BLUE):
        add(f'<polygon points="{x},{cy - 14} {x + 16},{cy} {x},{cy + 14} {x + 5},{cy}" fill="{color}"/>')

    add(f'<svg xmlns="http://www.w3.org/2000/svg" width="12.7cm" height="5.08cm" viewBox="0 0 {W} {H}">')
    add("<defs>")
    for mid, col in (("arr_b", BLUE), ("arr_s", SLATE), ("arr_o", VERMILION), ("arr_g", GREEN)):
        add(f'<marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" '
            f'markerHeight="8" orient="auto-start-reverse" markerUnits="userSpaceOnUse">'
            f'<path d="M0,0.8 L10,5 L0,9.2 L2.5,5 Z" fill="{col}"/></marker>')
    add("</defs>")

    # Full crisp white background
    rect(0, 0, W, H, fill="#FFFFFF", rx=0)

    # =========================================================================
    # PANEL 1: Offline 6-Agent Autonomous Research (x=12..398)
    # =========================================================================
    p1x, p1w = 12, 386
    rect(p1x, 12, p1w, 476, fill="#F5F8FC", stroke="#BFD3E6", sw=2.0, rx=14)
    rect(p1x, 12, p1w, 52, fill=BLUE, rx=14)
    rect(p1x, 46, p1w, 18, fill=BLUE, rx=0)
    text(p1x + p1w / 2, 46, "1. Offline 6-Agent Discovery", size=22, color="#FFFFFF", weight="bold")

    # Hexagonal agent ring around deterministic state machine
    cx1, cy1, rx1, ry1 = p1x + p1w / 2, 224, 124, 96
    # Ring loop arc
    add(f'<ellipse cx="{cx1}" cy="{cy1}" rx="{rx1}" ry="{ry1}" fill="none" stroke="#94A3B8" '
        f'stroke-width="2.5" stroke-dasharray="6 5"/>')
    # Central deterministic hub
    rect(cx1 - 66, cy1 - 36, 132, 72, fill="#FFFFFF", stroke=SLATE, sw=2.2, rx=12)
    text(cx1, cy1 - 7, "S1–S8 State", size=17, color=INK, weight="bold")
    text(cx1, cy1 + 17, "Machine", size=17, color=INK, weight="bold")

    for name, col, deg in ROLES:
        rad = m.radians(deg)
        nx = cx1 + rx1 * m.cos(rad)
        ny = cy1 + ry1 * m.sin(rad)
        # Subtle spoke
        line(cx1 + (nx - cx1) * 0.56, cy1 + (ny - cy1) * 0.56,
             cx1 + (nx - cx1) * 0.78, cy1 + (ny - cy1) * 0.78, color="#CBD5E1", sw=1.8)
        circle(nx, ny, 23, fill="#FFFFFF", stroke=col, sw=3.0)
        circle(nx, ny, 16, fill=col)
        # Short initial inside node
        tag = {"Summariser": "S1", "Planner": "S2", "Editor": "S3a",
               "Checker": "S3b", "Interpreter": "S6", "Curator": "S8"}[name]
        text(nx, ny + 5.5, tag, size=13, color="#FFFFFF", weight="bold")
        # Label placement outside ring
        if deg == 270:
            text(nx, ny - 31, name, size=16, color=INK, weight="bold")
        elif deg == 90:
            text(nx, ny + 42, name, size=16, color=INK, weight="bold")
        elif deg in (210, 150):
            text(nx - 2, ny + (40 if deg == 150 else -30), name, size=15.5, color=INK, weight="bold")
        else:
            text(nx + 2, ny + (40 if deg == 30 else -30), name, size=15.5, color=INK, weight="bold")

    # Bottom summary pills for Panel 1
    rect(p1x + 18, 384, 350, 40, fill="#FFFFFF", stroke="#94A3B8", sw=1.6, rx=10)
    text(p1x + p1w / 2, 410, "60 autonomous rounds · 0 human edits", size=16.5, color=INK, weight="bold")
    rect(p1x + 18, 434, 170, 38, fill="#E8F1FA", stroke=BLUE, sw=1.4, rx=10)
    text(p1x + 103, 459, "DAG memory", size=15.5, color=BLUE, weight="bold")
    rect(p1x + 198, 434, 170, 38, fill="#F1ECF8", stroke=PURPLE, sw=1.4, rx=10)
    text(p1x + 283, 459, "Contract gates", size=15.5, color=PURPLE, weight="bold")

    # Transition chevron 1 -> 2
    arrow_chevron(404, 250, BLUE)

    # =========================================================================
    # PANEL 2: Discovered Policy & Ablation (x=426..824)
    # =========================================================================
    p2x, p2w = 426, 398
    rect(p2x, 12, p2w, 476, fill="#FAFAFA", stroke="#CBD5E1", sw=2.0, rx=14)
    rect(p2x, 12, p2w, 52, fill=SLATE, rx=14)
    rect(p2x, 46, p2w, 18, fill=SLATE, rx=0)
    text(p2x + p2w / 2, 46, "2. Verified Policy & Ablation", size=22, color="#FFFFFF", weight="bold")

    # Top sub-box: Direct attention-to-logit mechanism
    rect(p2x + 16, 78, 366, 168, fill="#FFFFFF", stroke="#CBD5E1", sw=1.6, rx=12)
    text(p2x + 30, 104, "Discovered architectural driver:", size=15.5, color=MUTED, weight="bold", anchor="start")

    # Three clean pipeline blocks
    bx1, bx2, bx3 = p2x + 28, p2x + 150, p2x + 276
    by = 122
    rect(bx1, by, 100, 56, fill="#EEF4FA", stroke=BLUE, sw=1.8, rx=9)
    text(bx1 + 50, by + 24, "Entity", size=15.5, color=INK, weight="bold")
    text(bx1 + 50, by + 44, "Encoders", size=15.5, color=INK, weight="bold")

    rect(bx2, by, 104, 56, fill="#FFF4E5", stroke=ORANGE, sw=2.0, rx=9)
    text(bx2 + 52, by + 24, "Cross-Attn", size=15.5, color=INK, weight="bold")
    text(bx2 + 52, by + 44, "Matrix A", size=15.5, color=VERMILION, weight="bold")

    rect(bx3, by, 96, 56, fill="#EEF8F4", stroke=GREEN, sw=1.8, rx=9)
    text(bx3 + 48, by + 24, "Masked", size=15.5, color=INK, weight="bold")
    text(bx3 + 48, by + 44, "Logits", size=15.5, color=INK, weight="bold")

    line(bx1 + 101, by + 28, bx2 - 3, by + 28, color=SLATE, sw=2.2, marker="arr_s")
    line(bx2 + 105, by + 28, bx3 - 3, by + 28, color=SLATE, sw=2.2, marker="arr_s")

    # Highlighted Direct Attention-to-Logit Skip Arc underneath
    add(f'<path d="M{bx2 + 52},{by + 58} C{bx2 + 52},{by + 98} {bx3 + 48},{by + 98} {bx3 + 48},{by + 60}" '
        f'fill="none" stroke="{VERMILION}" stroke-width="3.2" marker-end="url(#arr_o)"/>')
    rect(p2x + 28, 196, 178, 36, fill="#FFF1EC", stroke=VERMILION, sw=1.8, rx=10)
    text(p2x + 117, 220, "Skip +α·A:  +9.6 pp*", size=16.5, color=VERMILION, weight="bold")
    text(p2x + 292, 236, "10/10 seeds · p=0.031", size=14.5, color=VERMILION, weight="bold")

    # Bottom sub-box: Horizontal bar comparison on 100 independent test scenarios
    rect(p2x + 16, 260, 366, 214, fill="#FFFFFF", stroke="#CBD5E1", sw=1.6, rx=12)
    text(p2x + 30, 286, "100 independent test scenarios (rescue rate)", size=15.5, color=MUTED, weight="bold", anchor="start")

    bars = [
        ("Initial RL (B0)", 32.38, "#94A3B8"),
        ("Expert H0", 45.31, ORANGE),
        ("Clean Retrained", 47.87, SKY),
        ("Best Discovered", 48.95, BLUE),
    ]
    bar_x0 = p2x + 162
    max_bar_w = 152
    for idx, (lbl, val, col) in enumerate(bars):
        ry = 304 + idx * 41
        text(bar_x0 - 10, ry + 20, lbl, size=15.5, color=INK, weight="bold" if idx >= 2 else "normal", anchor="end")
        bw = (val / 55.0) * max_bar_w
        rect(bar_x0, ry + 2, bw, 26, fill=col, rx=5)
        text(bar_x0 + bw + 8, ry + 21, f"{val:.1f}%", size=16, color=INK, weight="bold", anchor="start")
    # Dashed reference line at Expert H0 = 45.31% (from Expert H0 bar down so it never crosses 32.4%)
    hx = bar_x0 + (45.31 / 55.0) * max_bar_w
    line(hx, 344, hx, 464, color=ORANGE, sw=1.8, dash="4 3")

    # Transition chevron 2 -> 3
    arrow_chevron(832, 250, GREEN)

    # =========================================================================
    # PANEL 3: Scalable Hybrid Urban Deployment (x=852..1238)
    # =========================================================================
    p3x, p3w = 852, 386
    rect(p3x, 12, p3w, 476, fill="#F3FAF7", stroke="#B6DDD0", sw=2.0, rx=14)
    rect(p3x, 12, p3w, 52, fill=GREEN, rx=14)
    rect(p3x, 46, p3w, 18, fill=GREEN, rx=0)
    text(p3x + p3w / 2, 46, "3. Scalable Urban Dispatch", size=22, color="#FFFFFF", weight="bold")

    # Top sub-box: Bespoke minimalist urban rescue district icon (NO third-party tiles)
    rect(p3x + 18, 78, 350, 168, fill="#FFFFFF", stroke="#B6DDD0", sw=1.6, rx=12)
    text(p3x + 32, 102, "Hybrid variable-entity + Hungarian matching", size=15.5, color=MUTED, weight="bold", anchor="start")

    # Clean geometric street grid (left) + 5 coupled rescue roles (right)
    gx, gy, gw, gh = p3x + 30, 114, 152, 116
    rect(gx, gy, gw, gh, fill="#F8FAFC", stroke="#CBD5E1", sw=1.4, rx=8)
    # Street lines
    for ry_off in (38, 78):
        line(gx + 6, gy + ry_off, gx + gw - 6, gy + ry_off, color="#CBD5E1", sw=5)
    for rx_off in (50, 102):
        line(gx + rx_off, gy + 6, gx + rx_off, gy + gh - 6, color="#CBD5E1", sw=5)
    # Blocked road highlight
    line(gx + 54, gy + 38, gx + 98, gy + 38, color=VERMILION, sw=5.5, dash="6 4")
    # Minimal building blocks (damage coloured)
    bldg = [
        (gx + 14, gy + 10, 26, 20, "#FDE68A"),
        (gx + 62, gy + 10, 28, 20, "#F97316"),
        (gx + 114, gy + 10, 26, 20, "#DC2626"),
        (gx + 14, gy + 48, 26, 22, "#DC2626"),
        (gx + 62, gy + 48, 28, 22, "#991B1B"),
        (gx + 114, gy + 48, 26, 22, "#FDE68A"),
        (gx + 14, gy + 86, 26, 20, "#E2E8F0"),
        (gx + 62, gy + 86, 28, 20, "#F97316"),
        (gx + 114, gy + 86, 26, 20, "#E2E8F0"),
    ]
    for bx, by0, bw0, bh0, bcol in bldg:
        rect(bx, by0, bw0, bh0, fill=bcol, stroke="#64748B", sw=0.9, rx=3)
    # Unit dots on grid
    for ux, uy, ucol in (
        (gx + 30, gy + 38, SKY),
        (gx + 50, gy + 60, PURPLE),
        (gx + 102, gy + 60, GREEN),
        (gx + 102, gy + 24, PINK),
        (gx + 76, gy + 38, OCHRE),
    ):
        circle(ux, uy, 7.5, fill=ucol, stroke="#FFFFFF", sw=1.6)

    # 5 unit legend pills on right side of urban card
    units = [
        ("Drone · scan", SKY),
        ("Search · locate", PURPLE),
        ("Rescue · extract", GREEN),
        ("Medical · triage", PINK),
        ("Clearance · roads", OCHRE),
    ]
    for idx, (ulbl, ucol) in enumerate(units):
        uy = 126 + idx * 23
        circle(p3x + 202, uy, 6.5, fill=ucol)
        text(p3x + 216, uy + 5.5, ulbl, size=14.5, color=INK, weight="bold", anchor="start")

    # Bottom sub-box: 3 crisp KPI highlight cards
    # Card A (full width): 10 operating conditions headline
    rect(p3x + 18, 260, 350, 96, fill="#FFFFFF", stroke=GREEN, sw=2.0, rx=12)
    text(p3x + 106, 306, "49.9%", size=34, color=GREEN, weight="bold")
    text(p3x + 106, 336, "Mean rescue rate", size=15, color=MUTED, weight="bold")
    line(p3x + 190, 274, p3x + 190, 342, color="#D1E7DF", sw=1.8)
    text(p3x + 278, 290, "+5.3 pp vs H0", size=17, color=BLUE, weight="bold")
    text(p3x + 278, 316, "+1.5 pp vs H1", size=17, color=GREEN, weight="bold")
    text(p3x + 278, 340, "10 / 10 urban scales", size=14.5, color=MUTED, weight="bold")

    # Card B (left): Doubled scale & outcomes
    rect(p3x + 18, 370, 169, 104, fill="#FFFFFF", stroke="#B6DDD0", sw=1.6, rx=12)
    text(p3x + 102.5, 405, "2× Scale", size=24, color=BLUE, weight="bold")
    text(p3x + 102.5, 432, "72 bldgs · 24 units", size=14.5, color=INK, weight="bold")
    text(p3x + 102.5, 456, "↓ Deaths & unrescued", size=14, color=GREEN, weight="bold")

    # Card C (right): Sub-3ms latency across T0–T9
    rect(p3x + 199, 370, 169, 104, fill="#FFFFFF", stroke="#B6DDD0", sw=1.6, rx=12)
    text(p3x + 283.5, 405, "1.3–2.8 ms", size=21, color=VERMILION, weight="bold")
    text(p3x + 283.5, 432, "Median step latency", size=14.5, color=INK, weight="bold")
    text(p3x + 283.5, 456, "Offline LLM · fast run", size=14, color=MUTED, weight="bold")

    add("</svg>")
    return "\n".join(el)


def main() -> None:
    svg = build_svg()
    out_dir = V3 / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / "graphical_abstract.svg"
    png_path = out_dir / "Graphical_Abstract.png"
    pptx_path = out_dir / "graphical_abstract.pptx"

    svg_path.write_text(svg, encoding="utf-8")
    scale = PNG_W / W
    html = (
        "<!doctype html><html><head><meta charset='utf-8'><style>"
        f"html,body{{margin:0;padding:0;background:#fff}} svg{{display:block;width:{W}px;height:{H}px}}"
        f"</style></head><body>{svg}</body></html>"
    )
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "ga.html"
        src.write_text(html, encoding="utf-8")
        raw = Path(tmp) / "raw.png"
        f12._run_chrome(
            [
                f12.CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                "--no-first-run", "--no-default-browser-check",
                f"--user-data-dir={tmp}/profile",
                f"--window-size={W},{H}",
                f"--force-device-scale-factor={scale:.6f}",
                f"--screenshot={raw}", src.as_uri(),
            ],
            raw,
            timeout_s=120,
        )
        im = Image.open(raw).convert("RGB").crop((0, 0, PNG_W, PNG_H))
        im.save(png_path, dpi=(DPI, DPI), optimize=True)

    n = s2p.convert_svg(svg, pptx_path, 12.7, "Graphical Abstract")
    print(f"Wrote {png_path.relative_to(V3)} {im.size} @ {DPI} dpi (ratio {im.size[0]/im.size[1]:.2f}:1)")
    print(f"Wrote {svg_path.relative_to(V3)} and {pptx_path.relative_to(V3)} ({n} objects)")


if __name__ == "__main__":
    main()
