"""Render the V2 schematic figures (Figs. 1, 2, 3 and 6) as 1000 dpi PNG plus editable PPTX.

Figs. 2-3 reuse the layouts and data bindings of ``render_system_figure1.py`` and
``render_multiagent_figure1.py``; this module only replaces the visual layer. Fig. 1
comes from ``render_env_figure1_v2.py``, which also adjusts a few layouts. Common layer:

* flat panels (no drop shadows), neutral grey panel fill and frame;
* Arial throughout and a 6 pt floor for running text at the 160 mm print width;
* the Okabe-Ito based palette shared with ``render_data_figures_v3.py``
  (the selected trial_0029 lineage is blue in every figure; red-green pairs removed).

Fig. 6 is re-laid out on a 1000-unit canvas in ``render_trial_0029_figure1_v2.py``.

Run: python3 paper/Version02/scripts/render_schematics_v2.py [fig1 fig2 fig3 fig6]
(Chrome must be available; fig1 additionally reads the project simulator and OSM cache.)
"""
from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from PIL import Image  # noqa: E402

import render_trial_0029_figure1 as f12  # noqa: E402
import render_system_figure1 as f13  # noqa: E402
import render_multiagent_figure1 as f14  # noqa: E402
import render_env_figure1_v2 as f15  # noqa: E402
import svg_to_pptx as s2p  # noqa: E402

OUT = HERE.parent / "figures"   # Version02/figures (2026-10-19 migration)
DPI = 1000
WIDTH_CM = 16.0

SANS_V2 = "Arial, Helvetica, sans-serif"
MIN_TEXT = 13.3      # 6.0 pt on a 1000-unit canvas printed 160 mm wide
MIN_SCRIPT = 11.0    # sub/superscripts

BLUE, ORANGE, VERMILION, GREEN = "#0072B2", "#E69F00", "#D55E00", "#009E73"
PURPLE, PINK, OCHRE, DARKRED = "#6A51A3", "#CC79A7", "#9C6B00", "#A50026"
PANEL_FILL, PANEL_EDGE = "#F7F7F7", "#C8C8C8"

UNIT_V2 = {"drone": "#3D8FD1", "search": PURPLE, "rescue": GREEN, "medical": PINK, "clearance": OCHRE}
ROLE_V2 = {"summariser": OCHRE, "direction": BLUE, "editor": VERMILION, "checker": PURPLE, "interpreter": GREEN, "curator": PINK}
DS_V2 = ["#FFE38A", "#FDB44E", "#F46D43", "#C51B1B", "#67001F"]

# Literal colours that the original scripts hard-code inside drawing functions.
LITERAL_MAP = {
    "#2e9d5b": GREEN,                         # check marks / pass
    "#8f3358": "#9E4F7C",                     # memory cylinder outline (curator)
    "#e8771a": ROLE_V2["editor"], "#c2507a": PINK, "#7b5cb8": PURPLE, "#3b78c4": BLUE, "#1f9c86": GREEN,
    "#3d8fd6": UNIT_V2["drone"],
    "#efc9a0": DS_V2[1], "#d98d6b": DS_V2[2], "#9c4a3a": DS_V2[3],   # research-object inset
    "#2e8b57": "#2B7A55", "#a0522d": "#8C4A1E",                      # battery / fatigue tags
    "#ee9a2a": ORANGE, "#5b86b8": BLUE,                              # injury curves
}


def recolor(svg: str, mapping: dict[str, str]) -> str:
    table = {k.lower(): v for k, v in mapping.items()}
    return re.sub(r"#[0-9a-fA-F]{6}\b", lambda m: table.get(m.group(0).lower(), m.group(0)), svg)


def _floor_sizes(svg: str) -> str:
    def text_el(m):
        el = m.group(0)
        body = re.sub(r"<[^>]+>", "", el)
        if len(body.strip()) <= 2:
            return el
        el = re.sub(r'(<text\b[^>]*?font-size=")([\d.]+)"',
                    lambda t: f'{t.group(1)}{max(float(t.group(2)), MIN_TEXT):g}"', el, count=1)
        return re.sub(r'(<tspan\b[^>]*?font-size=")([\d.]+)"',
                      lambda t: f'{t.group(1)}{max(float(t.group(2)), MIN_SCRIPT if "dy=" in t.group(0) and float(t.group(2)) < MIN_TEXT * 0.9 else MIN_TEXT):g}"',
                      el)
    return re.sub(r"<text\b.*?</text>", text_el, svg, flags=re.S)


def finish(svg: str, extra_map: dict[str, str] | None = None) -> str:
    svg = svg.replace(f12.SANS, SANS_V2).replace(' filter="url(#shadow)"', "")
    svg = recolor(svg, {**LITERAL_MAP, **(extra_map or {})})
    return _floor_sizes(svg)


def _no_shadows(elements):
    return [e.replace(' filter="url(#shadow)"', "") for e in elements]


def apply_theme() -> None:
    f12.UNIT_COLORS.update(UNIT_V2)
    f13.ROLE.update(ROLE_V2)
    for d in (f12.PANEL_FILLS, f13.PANEL_FILLS):
        for k in d:
            d[k] = (PANEL_FILL, PANEL_EDGE)
    for mod in (f12, f13, f14, f15):
        for name, value in (("SANS", SANS_V2), ("FAIL", DARKRED), ("ACCENT", ORANGE)):
            if hasattr(mod, name):
                setattr(mod, name, value)
        if hasattr(mod, "vector_shadows"):
            mod.vector_shadows = _no_shadows

    original_b = f13.draw_panel_b

    def panel_b_blue_lineage(data):
        f13.ACCENT = BLUE
        try:
            original_b(data)
        finally:
            f13.ACCENT = ORANGE

    f13.draw_panel_b = panel_b_blue_lineage


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def view_box(svg: str) -> tuple[float, float]:
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    return float(m.group(1)), float(m.group(2))


def render_png(svg: str, png: Path, width_cm: float = WIDTH_CM, dpi: int = DPI) -> None:
    vw, vh = view_box(svg)
    px_w = round(width_cm / 2.54 * dpi)
    scale = px_w / vw
    html = ("<!doctype html><html><head><meta charset='utf-8'><style>html,body{margin:0;padding:0;"
            f"background:#fff}} svg{{display:block;width:{vw:g}px;height:{vh:g}px}}</style></head>"
            f"<body>{svg}</body></html>")
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "fig.html"
        src.write_text(html, encoding="utf-8")
        raw = Path(tmp) / "raw.png"
        f12._run_chrome([f12.CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                         "--no-default-browser-check", f"--user-data-dir={tmp}/profile",
                         f"--window-size={int(vw)},{int(vh)}", f"--force-device-scale-factor={scale:.6f}",
                         f"--screenshot={raw}", src.as_uri()], raw, timeout_s=180)
        im = Image.open(raw).convert("RGB")
        im = im.crop((0, 0, px_w, round(vh * scale)))
        im.save(png, dpi=(dpi, dpi), optimize=True)
    print(f"wrote {png.relative_to(OUT.parents[1])} {im.size}")


def export(svg: str, stem: str, title: str, width_cm: float = WIDTH_CM) -> None:
    render_png(svg, OUT / f"{stem}.png", width_cm)
    n = s2p.convert_svg(svg, OUT / f"{stem}.pptx", width_cm, title)
    print(f"wrote paper/figures/{stem}.pptx ({n} objects)")


def fig1() -> None:
    export(finish(f15.build_svg(f15.snapshot())), "15_env_figure1_v5", "Urban earthquake-rescue environment")


def fig2() -> None:
    export(finish(f13.build_svg(f13.load_data())), "13_system_figure1_v4", "Multi-agent autonomous research system")


def fig3() -> None:
    export(finish(f14.build_svg()), "14_multiagent_figure1_v4", "Collaboration of the autonomous research roles")


def fig6() -> None:
    import render_trial_0029_figure1_v2 as f6
    # v4 (2026-10-19): panel c addend bus extended to all three cards.
    export(finish(f6.build_svg()), "12_trial_0029_figure1_v4", "Optimized reinforcement-learning dispatch policy")


apply_theme()

if __name__ == "__main__":
    jobs = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig6": fig6}
    for name in sys.argv[1:] or list(jobs):
        jobs[name]()
