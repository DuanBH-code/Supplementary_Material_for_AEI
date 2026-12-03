"""Convert the hand-laid figure SVGs into editable single-slide PowerPoint files.

Every SVG primitive becomes a native PowerPoint object: text becomes text boxes,
rounded rectangles and circles become preset shapes, paths and polygons become
freeforms that keep their Bézier control points, arrow markers become line
ends, and the ``#shadow`` marker becomes a PowerPoint outer shadow. Elements
inside each panel background are grouped so panels can be moved as a unit.

Only the subset of SVG produced by ``render_*_figure1.py`` is supported. The
package is written with the standard library (no python-pptx dependency).

Usage: ``python3 paper/scripts/svg_to_pptx.py`` writes
``paper/figures/13_system_figure1.pptx`` and ``paper/figures/14_multiagent_figure1.pptx``.
"""
from __future__ import annotations

import math
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parents[1] / "figures"   # Version02/figures (2026-10-19 migration)

SANS_FONT, MONO_FONT, SERIF_FONT = "Arial", "Consolas", "Times New Roman"
CJK_FONT = "PingFang SC"
PT_PER_CM = 72 / 2.54
EMU_PER_CM = 360000


def is_cjk(ch: str) -> bool:
    return "\u2e80" <= ch <= "\u9fff" or "\uff00" <= ch <= "\uffef"


class Converter:
    def __init__(self, view_w: float, view_h: float, width_cm: float):
        self.emu = width_cm * EMU_PER_CM / view_w
        self.pt = width_cm * PT_PER_CM / view_w
        self.slide_cx = round(view_w * self.emu)
        self.slide_cy = round(view_h * self.emu)
        self.next_id = 2
        self.items: list[tuple[str, tuple[float, float, float, float], bool]] = []

    # -- helpers -----------------------------------------------------------
    def e(self, v: float) -> int:
        return round(v * self.emu)

    def new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    @staticmethod
    def color(value: str | None) -> str | None:
        if not value or value == "none":
            return None
        value = value.strip()
        if value.startswith("#"):
            h = value[1:]
            if len(h) == 3:
                h = "".join(c * 2 for c in h)
            return h.upper()
        return {"white": "FFFFFF", "black": "000000"}.get(value, "000000")

    @staticmethod
    def solid(rgb: str, alpha: float = 1.0) -> str:
        a = f'<a:alpha val="{round(alpha * 100000)}"/>' if alpha < 0.999 else ""
        return f'<a:solidFill><a:srgbClr val="{rgb}">{a}</a:srgbClr></a:solidFill>'

    def fill_xml(self, el) -> str:
        rgb = self.color(el.get("fill", "#000000"))
        if rgb is None:
            return "<a:noFill/>"
        alpha = float(el.get("fill-opacity", 1)) * float(el.get("opacity", 1))
        return self.solid(rgb, alpha)

    def line_xml(self, el, closed: bool = True) -> str:
        rgb = self.color(el.get("stroke"))
        if rgb is None:
            return "<a:ln><a:noFill/></a:ln>"
        sw = float(el.get("stroke-width", 1))
        alpha = float(el.get("stroke-opacity", 1)) * float(el.get("opacity", 1))
        cap = ' cap="rnd"' if el.get("stroke-linecap") == "round" else ""
        dash = ""
        if el.get("stroke-dasharray"):
            vals = [float(v) for v in re.split(r"[ ,]+", el.get("stroke-dasharray").strip()) if v]
            if len(vals) == 1:
                vals *= 2
            ds = "".join(f'<a:ds d="{round(vals[i] / sw * 100000)}" sp="{round(vals[i + 1] / sw * 100000)}"/>'
                         for i in range(0, len(vals) - 1, 2))
            dash = f"<a:custDash>{ds}</a:custDash>"
        join = "<a:round/>" if el.get("stroke-linejoin") == "round" or el.get("stroke-linecap") == "round" else ""
        tail = ""
        marker = el.get("marker-end")
        if marker and not closed:
            size = 10.0
            m = re.search(r"#([\w-]+)", marker)
            if m and m.group(1) in self.marker_sizes:
                size = self.marker_sizes[m.group(1)]
            ratio = size / max(sw, 0.1)
            wv = "lg" if ratio >= 9 else "med" if ratio >= 5 else "sm"
            tail = f'<a:tailEnd type="triangle" w="{wv}" len="{wv}"/>'
        return (f'<a:ln w="{self.e(sw)}"{cap}>{self.solid(rgb, alpha)}{dash}{join}{tail}</a:ln>')

    def effect_xml(self, el) -> str:
        if "shadow" not in (el.get("filter") or ""):
            return ""
        return ('<a:effectLst><a:outerShdw blurRad="28575" dist="12700" dir="5400000" algn="t" '
                'rotWithShape="0"><a:srgbClr val="1F2430"><a:alpha val="20000"/></a:srgbClr>'
                '</a:outerShdw></a:effectLst>')

    @staticmethod
    def rotation(el) -> tuple[float, float, float] | None:
        t = el.get("transform") or ""
        m = re.search(r"rotate\(\s*([-\d.]+)(?:[ ,]+([-\d.]+)[ ,]+([-\d.]+))?\s*\)", t)
        if not m:
            return None
        return float(m.group(1)), float(m.group(2) or 0), float(m.group(3) or 0)

    @staticmethod
    def rotate_pt(p, rot):
        if not rot:
            return p
        a, cx, cy = rot
        t = math.radians(a)
        x, y = p[0] - cx, p[1] - cy
        return cx + x * math.cos(t) - y * math.sin(t), cy + x * math.sin(t) + y * math.cos(t)

    def xfrm(self, x, y, w, h, rot=None) -> tuple[str, tuple[float, float, float, float]]:
        r = ""
        if rot and rot[0] % 360:
            cx, cy = self.rotate_pt((x + w / 2, y + h / 2), rot)
            x, y = cx - w / 2, cy - h / 2
            r = f' rot="{round((rot[0] % 360) * 60000)}"'
        w, h = max(w, 0.02), max(h, 0.02)
        return (f'<a:xfrm{r}><a:off x="{self.e(x)}" y="{self.e(y)}"/>'
                f'<a:ext cx="{self.e(w)}" cy="{self.e(h)}"/></a:xfrm>'), (x, y, w, h)

    def add_shape(self, name: str, spPr: str, bbox, is_panel=False, tx: str = "", txbox=False):
        sid = self.new_id()
        tb = ' txBox="1"' if txbox else ""
        xml = (f'<p:sp><p:nvSpPr><p:cNvPr id="{sid}" name="{escape(name)} {sid}"/><p:cNvSpPr{tb}/><p:nvPr/>'
               f'</p:nvSpPr><p:spPr>{spPr}</p:spPr>{tx}</p:sp>')
        self.items.append((xml, bbox, is_panel))

    # -- primitives ----------------------------------------------------------
    def do_rect(self, el):
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        w, h = float(el.get("width", 0)), float(el.get("height", 0))
        if w <= 0 or h <= 0:
            return
        rx = float(el.get("rx", 0) or 0)
        xf, bbox = self.xfrm(x, y, w, h, self.rotation(el))
        if rx > 0:
            adj = min(50000, round(rx / min(w, h) * 100000))
            geom = f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val {adj}"/></a:avLst></a:prstGeom>'
        else:
            geom = '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>'
        is_panel = rx >= 10 and w >= 300 and h >= 200
        self.add_shape("Panel" if is_panel else "Rectangle",
                       xf + geom + self.fill_xml(el) + self.line_xml(el) + self.effect_xml(el), bbox, is_panel)

    def do_ellipse(self, el, rx, ry):
        cx, cy = float(el.get("cx", 0)), float(el.get("cy", 0))
        cx, cy = self.rotate_pt((cx, cy), self.rotation(el))
        xf, bbox = self.xfrm(cx - rx, cy - ry, 2 * rx, 2 * ry)
        geom = '<a:prstGeom prst="ellipse"><a:avLst/></a:prstGeom>'
        self.add_shape("Oval", xf + geom + self.fill_xml(el) + self.line_xml(el) + self.effect_xml(el), bbox)

    def do_segments(self, el, subpaths, name="Freeform"):
        rot = self.rotation(el)
        pts = []
        for sp in subpaths:
            for seg in sp:
                for p in seg[1:]:
                    pts.append(self.rotate_pt(p, rot))
        if not pts:
            return
        x0, y0 = min(p[0] for p in pts), min(p[1] for p in pts)
        x1, y1 = max(p[0] for p in pts), max(p[1] for p in pts)
        w, h = max(x1 - x0, 0.02), max(y1 - y0, 0.02)
        ox, oy = self.e(x0), self.e(y0)

        def P(p):
            q = self.rotate_pt(p, rot)
            return f'<a:pt x="{self.e(q[0]) - ox}" y="{self.e(q[1]) - oy}"/>'

        closed_any = False
        body = []
        for sp in subpaths:
            for seg in sp:
                k = seg[0]
                if k == "M":
                    body.append(f"<a:moveTo>{P(seg[1])}</a:moveTo>")
                elif k == "L":
                    body.append(f"<a:lnTo>{P(seg[1])}</a:lnTo>")
                elif k == "C":
                    body.append(f"<a:cubicBezTo>{P(seg[1])}{P(seg[2])}{P(seg[3])}</a:cubicBezTo>")
                elif k == "Q":
                    body.append(f"<a:quadBezTo>{P(seg[1])}{P(seg[2])}</a:quadBezTo>")
                elif k == "Z":
                    body.append("<a:close/>")
                    closed_any = True
        has_fill = self.color(el.get("fill", "#000000")) is not None
        fill_attr = "" if has_fill else ' fill="none"'
        geom = (f'<a:custGeom><a:avLst/><a:gdLst/><a:ahLst/><a:cxnLst/><a:rect l="0" t="0" r="r" b="b"/>'
                f'<a:pathLst><a:path w="{self.e(w)}" h="{self.e(h)}"{fill_attr}>{"".join(body)}</a:path>'
                f'</a:pathLst></a:custGeom>')
        xf = (f'<a:xfrm><a:off x="{ox}" y="{oy}"/><a:ext cx="{self.e(w)}" cy="{self.e(h)}"/></a:xfrm>')
        self.add_shape(name, xf + geom + self.fill_xml(el) + self.line_xml(el, closed=closed_any and has_fill)
                       + self.effect_xml(el), (x0, y0, w, h))

    def do_line(self, el):
        p0 = (float(el.get("x1", 0)), float(el.get("y1", 0)))
        p1 = (float(el.get("x2", 0)), float(el.get("y2", 0)))
        el.set("fill", "none")
        self.do_segments(el, [[("M", p0), ("L", p1)]], name="Line")

    def do_polygon(self, el):
        nums = [float(v) for v in re.split(r"[ ,]+", el.get("points", "").strip()) if v]
        pts = list(zip(nums[0::2], nums[1::2]))
        if not pts:
            return
        sp = [("M", pts[0])] + [("L", p) for p in pts[1:]] + [("Z",)]
        self.do_segments(el, [sp], name="Polygon")

    def do_path(self, el):
        self.do_segments(el, parse_path(el.get("d", "")))

    def do_text(self, el, inherited: dict):
        runs = []
        base = {**inherited, **{k: v for k, v in el.attrib.items()}}

        def run(attrs, s):
            if s and s.strip("\n"):
                runs.append((attrs, s.replace("\n", " ")))

        run(base, el.text)
        for ts in el:
            attrs = {**base, **ts.attrib}
            if float(ts.get("dx", 0) or 0) > 3 and runs:
                run(attrs, " ")
            run(attrs, ts.text)
            run(base, ts.tail)
        if not runs or not "".join(s for _, s in runs).strip():
            return
        size = max(float(a.get("font-size", 16)) for a, _ in runs)
        width = 0.0
        for a, s in runs:
            fam = a.get("font-family", "")
            k = 0.62 if ("Menlo" in fam or "mono" in fam) else 0.6 if a.get("font-weight") == "bold" else 0.56
            n_cjk = sum(1 for ch in s if is_cjk(ch))
            width += ((len(s) - n_cjk) * k + n_cjk) * float(a.get("font-size", size))
        w = width * 1.15 + size
        h = size * 1.35
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        anchor = el.get("text-anchor", "start")
        algn = {"start": "l", "middle": "ctr", "end": "r"}[anchor]
        bx = x if anchor == "start" else x - w / 2 if anchor == "middle" else x - w
        by = y - 0.35 * size - h / 2
        xf, bbox = self.xfrm(bx, by, w, h, self.rotation(el))

        parts = []
        for a, s in runs:
            fam = a.get("font-family", "")
            font = MONO_FONT if ("Menlo" in fam or "mono" in fam) else SERIF_FONT if "Times" in fam else SANS_FONT
            sz = max(100, round(float(a.get("font-size", size)) * self.pt * 100))
            b = ' b="1"' if a.get("font-weight") == "bold" else ""
            i = ' i="1"' if a.get("font-style") == "italic" else ""
            rgb = self.color(a.get("fill", "#000000")) or "000000"
            ea = CJK_FONT if any(is_cjk(ch) for ch in s) else font
            parts.append(f'<a:r><a:rPr lang="en-US" sz="{sz}"{b}{i} dirty="0">{self.solid(rgb)}'
                         f'<a:latin typeface="{font}"/><a:ea typeface="{ea}"/><a:cs typeface="{font}"/>'
                         f'</a:rPr><a:t>{escape(s)}</a:t></a:r>')
        tx = ('<p:txBody><a:bodyPr wrap="none" lIns="0" tIns="0" rIns="0" bIns="0" anchor="ctr" rtlCol="0">'
              '<a:noAutofit/></a:bodyPr><a:lstStyle/>'
              f'<a:p><a:pPr algn="{algn}"/>{"".join(parts)}</a:p></p:txBody>')
        geom = '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/>'
        self.add_shape("Text", xf + geom, bbox, tx=tx, txbox=True)

    # -- driver --------------------------------------------------------------
    def convert(self, svg: str) -> str:
        root = ET.fromstring(svg)
        self.marker_sizes = {}
        for el in root.iter():
            if strip(el.tag) == "marker":
                self.marker_sizes[el.get("id")] = float(el.get("markerWidth", 10))
        for el in root:
            self.walk(el, {})
        return self.group_panels()

    def walk(self, el, inherited):
        tag = strip(el.tag)
        if tag in ("defs", "marker", "filter", "title"):
            return
        if tag == "g":
            for ch in el:
                self.walk(ch, {**inherited, **el.attrib})
            return
        for k, v in inherited.items():
            el.attrib.setdefault(k, v)
        if tag == "rect":
            self.do_rect(el)
        elif tag == "circle":
            r = float(el.get("r", 0))
            self.do_ellipse(el, r, r)
        elif tag == "ellipse":
            self.do_ellipse(el, float(el.get("rx", 0)), float(el.get("ry", 0)))
        elif tag == "line":
            self.do_line(el)
        elif tag == "polygon":
            self.do_polygon(el)
        elif tag == "path":
            self.do_path(el)
        elif tag == "text":
            self.do_text(el, {})

    def group_panels(self) -> str:
        panels = []
        owner = []
        for xml, bbox, is_panel in self.items:
            if is_panel:
                panels.append(bbox)
                owner.append(len(panels) - 1)
                continue
            cx, cy = bbox[0] + bbox[2] / 2, bbox[1] + bbox[3] / 2
            hit = None
            for i in range(len(panels) - 1, -1, -1):
                px, py, pw, ph = panels[i]
                if px <= cx <= px + pw and py <= cy <= py + ph:
                    hit = i
                    break
            owner.append(hit)
        out, i = [], 0
        letters = "abcdefghij"
        while i < len(self.items):
            o = owner[i]
            j = i
            while j < len(self.items) and owner[j] == o:
                j += 1
            chunk = self.items[i:j]
            if o is None or len(chunk) == 1:
                out.extend(x for x, _, _ in chunk)
            else:
                x0 = min(b[0] for _, b, _ in chunk)
                y0 = min(b[1] for _, b, _ in chunk)
                x1 = max(b[0] + b[2] for _, b, _ in chunk)
                y1 = max(b[1] + b[3] for _, b, _ in chunk)
                off = f'<a:off x="{self.e(x0)}" y="{self.e(y0)}"/><a:ext cx="{self.e(x1 - x0)}" cy="{self.e(y1 - y0)}"/>'
                ch = f'<a:chOff x="{self.e(x0)}" y="{self.e(y0)}"/><a:chExt cx="{self.e(x1 - x0)}" cy="{self.e(y1 - y0)}"/>'
                gid = self.new_id()
                out.append(f'<p:grpSp><p:nvGrpSpPr><p:cNvPr id="{gid}" name="Panel ({letters[o]})"/><p:cNvGrpSpPr/>'
                           f'<p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm>{off}{ch}</a:xfrm></p:grpSpPr>'
                           + "".join(x for x, _, _ in chunk) + "</p:grpSp>")
            i = j
        return "".join(out)


def strip(tag: str) -> str:
    return tag.split("}", 1)[-1]


# ---------------------------------------------------------------------------
# SVG path parsing (absolute + relative M L H V C S Q T A Z)
# ---------------------------------------------------------------------------

_TOK = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def parse_path(d: str):
    toks = _TOK.findall(d)
    i, cmd = 0, None
    cur = (0.0, 0.0)
    start = cur
    last_ctrl = None
    subpaths, sp = [], []

    def num():
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    while i < len(toks):
        if re.match(r"[A-Za-z]", toks[i]):
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                sp.append(("Z",))
                cur = start
                subpaths.append(sp)
                sp = []
                continue
        rel = cmd.islower()
        c = cmd.upper()
        ox, oy = cur if rel else (0.0, 0.0)
        if c == "M":
            p = (ox + num(), oy + num())
            if sp:
                subpaths.append(sp)
            sp = [("M", p)]
            cur = start = p
            cmd = "l" if rel else "L"
            last_ctrl = None
        elif c == "L":
            p = (ox + num(), oy + num())
            sp.append(("L", p))
            cur, last_ctrl = p, None
        elif c == "H":
            p = ((cur[0] if rel else 0) + num(), cur[1])
            sp.append(("L", p))
            cur, last_ctrl = p, None
        elif c == "V":
            p = (cur[0], (cur[1] if rel else 0) + num())
            sp.append(("L", p))
            cur, last_ctrl = p, None
        elif c == "C":
            c1 = (ox + num(), oy + num())
            c2 = (ox + num(), oy + num())
            p = (ox + num(), oy + num())
            sp.append(("C", c1, c2, p))
            cur, last_ctrl = p, c2
        elif c == "S":
            c1 = (2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1]) if last_ctrl else cur
            c2 = (ox + num(), oy + num())
            p = (ox + num(), oy + num())
            sp.append(("C", c1, c2, p))
            cur, last_ctrl = p, c2
        elif c == "Q":
            q = (ox + num(), oy + num())
            p = (ox + num(), oy + num())
            sp.append(("Q", q, p))
            cur, last_ctrl = p, q
        elif c == "T":
            q = (2 * cur[0] - last_ctrl[0], 2 * cur[1] - last_ctrl[1]) if last_ctrl else cur
            p = (ox + num(), oy + num())
            sp.append(("Q", q, p))
            cur, last_ctrl = p, q
        elif c == "A":
            rx, ry, phi = num(), num(), num()
            large, sweep = int(num()), int(num())
            p = (ox + num(), oy + num())
            sp.extend(arc_to_cubics(cur, p, rx, ry, phi, large, sweep))
            cur, last_ctrl = p, None
    if sp:
        subpaths.append(sp)
    return subpaths


def arc_to_cubics(p0, p1, rx, ry, phi, large, sweep):
    if rx == 0 or ry == 0 or p0 == p1:
        return [("L", p1)]
    rx, ry = abs(rx), abs(ry)
    t = math.radians(phi)
    cos_t, sin_t = math.cos(t), math.sin(t)
    dx, dy = (p0[0] - p1[0]) / 2, (p0[1] - p1[1]) / 2
    x1p, y1p = cos_t * dx + sin_t * dy, -sin_t * dx + cos_t * dy
    lam = (x1p / rx) ** 2 + (y1p / ry) ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    coef = math.sqrt(max(0.0, num / den)) * (-1 if large == sweep else 1)
    cxp, cyp = coef * rx * y1p / ry, -coef * ry * x1p / rx
    cx = cos_t * cxp - sin_t * cyp + (p0[0] + p1[0]) / 2
    cy = sin_t * cxp + cos_t * cyp + (p0[1] + p1[1]) / 2

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    th1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dth = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not sweep and dth > 0:
        dth -= 2 * math.pi
    elif sweep and dth < 0:
        dth += 2 * math.pi
    n = max(1, math.ceil(abs(dth) / (math.pi / 2)))
    seg = dth / n
    k = 4 / 3 * math.tan(seg / 4)
    out = []

    def pt(a):
        x, y = rx * math.cos(a), ry * math.sin(a)
        return cx + cos_t * x - sin_t * y, cy + sin_t * x + cos_t * y

    def der(a):
        x, y = -rx * math.sin(a), ry * math.cos(a)
        return cos_t * x - sin_t * y, sin_t * x + cos_t * y

    a = th1
    for _ in range(n):
        b = a + seg
        pa, pb = pt(a), pt(b)
        da, db = der(a), der(b)
        c1 = (pa[0] + k * da[0], pa[1] + k * da[1])
        c2 = (pb[0] - k * db[0], pb[1] - k * db[1])
        out.append(("C", c1, c2, pb))
        a = b
    return out


# ---------------------------------------------------------------------------
# Minimal PresentationML package
# ---------------------------------------------------------------------------

NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"')
HDR = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
EMPTY_TREE = ('<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
              '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/>'
              '<a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>')

THEME = HDR + (
    '<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Figure">'
    '<a:themeElements><a:clrScheme name="Figure">'
    '<a:dk1><a:sysClr val="windowText" lastClr="000000"/></a:dk1><a:lt1><a:sysClr val="window" lastClr="FFFFFF"/></a:lt1>'
    '<a:dk2><a:srgbClr val="1F2430"/></a:dk2><a:lt2><a:srgbClr val="F1F3F6"/></a:lt2>'
    '<a:accent1><a:srgbClr val="3B78C4"/></a:accent1><a:accent2><a:srgbClr val="E8771A"/></a:accent2>'
    '<a:accent3><a:srgbClr val="7B5CB8"/></a:accent3><a:accent4><a:srgbClr val="1F9C86"/></a:accent4>'
    '<a:accent5><a:srgbClr val="C2507A"/></a:accent5><a:accent6><a:srgbClr val="4B5563"/></a:accent6>'
    '<a:hlink><a:srgbClr val="3B78C4"/></a:hlink><a:folHlink><a:srgbClr val="7B5CB8"/></a:folHlink>'
    '</a:clrScheme><a:fontScheme name="Figure"><a:majorFont><a:latin typeface="Arial"/><a:ea typeface=""/>'
    '<a:cs typeface=""/></a:majorFont><a:minorFont><a:latin typeface="Arial"/><a:ea typeface=""/>'
    '<a:cs typeface=""/></a:minorFont></a:fontScheme><a:fmtScheme name="Figure"><a:fillStyleLst>'
    '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst>'
    '<a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
    '<a:ln w="12700"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln>'
    '<a:ln w="19050"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst>'
    '<a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle><a:effectStyle><a:effectLst/></a:effectStyle>'
    '<a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst>'
    '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill><a:solidFill><a:schemeClr val="phClr"/></a:solidFill>'
    '<a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements>'
    '<a:objectDefaults/><a:extraClrSchemeLst/></a:theme>')

CLRMAP = ('<p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" '
          'accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>')


def rels(entries) -> str:
    body = "".join(f'<Relationship Id="{i}" Type="{REL}/{t}" Target="{tg}"/>' for i, t, tg in entries)
    return HDR + f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{body}</Relationships>'


def write_pptx(path: Path, shapes_xml: str, cx: int, cy: int, title: str) -> None:
    ct = "application/vnd.openxmlformats-officedocument.presentationml"
    content_types = HDR + (
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/ppt/presentation.xml" ContentType="{ct}.presentation.main+xml"/>'
        f'<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="{ct}.slideMaster+xml"/>'
        f'<Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="{ct}.slideLayout+xml"/>'
        f'<Override PartName="/ppt/slides/slide1.xml" ContentType="{ct}.slide+xml"/>'
        '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'
        f'<Override PartName="/ppt/presProps.xml" ContentType="{ct}.presProps+xml"/>'
        f'<Override PartName="/ppt/viewProps.xml" ContentType="{ct}.viewProps+xml"/>'
        f'<Override PartName="/ppt/tableStyles.xml" ContentType="{ct}.tableStyles+xml"/>'
        '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
        '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
        '</Types>')
    root_rels = rels([("rId1", "officeDocument", "ppt/presentation.xml")]).replace(
        "</Relationships>",
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" '
        'Target="docProps/core.xml"/><Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/'
        'relationships/extended-properties" Target="docProps/app.xml"/></Relationships>')
    presentation = HDR + (
        f'<p:presentation {NS} saveSubsetFonts="1"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/>'
        '</p:sldMasterIdLst><p:sldIdLst><p:sldId id="256" r:id="rId2"/></p:sldIdLst>'
        f'<p:sldSz cx="{cx}" cy="{cy}"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>')
    pres_rels = rels([("rId1", "slideMaster", "slideMasters/slideMaster1.xml"), ("rId2", "slide", "slides/slide1.xml"),
                      ("rId3", "theme", "theme/theme1.xml"), ("rId4", "presProps", "presProps.xml"),
                      ("rId5", "viewProps", "viewProps.xml"), ("rId6", "tableStyles", "tableStyles.xml")])
    master = HDR + (
        f'<p:sldMaster {NS}><p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill>'
        f'<a:effectLst/></p:bgPr></p:bg><p:spTree>{EMPTY_TREE}</p:spTree></p:cSld>{CLRMAP}'
        '<p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>'
        '<p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>')
    master_rels = rels([("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml"),
                        ("rId2", "theme", "../theme/theme1.xml")])
    layout = HDR + (
        f'<p:sldLayout {NS} type="blank" preserve="1"><p:cSld name="Blank"><p:spTree>{EMPTY_TREE}</p:spTree>'
        '</p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>')
    layout_rels = rels([("rId1", "slideMaster", "../slideMasters/slideMaster1.xml")])
    slide = HDR + (
        f'<p:sld {NS}><p:cSld name="{escape(title)}"><p:spTree>{EMPTY_TREE}{shapes_xml}</p:spTree></p:cSld>'
        '<p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>')
    slide_rels = rels([("rId1", "slideLayout", "../slideLayouts/slideLayout1.xml")])
    pres_props = HDR + f'<p:presentationPr {NS}/>'
    view_props = HDR + (f'<p:viewPr {NS}><p:normalViewPr><p:restoredLeft sz="15620"/><p:restoredTop sz="94660"/>'
                        '</p:normalViewPr><p:gridSpacing cx="72008" cy="72008"/></p:viewPr>')
    table_styles = HDR + ('<a:tblStyleLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                          'def="{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}"/>')
    core = HDR + (
        '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
        'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
        f'<dc:title>{escape(title)}</dc:title></cp:coreProperties>')
    app = HDR + ('<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
                 '<Application>svg_to_pptx.py</Application><Slides>1</Slides></Properties>')
    parts = {
        "[Content_Types].xml": content_types, "_rels/.rels": root_rels,
        "docProps/core.xml": core, "docProps/app.xml": app,
        "ppt/presentation.xml": presentation, "ppt/_rels/presentation.xml.rels": pres_rels,
        "ppt/slideMasters/slideMaster1.xml": master, "ppt/slideMasters/_rels/slideMaster1.xml.rels": master_rels,
        "ppt/slideLayouts/slideLayout1.xml": layout, "ppt/slideLayouts/_rels/slideLayout1.xml.rels": layout_rels,
        "ppt/slides/slide1.xml": slide, "ppt/slides/_rels/slide1.xml.rels": slide_rels,
        "ppt/theme/theme1.xml": THEME, "ppt/presProps.xml": pres_props, "ppt/viewProps.xml": view_props,
        "ppt/tableStyles.xml": table_styles,
    }
    for name, data in parts.items():
        ET.fromstring(data.encode("utf-8"))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", parts.pop("[Content_Types].xml"))
        for name, data in parts.items():
            z.writestr(name, data)


def convert_svg(svg: str, out: Path, width_cm: float, title: str) -> int:
    root = ET.fromstring(svg)
    vb = [float(v) for v in root.get("viewBox").split()]
    conv = Converter(vb[2], vb[3], width_cm)
    shapes = conv.convert(svg)
    write_pptx(out, shapes, conv.slide_cx, conv.slide_cy, title)
    return len(conv.items)


def main() -> None:
    import render_multiagent_figure1 as fig14
    import render_system_figure1 as fig13

    fig13.build_svg(fig13.load_data())
    raw13 = "\n".join(fig13.els)
    n13 = convert_svg(raw13, OUT / f"{fig13.STEM}.pptx", fig13.WIDTH_CM, "Multi-agent research system overview")
    fig14.build_svg()
    raw14 = "\n".join(fig14.els)
    n14 = convert_svg(raw14, OUT / f"{fig14.STEM}.pptx", fig14.WIDTH_CM, "Agents of the research system")
    print(f"wrote {fig13.STEM}.pptx ({n13} objects), {fig14.STEM}.pptx ({n14} objects)")


if __name__ == "__main__":
    main()
