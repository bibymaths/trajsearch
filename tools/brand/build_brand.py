"""Build the trajsearch brand assets in docs/assets/brand/.

The palette and tile follow the other bibymaths packages (noisecov): navy rounded
tile with a faint grid, copper accent, orange-to-red gradient for the key element,
teal and blue for secondary data. Text is converted to outlines so the SVGs look
the same everywhere without the font installed.

Requirements: fontTools, Pillow, ``rsvg-convert`` on PATH, and Noto Sans
(Regular, SemiBold, Bold) TTFs. Pass the font directory with ``--fonts``.

    python tools/brand/build_brand.py --fonts /path/to/noto
"""

from __future__ import annotations

import argparse
import io
import math
import subprocess
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image

NAVY = "#1f2a44"
GRID = "#34415f"
COPPER = "#c4692f"
COPPER_EDGE = "#8f4a22"
ORANGE = "#ff9f1c"
RED = "#e71d36"
TEAL = "#2ec4b6"
BLUE = "#3a8fd6"
SLATE = "#8fa3c7"
INK_MUTED = "#56648a"
PAPER = "#e8ecf4"

OUT = Path(__file__).resolve().parents[2] / "docs" / "assets" / "brand"


# ---------------------------------------------------------------- text outlines
class Fonts:
    def __init__(self, directory: Path) -> None:
        self.faces = {
            weight: TTFont(directory / f"NotoSans-{weight}.ttf")
            for weight in ("Regular", "SemiBold", "Bold")
        }

    def path(self, text: str, x: float, y: float, size: float, weight: str = "Bold") -> str:
        """Return SVG path data for ``text`` with its baseline starting at ``(x, y)``."""
        font = self.faces[weight]
        glyphs = font.getGlyphSet()
        cmap = font.getBestCmap()
        scale = size / font["head"].unitsPerEm
        pen = SVGPathPen(glyphs)
        cursor = x
        for char in text:
            name = cmap[ord(char)]
            glyph = glyphs[name]
            glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, cursor, y)))
            cursor += glyph.width * scale
        return pen.getCommands()

    def width(self, text: str, size: float, weight: str = "Bold") -> float:
        font = self.faces[weight]
        glyphs = font.getGlyphSet()
        cmap = font.getBestCmap()
        return sum(glyphs[cmap[ord(c)]].width for c in text) * size / font["head"].unitsPerEm


# ---------------------------------------------------------------- curve helpers
def smooth(points: list[tuple[float, float]]) -> str:
    """Catmull-Rom spline through ``points`` as cubic Bézier path data."""
    d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    for i in range(len(points) - 1):
        p0 = points[max(i - 1, 0)]
        p1, p2 = points[i], points[i + 1]
        p3 = points[min(i + 2, len(points) - 1)]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p2[0]:.1f} {p2[1]:.1f}"
    return d


def query_shape(t: float) -> float:
    """A single smooth bump with a shallow dip: the query trajectory, in [-1, 1]."""
    return math.exp(-(((t - 0.42) / 0.16) ** 2)) - 0.35 * math.exp(-(((t - 0.8) / 0.12) ** 2))


def background_shape(t: float, k: int) -> float:
    """Deterministic distractor trajectories (sums of sines)."""
    phase = 1.7 * k
    return 0.55 * math.sin(2 * math.pi * (1.1 + 0.23 * k) * t + phase) + 0.25 * math.sin(
        2 * math.pi * (2.7 + 0.31 * k) * t + 2 * phase
    )


def sample(fn, x0: float, x1: float, yc: float, amp: float, n: int = 13):
    return [(x0 + (x1 - x0) * i / (n - 1), yc - amp * fn(i / (n - 1))) for i in range(n)]


def match_shape(t: float) -> float:
    return 0.92 * query_shape(t - 0.05)


GRADIENT = (
    '<linearGradient id="{id}" x1="0" y1="0" x2="1" y2="0">'
    f'<stop offset="0" stop-color="{ORANGE}"/><stop offset="1" stop-color="{RED}"/>'
    "</linearGradient>"
)
GRID_PATH = "M64 0V512M0 64H512M256 0V512M0 256H512M448 0V512M0 448H512M0 0L512 512M512 0L0 512"


# ---------------------------------------------------------------- the mark
def mark(prefix: str, *, detail: bool = True) -> str:
    """The 512x512 mark: a copper lens over trajectories, the query in the gradient."""
    cx, cy, r = 222.0, 222.0, 146.0
    inner = r - 17
    parts = [
        "<defs>",
        GRADIENT.format(id=f"{prefix}-q"),
        f'<clipPath id="{prefix}-tile"><rect width="512" height="512" rx="104"/></clipPath>',
        f'<clipPath id="{prefix}-lens"><circle cx="{cx}" cy="{cy}" r="{inner}"/></clipPath>',
        "</defs>",
        f'<g clip-path="url(#{prefix}-tile)"><rect width="512" height="512" fill="{NAVY}"/>',
    ]
    if detail:
        parts.append(f'<path d="{GRID_PATH}" stroke="{GRID}" stroke-width="3" fill="none"/>')
    parts.append("</g>")
    # handle, drawn under the ring
    a = math.radians(45)
    hx0, hy0 = cx + (r - 4) * math.cos(a), cy + (r - 4) * math.sin(a)
    hx1, hy1 = 432.0, 432.0
    width = 54 if detail else 64
    parts.append(
        f'<path d="M{hx0:.1f} {hy0:.1f}L{hx1} {hy1}" stroke="{COPPER_EDGE}" '
        f'stroke-width="{width + 12}" stroke-linecap="round"/>'
        f'<path d="M{hx0:.1f} {hy0:.1f}L{hx1} {hy1}" stroke="{COPPER}" '
        f'stroke-width="{width}" stroke-linecap="round"/>'
    )
    # lens: copper ring around a navy glass
    ring = 30 if detail else 40
    parts.append(
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{NAVY}" stroke="{COPPER_EDGE}" '
        f'stroke-width="{ring + 12}"/>'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="{COPPER}" '
        f'stroke-width="{ring}"/>'
    )
    x0, x1 = cx - inner - 10, cx + inner + 10
    amp = 78.0
    parts.append(f'<g clip-path="url(#{prefix}-lens)" fill="none" stroke-linecap="round">')
    if detail:
        for k in range(5):
            pts = sample(lambda t, k=k: background_shape(t, k), x0, x1, cy + 8, amp * 0.85)
            parts.append(
                f'<path d="{smooth(pts)}" stroke="{SLATE}" stroke-opacity="0.38" stroke-width="7"/>'
            )
    match = sample(match_shape, x0, x1, cy + (36 if detail else 44), amp)
    match_width = 12 if detail else 22
    parts.append(f'<path d="{smooth(match)}" stroke="{TEAL}" stroke-width="{match_width}"/>')
    query = sample(query_shape, x0, x1, cy + 18, amp)
    query_width = 16 if detail else 26
    parts.append(
        f'<path d="{smooth(query)}" stroke="url(#{prefix}-q)" stroke-width="{query_width}"/>'
    )
    if detail:
        for x, y in query[2:-2:2]:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="#ffffff" '
                f'stroke="{NAVY}" stroke-width="4"/>'
            )
    parts.append("</g>")
    return "".join(parts)


def svg(width: float, height: float, body: str, label: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}" height="{height:g}" '
        f'viewBox="0 0 {width:g} {height:g}" role="img" aria-label="{label}">'
        f"<title>{label}</title>{body}</svg>\n"
    )


def wordmark(fonts: Fonts, *, dark: bool) -> str:
    title_color = PAPER if dark else NAVY
    sub_color = SLATE if dark else INK_MUTED
    body = f'<g transform="scale(0.328125)">{mark("w")}</g>'
    body += f'<path d="{fonts.path("trajsearch", 202, 100, 88, "Bold")}" fill="{title_color}"/>'
    subtitle = "Trajectory search with exact Fréchet reranking"
    body += f'<path d="{fonts.path(subtitle, 204, 142, 29, "SemiBold")}" fill="{sub_color}"/>'
    width = 204 + fonts.width(subtitle, 29, "SemiBold") + 8
    return svg(round(max(width, 202 + fonts.width("trajsearch", 88) + 8)), 168, body, "trajsearch")


# ---------------------------------------------------------------- README figure
def pipeline(fonts: Fonts, *, dark: bool) -> str:
    """Four-stage schematic of the method, for the README and docs home page."""
    card_fill = NAVY if dark else "#f4f6fb"
    card_edge = GRID if dark else "#d5dbe8"
    title_color = PAPER if dark else NAVY
    sub_color = SLATE if dark else INK_MUTED
    faint = SLATE
    width, height = 1200, 330
    cw, ch, gap, top = 252, 300, 64, 15
    left = (width - (4 * cw + 3 * gap)) / 2
    p = "pl-dark" if dark else "pl-light"
    out = ["<defs>", GRADIENT.format(id=f"{p}-q")]
    for i in range(4):
        x = left + i * (cw + gap)
        out.append(
            f'<clipPath id="{p}-c{i}"><rect x="{x + 18}" y="{top + 18}" '
            f'width="{cw - 36}" height="150" rx="10"/></clipPath>'
        )
    out.append("</defs>")
    titles = [
        ("Database", "N trajectories, any length"),
        ("FAISS retrieval", "candidate_k nearest in L2"),
        ("Exact rerank", "discrete Fréchet on the pool"),
        ("Top-k matches", "exact within the pool"),
    ]
    for i, (title, sub) in enumerate(titles):
        x = left + i * (cw + gap)
        out.append(
            f'<rect x="{x}" y="{top}" width="{cw}" height="{ch}" rx="18" '
            f'fill="{card_fill}" stroke="{card_edge}" stroke-width="2"/>'
        )
        tw = fonts.width(title, 24, "Bold")
        out.append(
            f'<path d="{fonts.path(title, x + (cw - tw) / 2, top + 220, 24, "Bold")}" '
            f'fill="{title_color}"/>'
        )
        sw = fonts.width(sub, 16, "Regular")
        out.append(
            f'<path d="{fonts.path(sub, x + (cw - sw) / 2, top + 252, 16, "Regular")}" '
            f'fill="{sub_color}"/>'
        )
        if i < 3:
            ax = x + cw + 14
            ay = top + 110
            out.append(
                f'<path d="M{ax} {ay}H{ax + gap - 34}" stroke="{COPPER}" stroke-width="6" '
                f'stroke-linecap="round"/><path d="M{ax + gap - 44} {ay - 11}L{ax + gap - 28} '
                f'{ay}L{ax + gap - 44} {ay + 11}" fill="none" stroke="{COPPER}" stroke-width="6" '
                f'stroke-linecap="round" stroke-linejoin="round"/>'
            )
    x0s = [left + i * (cw + gap) + 18 for i in range(4)]
    yc, amp = top + 98, 52

    def curves(i: int, ks, opacity: float, color: str, w: float) -> None:
        for k in ks:
            pts = sample(lambda t, k=k: background_shape(t, k), x0s[i], x0s[i] + cw - 36, yc, amp)
            out.append(
                f'<path d="{smooth(pts)}" stroke="{color}" stroke-opacity="{opacity}" '
                f'stroke-width="{w}" fill="none"/>'
            )

    # 1: many distractors
    out.append(f'<g clip-path="url(#{p}-c0)">')
    curves(0, range(12), 0.55, faint, 2.5)
    q = sample(query_shape, x0s[0], x0s[0] + cw - 36, yc + 10, amp)
    out.append("</g>")
    # 2: the same pool, candidates highlighted
    out.append(f'<g clip-path="url(#{p}-c1)">')
    curves(1, range(12), 0.25, faint, 2.5)
    for k in range(4):
        pts = sample(
            lambda t, k=k: query_shape(t + 0.04 * (k - 1.5)) * (0.75 + 0.1 * k) + 0.12 * (k - 1.5),
            x0s[1],
            x0s[1] + cw - 36,
            yc + 10,
            amp,
        )
        out.append(f'<path d="{smooth(pts)}" stroke="{BLUE}" stroke-width="3.5" fill="none"/>')
    out.append("</g>")
    # 3: DP grid with a monotone path
    gx, gy, n, cell = x0s[2] + 33, top + 26, 7, 20
    path_cells = [(0, 0), (1, 1), (1, 2), (2, 3), (3, 3), (4, 4), (5, 5), (6, 6)]
    for r_ in range(n):
        for c_ in range(n):
            on = (r_, c_) in path_cells
            fill = f"url(#{p}-q)" if on else ("none")
            out.append(
                f'<rect x="{gx + c_ * cell}" y="{gy + r_ * cell}" width="{cell - 3}" '
                f'height="{cell - 3}" rx="3" fill="{fill}" stroke="{faint}" '
                f'stroke-opacity="{0 if on else 0.5}" stroke-width="1.5"/>'
            )
    # 4: query and its matches
    out.append(f'<g clip-path="url(#{p}-c3)" fill="none" stroke-linecap="round">')
    for k, opacity in ((1, 0.55), (2, 1.0)):
        pts = sample(
            lambda t, k=k: query_shape(t - 0.02 * k) * (1 - 0.06 * k) + 0.05 * k,
            x0s[3],
            x0s[3] + cw - 36,
            yc + 10,
            amp,
        )
        out.append(
            f'<path d="{smooth(pts)}" stroke="{TEAL}" stroke-opacity="{opacity}" stroke-width="4"/>'
        )
    q = sample(query_shape, x0s[3], x0s[3] + cw - 36, yc + 10, amp)
    out.append(f'<path d="{smooth(q)}" stroke="url(#{p}-q)" stroke-width="5"/>')
    for x, y in q[1:-1:2]:
        out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#ffffff" stroke="{NAVY}" '
            f'stroke-width="2"/>'
        )
    out.append("</g>")
    return svg(width, height, "".join(out), "trajsearch: FAISS candidates, exact Fréchet rerank")


def social(fonts: Fonts) -> str:
    """1280x640 card for the GitHub social preview."""
    body = '<rect width="1280" height="640" fill="#141c30"/>'
    body += f'<g transform="translate(88 130) scale(0.7421875)">{mark("s")}</g>'
    body += f'<path d="{fonts.path("trajsearch", 540, 300, 124, "Bold")}" fill="{PAPER}"/>'
    tagline = ("Search millions of trajectories:", "FAISS candidates, exact Fréchet")
    for i, line in enumerate(tagline):
        body += f'<path d="{fonts.path(line, 546, 382 + 54 * i, 40, "SemiBold")}" fill="{SLATE}"/>'
    return svg(1280, 640, body, "trajsearch")


# ---------------------------------------------------------------- export
def render(svg_text: str, size: tuple[int, int]) -> Image.Image:
    data = subprocess.run(
        ["rsvg-convert", "-w", str(size[0]), "-h", str(size[1]), "-f", "png"],
        input=svg_text.encode(),
        capture_output=True,
        check=True,
    ).stdout
    return Image.open(io.BytesIO(data)).convert("RGBA")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fonts", type=Path, required=True, help="directory with NotoSans-*.ttf")
    args = parser.parse_args()
    fonts = Fonts(args.fonts)
    OUT.mkdir(parents=True, exist_ok=True)

    logo = svg(512, 512, mark("m"), "trajsearch")
    favicon = svg(512, 512, mark("f", detail=False), "trajsearch")
    files = {
        "logo.svg": logo,
        "favicon.svg": favicon,
        "wordmark-light.svg": wordmark(fonts, dark=False),
        "wordmark-dark.svg": wordmark(fonts, dark=True),
        "pipeline-light.svg": pipeline(fonts, dark=False),
        "pipeline-dark.svg": pipeline(fonts, dark=True),
    }
    for name, text in files.items():
        (OUT / name).write_text(text, encoding="utf-8")

    render(logo, (512, 512)).save(OUT / "logo-512.png")
    render(logo, (180, 180)).save(OUT / "apple-touch-icon.png")
    render(social(fonts), (1280, 640)).convert("RGB").save(OUT / "social-preview.png")
    icon_sizes = [(16, 16), (32, 32), (48, 48), (64, 64)]
    big = render(favicon, (256, 256))
    big.save(OUT / "favicon.ico", sizes=icon_sizes)
    print(f"wrote {len(files) + 4} files to {OUT}")


if __name__ == "__main__":
    main()
