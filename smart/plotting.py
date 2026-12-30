"""Vector labels, reference contours and native-grid overlays for Figures 5 and 6."""

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas


def rgb(color):
    return np.array(list(bytes.fromhex(color.lstrip("#"))))


def overlay(image, mask, color):
    result = image.copy()
    result[mask] = np.rint(0.16 * image[mask] + 0.84 * rgb(color))
    return result


class Panel:
    """Drawing coordinates are in points from the upper-left corner."""

    def __init__(self, path, width, height):
        self.canvas = Canvas(str(path), pagesize=(width, height), invariant=1)
        self.canvas.setTitle("SmaRT | Whole tumor segmentation")
        self.height = height

    def text(self, x, y, text, size=13, color="#151719", angle=0, bold=True):
        c = self.canvas
        c.saveState()
        c.setFillColor(HexColor(color))
        c.setFont("Times-Bold" if bold else "Times-Roman", size)
        c.translate(x, self.height - y)
        c.rotate(angle)
        c.drawCentredString(0, -size * 0.32, text)
        c.restoreState()

    def line(self, x, y, u, v, color="#435566", width=0.85, dash=False):
        c = self.canvas
        c.setStrokeColor(HexColor(color))
        c.setLineWidth(width)
        c.setDash([3, 3] if dash else [])
        c.line(x, self.height - y, u, self.height - v)

    def rect(self, x, y, w, h, color):
        self.canvas.setFillColor(HexColor(color))
        self.canvas.rect(x, self.height - y - h, w, h, stroke=0, fill=1)

    def image(self, x, y, array, width, height=None):
        height = width if height is None else height
        src = ImageReader(Image.fromarray(array))
        self.canvas.drawImage(src, x, self.height - y - height, width, height)


def plot_errors(path, flair, reference, panels, colors):
    page = Panel(path, 779, 327)
    pixels = flair[flair != 0].astype(float)
    lo, hi = np.percentile(pixels, (0.15, 99.95)) if pixels.size else (0, 1)
    scaled = np.clip((flair.astype(float) - lo) / max(hi - lo, 1e-12), 0, 1)
    gray = np.where(flair == 0, 0, scaled * 245 + 8)
    background = np.repeat(gray[..., None], 3, axis=-1).astype(np.uint8)
    magenta = "#F03BDF"
    for row, (method, (pred, overlays)) in enumerate(panels.items()):
        top = 24 + row * 139
        page.text(11, top + 59, "WT reference" if row else "FLAIR", 15, angle=90)
        page.text(769, top + 59, method, 16, angle=-90)
        left = overlay(background, reference, "#FFFFFF") if row else background
        page.image(25, top, left, 119)
        page.image(147, top, overlay(background, pred, magenta), 119)
        if not row:
            page.text(206.5, 11, "WT prediction", 16)
        for i, (threshold, regions, counts) in enumerate(overlays):
            x = 269 + 122 * i
            if not row:
                page.text(x + 59.5, 11, f"Threshold {threshold}", 16)
            panel = background.copy()
            for region, mask in regions.items():
                panel[mask] = rgb(colors[region])
            page.image(x, top, panel, 119)
            page.text(
                x + 59.5,
                top + 128,
                f"FN {counts['FN']}    FP {counts['FP']}",
                12.6,
                bold=False,
            )
    for label, x, offset, color in [
        ("Prediction", 164, 59, magenta),
        ("TP", 298, 34, colors["TP"]),
        ("FN", 386, 34, colors["FN"]),
        ("FP", 474, 34, colors["FP"]),
        ("Uncertain", 562, 56, colors["uncertain"]),
    ]:
        page.rect(x, 308, 20, 10, color)
        page.text(x + offset, 313, label, 15)
    page.canvas.save()


def heat(prob):
    colors = np.array(
        [
            rgb(c)
            for c in (
                "181137",
                "3C3584",
                "245E9B",
                "18868C",
                "299E89",
                "5CB560",
                "F8B42E",
            )
        ]
    )
    return (
        np.stack([np.interp(prob, np.linspace(0, 1, len(colors)), c) for c in colors.T], -1)
        .round()
        .astype(np.uint8)
    )


def plot_calibration(path, reference, panels, report, count):
    page = Panel(path, 382, 478)
    size = 118
    step = size / 64
    for i, (label, prob) in enumerate(panels.items()):
        x, y = 6 + 126 * (i % 3), 23 + 142 * (i // 3)
        page.text(x + size / 2, y - 12, label, 13.3)
        page.image(x, y, heat(prob), size)
        for v, u in np.argwhere(reference):
            for dv, du in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                if 0 <= v + dv < 64 and 0 <= u + du < 64 and reference[v + dv, u + du]:
                    continue
                px, py = x + (u + (du > 0)) * step, y + (v + (dv > 0)) * step
                page.line(
                    px,
                    py,
                    px + (du == 0) * step,
                    py + (dv == 0) * step,
                    "#FFFFFF",
                    0.97,
                )
    page.text(51, 299, "WT probability", 13)
    page.image(103, 294, heat(np.linspace(0, 1, 300)[None, :]), 143, 9)
    for t in (0, 0.5, 1):
        page.text(103 + 143 * t, 311, f"{t:g}", 12, bold=False)
    page.rect(263, 292, 18, 12, "#292454")
    page.line(264, 298, 280, 298, "#FFFFFF", 1.1)
    page.text(328, 298, "WT reference")
    page.line(5, 323, 377, 323, "#9DA7B1", 0.6)
    for t in (0, 0.5, 1):
        x, y = 46 + 146 * t, 438 - 102 * t
        page.line(46, y, 192, y, "#C4CBD2", 0.4)
        page.line(x, 438, x, 336, "#C4CBD2", 0.4)
        page.text(x, 448, f"{t:g}", 12, bold=False)
        page.text(34, y, f"{t:g}", 12, bold=False)
    page.line(46, 438, 192, 438)
    page.line(46, 438, 46, 336)
    page.line(46, 438, 192, 336, "#616C78", 0.95, True)
    page.text(11, 387, "Observed fraction", 12.7, angle=90)
    page.text(119, 466, "Predicted WT probability", 12.7)
    page.text(293, 343, f"Calibration, {count} volumes", 13.4)
    page.text(294, 370, "ECE")
    page.text(350, 370, "Brier")
    page.line(207, 380, 378, 380, "#93A2B2", 0.5)
    for i, (method, color) in enumerate([("NoTTA", "#A44512"), ("SmaRT", "#006099")]):
        row = report[method]
        points = [
            (46 + u * 146, 438 - v * 102) for u, v in zip(row["x"], row["y"]) if u is not None
        ]
        for j, point in enumerate(points[1:]):
            page.line(*points[j], *point, color, 1.25)
        y = 395 + 24 * i
        for x, yy in points + [(218, y)]:
            if i == 0:
                page.rect(x - 2, yy - 2, 4, 4, color)
            else:
                page.canvas.setFillColor(HexColor(color))
                page.canvas.circle(x, page.height - yy, 2.1, stroke=0, fill=1)
        page.text(247, y, method, 12.8, color)
        page.text(294, y, format(row["ece"], ".4f"), 13, bold=False)
        page.text(350, y, format(row["brier"], ".4f"), 13, bold=False)
    page.line(207, 435, 378, 435, "#93A2B2", 0.5)
    page.line(210, 455, 233, 455, "#616C78", 0.95, True)
    page.text(298, 455, "Perfect calibration", 12.6, bold=False)
    page.canvas.save()
