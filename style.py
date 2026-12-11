# SPDX-License-Identifier: GPL-3.0-or-later
"""Figure and table style: type, colors, sizes, number formats and the three-rule table."""
import csv
import logging
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

WIDTH = {"single": 3.5, "full": 7.2, "landscape": 9.5}   # printed widths, inches
SIZE = {"tick": 10, "label": 11, "panel": 12, "legend": 10, "note": 9, "table": 9.5}   # points at the printed size

INK = "#000000"            # text, axis lines and ticks
GRID = "#e5e5e5"           # lines with a meaning: band edges, separators
REF = "#8c8c8c"            # zero and chance lines
LLM = "#0072B2"            # language-model rating of the note
SURVEY = "#595959"         # self-report survey
BAND_ALPHA = 0.20          # confidence bands
GROUPS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9"]   # groups within a panel, in this order
MINUS = "−"
CONTROLS = "controlling for baseline survey + covariates"
DEMOGRAPHICS = "controlling for demographics"


def apply() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "font.size": SIZE["tick"],
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK,
        "axes.titlesize": SIZE["panel"], "axes.titleweight": "bold", "axes.titlepad": 8,
        "axes.labelsize": SIZE["label"], "axes.labelweight": "bold",
        "xtick.labelsize": SIZE["tick"], "ytick.labelsize": SIZE["tick"],
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "axes.axisbelow": True,
        "legend.fontsize": SIZE["legend"], "legend.frameon": False, "legend.handlelength": 1.6,
        "lines.linewidth": 1.8, "lines.markersize": 6, "errorbar.capsize": 0,
        "figure.facecolor": "white", "savefig.facecolor": "white", "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def size(width: str = "full", aspect: float = 0.6) -> tuple[float, float]:
    """(width, height) in inches at the printed size; aspect = height / width."""
    return WIDTH[width], WIDTH[width] * aspect


def save(fig, out) -> None:
    """<out>.pdf and <out>.png (300 dpi); closes the figure."""
    out = Path(out).with_suffix("")
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)


def zero_line(ax, value: float = 0, axis: str = "y") -> None:
    (ax.axhline if axis == "y" else ax.axvline)(value, color=REF, lw=0.9, zorder=1)


def r(value, digits: int = 2) -> str:
    """.42, −.08: no leading zero, a true minus sign, an en dash when missing."""
    if value is None or not np.isfinite(value):
        return "–"
    text = f"{value:.{digits}f}"
    if float(text) == 0:
        text = text.lstrip("-")
    if abs(value) < 1:
        text = text.replace("0.", ".", 1)
    return text.replace("-", MINUS)


def fixed(value, digits: int = 0) -> str:
    """Rounded once, half up, with thousands separators: 69.47 -> '69', 2.5 -> '3'; '–' when missing."""
    try:
        missing = not np.isfinite(float(value))
    except (TypeError, ValueError):
        missing = True
    if missing:
        return "\u2013"
    exact = Decimal(f"{value:.9f}").quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
    return f"{exact:,f}"


def p(value) -> str:
    """Three decimals without the leading zero; <.001 below that."""
    if value is None or not np.isfinite(value):
        return "–"
    return "<.001" if value < .001 else f"{value:.3f}".lstrip("0")


def p_text(value) -> str:
    """'p = .024' or 'p < .001'."""
    text = p(value)
    return f"p < {text[1:]}" if text.startswith("<") else f"p = {text}"


def ci(lo, hi, digits: int = 2) -> str:
    return f"{r(lo, digits)} to {r(hi, digits)}"


def r_ticks(ax, lo: float, hi: float, step: float = 0.2, axis: str = "x") -> None:
    """Ticks every `step` from lo to hi, written as .2, .4 (0 as 0)."""
    ticks = np.round(np.arange(np.ceil(lo / step - 1e-9) * step, hi + 1e-9, step), 2)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(lambda v, _: r(v, 1) if abs(v) > 1e-9 else "0")


def sublabel(fig, label, text: str) -> None:
    """A regular-weight second line under a bold axis label; call after tight_layout."""
    fig.canvas.draw()
    box = label.get_window_extent().transformed(fig.transFigure.inverted())
    fig.text((box.x0 + box.x1) / 2, box.y0 - 0.004, text, ha="center", va="top", fontsize=SIZE["legend"])


def table(rows: list[list[str]], header: list[str], out, widths: list[float] | None = None,
          bold: set[int] = frozenset(), width: str = "full") -> None:
    """Three-rule table as PDF and PNG, and its cells as <out>_data.csv. First column left, the rest right; rows in
    `bold` (0-based) are group headings; each three leading spaces in a first cell indent it one level. Refuses a
    cell wider than its column."""
    ncol = len(header)
    widths = widths or [0.34] + [0.66 / (ncol - 1)] * (ncol - 1)
    head_lines = max(h.count("\n") + 1 for h in header)
    line = SIZE["table"] * 1.75 / 72
    height = line * (len(rows) + 0.6 * head_lines + 0.6) + 0.06
    fig = plt.figure(figsize=(WIDTH[width], height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(height, 0)
    ax.axis("off")
    xs = np.cumsum([0, *widths[:-1]])
    texts = []
    y = 0.02
    ax.plot([0, 1], [y, y], color=INK, lw=1.1)
    head = line * 0.6 * head_lines + line * 0.3
    for x, w, text in zip(xs, widths, header):
        texts.append((x, w, ax.text(x + w - 0.008 if x else 0, y + head / 2, text, ha="right" if x else "left",
                                    va="center_baseline", fontsize=SIZE["table"], fontweight="bold", linespacing=1.1,
                                    multialignment="right" if x else "left")))
    y += head
    ax.plot([0, 1], [y, y], color=INK, lw=0.6)
    for k, row in enumerate(rows):
        yy = y + line * (k + 0.5) + line * 0.15
        for x, w, text in zip(xs, widths, row):
            indent = 0.02 * ((len(text) - len(text.lstrip(" "))) // 3) if not x else 0
            texts.append((x, w, ax.text(x + w - 0.008 if x else indent, yy, text if x else text.strip(),
                                        ha="right" if x else "left", va="center_baseline", fontsize=SIZE["table"],
                                        fontweight="bold" if k in bold else "normal")))
    y += line * len(rows) + line * 0.3
    ax.plot([0, 1], [y, y], color=INK, lw=1.1)
    renderer = fig.canvas.get_renderer()
    for x, w, text in texts:
        left, right = ax.transData.inverted().transform(text.get_window_extent(renderer))[:, 0]
        if (left < x if x else right > w) and text.get_text():
            plt.close(fig)
            raise ValueError(f"{Path(out).name}: {text.get_text()!r} is wider than its column")
    save(fig, out)
    with open(Path(out).parent / f"{Path(out).stem}_data.csv", "w", newline="") as f:
        csv.writer(f).writerows([[c.replace("\n", " ") for c in header], *[[c.strip() for c in row] for row in rows]])


def stack(results: Path, names: list[str], name: str) -> None:
    """PNGs one above the other with A, B, ... at the top left, as one PNG and PDF."""
    images = [plt.imread(results / f"{n}.png") for n in names]
    margin, gap = int(0.3 * 300), int(0.15 * 300)
    w = max(i.shape[1] for i in images) + margin
    h = sum(i.shape[0] for i in images) + gap * (len(images) - 1)
    fig = plt.figure(figsize=(w / 300, h / 300))
    y = h
    for k, image in enumerate(images):
        ih, iw = image.shape[:2]
        ax = fig.add_axes([margin / w, (y - ih) / h, iw / w, ih / h])
        ax.imshow(image, interpolation="none")
        ax.axis("off")
        fig.text(0.0, y / h, "ABCDEFGH"[k], ha="left", va="top", fontsize=SIZE["panel"] + 2, fontweight="bold")
        y -= ih + gap
    fig.savefig(results / f"{name}.png", dpi=300, bbox_inches=None)
    fig.savefig(results / f"{name}.pdf", bbox_inches=None)
    plt.close(fig)
