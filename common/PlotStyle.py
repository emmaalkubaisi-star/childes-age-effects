# PlotStyle.py
"""One look for every plot: colours, fonts, page size, the grid of panels, and small drawing helpers."""
from __future__ import annotations

import textwrap

import matplotlib

matplotlib.use("Agg")                     # draw to files only, never open windows

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from statsmodels.nonparametric.smoothers_lowess import lowess


class PlotStyle:
    """Colours and layout shared by all plots, so every report looks the same.
    It also makes the grid of one panel per corpus."""

    PAGE = (11.69, 8.27)                  # A4 landscape, in inches
    INK = "#0b0b0b"                       # titles and numbers
    INK2 = "#52514e"                      # axis labels and notes
    MUTED = "#a9a8a3"                     # the many small things: single samples, one line per child
    GRID = "#e6e5e1"
    MAIN = "#2a78d6"                      # the thing to look at: trend lines, child means
    FLAG = "#e34948"                      # outliers
    # correlation colours: red = falls with age, grey = no change, blue = rises with age
    DIVERGING = LinearSegmentedColormap.from_list("rq1_div", ["#e34948", "#f0efec", "#2a78d6"])
    # one-hue ramp for amounts (light = low, dark = high)
    SEQUENTIAL = LinearSegmentedColormap.from_list("rq1_seq", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    PANEL_COLS = 3                        # panels per row in panel_grid()

    @classmethod
    def apply(cls) -> None:
        """Set the look of every plot drawn after this call: font, sizes, colours of text and lines, grid, no top and
        right frame lines, white background."""
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
            "axes.labelcolor": cls.INK2, "axes.edgecolor": cls.MUTED, "axes.linewidth": 0.6,
            "xtick.color": cls.INK2, "ytick.color": cls.INK2, "axes.grid": True, "grid.color": cls.GRID,
            "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
            "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False,
        })

    @classmethod
    def page(cls, title: str, rows: int = 1, cols: int = 1, note: str = ""):
        """A new A4 page with a title, an optional note at the bottom, and a grid of panels.

        Args:
            title: The page title.
            rows: Rows of panels.
            cols: Panels per row.
            note: The note at the bottom ('' for none).

        Returns:
            (fig, axes): the page and a grid of panels (axes[row][col]).
        """
        fig, axes = plt.subplots(rows, cols, figsize=cls.PAGE, squeeze=False)
        fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold", color=cls.INK)
        if note:                          # the note under the plots, broken into lines that fit the page
            fig.text(0.02, 0.012, "\n".join(textwrap.wrap(note, 185)), fontsize=8, color=cls.INK2, va="bottom")
        fig.subplots_adjust(left=0.06, right=0.98, top=0.88, bottom=0.11, hspace=0.45, wspace=0.25)
        return fig, axes

    @classmethod
    def trend(cls, ax, x: list[float], y: list[float], color: str | None = None) -> None:
        """A smooth trend line (LOWESS) through the points, to show curves such as MLU levelling off.

        Args:
            ax: The panel.
            x: The x values.
            y: The y values, in the same order.
            color: The line colour, or None for the main blue.
        """
        if len(x) >= 6 and len(set(x)) >= 4:
            xy = lowess(y, x, frac=0.7, return_sorted=True)
            ax.plot(xy[:, 0], xy[:, 1], color=color or cls.MAIN, linewidth=2)

    @staticmethod
    def hide(ax) -> None:
        """Hide a panel's axes and frame (an empty panel, or a page of text).

        Args:
            ax: The panel.
        """
        ax.axis("off")

    @staticmethod
    def whole_numbers(ax) -> None:
        """Counts on the y axis in whole numbers only (no 0.25 samples).

        Args:
            ax: The panel.
        """
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))

    @classmethod
    def panel_grid(cls, title: str, corpora: list[str], note: str = ""):
        """A page with one panel per corpus, PANEL_COLS per row, plus one spare panel (five corpora -> a 2 x 3
        grid). Returns (fig, {corpus: ax}, spare ax). Use same_limits() so every panel has the same scales.

        Args:
            title: The page title.
            corpora: The corpus names, one panel each, in order.
            note: The note at the bottom ('' for none).

        Returns:
            (fig, {corpus: ax}, the spare panel or None).
        """
        rows = len(corpora) // cls.PANEL_COLS + 1         # enough rows for every corpus and one spare panel
        fig, axes = cls.page(title, rows, cls.PANEL_COLS, note=note)
        flat = list(axes.flat)
        panels = dict(zip(corpora, flat))
        spare = flat[len(corpora)] if len(corpora) < len(flat) else None
        for ax in flat[len(corpora) + 1:]:
            cls.hide(ax)
        return fig, panels, spare

    @staticmethod
    def same_limits(panels: dict, xs: list[float], ys: list[float], pad: float = 0.05) -> None:
        """Give every panel the same x and y range, with a little room around the data, so the corpora can be
        compared by eye.

        Args:
            panels: Corpus name -> panel.
            xs: All x values of all panels.
            ys: All y values of all panels.
            pad: The room around the data, as a share of the range.
        """
        if not xs or not ys:
            return
        for values, setter in ((xs, "set_xlim"), (ys, "set_ylim")):
            lo, hi = min(values), max(values)
            room = (hi - lo) * pad or 1
            for ax in panels.values():
                getattr(ax, setter)(lo - room, hi + room)
