# RQ3Report.py
"""The two RQ3 PDFs, plots only (the numbers and their explanations are in the Excel files): the AIs (step 1) and the
test on real children (step 3). No child names or file names are shown."""
from __future__ import annotations

import datetime
import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from common.PdfReport import PdfReport
from common.PlotStyle import PlotStyle
from rq3.KidevalNorm import KidevalNorm
from rq3.RQ3Data import RQ3Data
from rq3.RQ3Result import RQ3Result

if TYPE_CHECKING:                               # only for the type hints, so this file does not need PyTorch
    from rq3.NormModel import NormModel
    from rq3.SameNetwork import SameNetwork


class RQ3Report(PdfReport):
    """Builds Results\\RQ3_train_ai.pdf (save_ai(), step 1) and Results\\RQ3_test_ai_real.pdf (save_real(), step 3).
    It is a PdfReport (common\\PdfReport.py makes the pages); this class draws them.

    Step 1: 1. the two AIs (mlu-replicate-ai, kideval-engu-toyplay-ai) and KIDEVAL's table (kideval-table), with
    each AI's training samples; 2. and 3. the leave-one-child-out check of each AI; 4. the same-network check: each AI
    with its own version and with the other AI's version.
    Step 3: 1. the test samples against the norms; 2. the mlu-replicate-ai score against the kideval-engu-toyplay-ai
    score; 3. to 5. the five groups by each pair of norms (one page per pair); 6. the same-network check: the RQ3
    result for the main pair and the two pairs that share a network. The same-network pages are drawn only when the
    two AIs chose different versions. Each page has one panel per test corpus
    (CORPUS_COLS per row). The names come from RQ3Result.SCORES.
    """

    LABEL = "RQ3"
    CORPUS_COLS = 4                            # panels per row on the pages with one panel per test corpus
    OURS, KIDEVAL_AI_NAME, TABLE = (RQ3Result.SCORES[k] for k in ("A", "K", "B"))
    KIDEVAL = "#e8871e"          # kideval-table (mlu-replicate-ai is PlotStyle.MAIN)
    KIDEVAL_AI = "#a3218c"       # kideval-engu-toyplay-ai
    CORPUS_COLOURS = ("#8fb8de", "#c9a3d6")    # the two training corpora of mlu-replicate-ai, light
    # a test sample by how its group changes from kideval-engu-toyplay-ai to mlu-replicate-ai: (colour, marker,
    # label); the shape also shows the direction. The plots show yes+ and yes- as + and − (the word 'yes' is left out;
    # the Excel file keeps yes+ and yes-). The labels give no counts: the legend is in one panel only, and each
    # panel's title gives its own counts (title()).
    CHANGE_LOOK = {"no": (PlotStyle.MUTED, "o", "same group"),
                   "yes+": ("#138a6f", "^", f"+: {OURS}'s group higher"),
                   "yes-": (PlotStyle.FLAG, "v", f"−: {OURS}'s group lower")}

    def __init__(self, data: RQ3Data, model: NormModel, kideval_model: NormModel, result: RQ3Result | None = None,
                 same: SameNetwork | None = None):
        """Set up the report; save_ai() or save_real() draws the pages and writes the PDF.

        Args:
            data: The RQ3 data (the training samples; in step 3 also the test samples).
            model: mlu-replicate-ai.
            kideval_model: kideval-engu-toyplay-ai.
            result: The RQ3 result, after run() (step 3 only).
            same: The same-network check, after make() (and in step 3 run_real()).
        """
        super().__init__()
        self.r = result
        self.same = same
        self.data = data
        self.model = model
        self.kideval_model = kideval_model
        self.run_date = datetime.date.today()
        self.label = self.LABEL

    def save_ai(self, path: Path) -> None:
        """Write the PDF of step 1. The file is closed even if a page fails.

        Args:
            path: Where to save the PDF.
        """
        self.label = f"{self.LABEL} step 1, the AIs"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.open(path, self.label)
        try:
            self.norms_page()
            self.check_page(self.model, self.OURS)
            self.check_page(self.kideval_model, self.KIDEVAL_AI_NAME)
            if self.same and not self.same.same_version:
                self.same_norms_page()
        finally:
            self.close()

    def save_real(self, path: Path) -> None:
        """Write the PDF of step 3. The file is closed even if a page fails.

        Args:
            path: Where to save the PDF.
        """
        self.label = f"{self.LABEL} step 3, real test children"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.open(path, self.label)
        try:
            self.test_page()
            self.scores_page()
            for first, second in self.r.COMPARISONS:
                self.groups_page(first, second)
            if self.same and not self.same.same_version:
                self.same_result_page()
        finally:
            self.close()

    def add(self, fig) -> None:
        """PdfReport.add() (the page number), plus the step and the run date at the top right of the page.

        Args:
            fig: The page (a matplotlib figure).
        """
        fig.text(0.98, 0.975, f"{self.label}, run on {self.run_date:%d %b %Y}", ha="right", va="top", fontsize=8,
                 color=PlotStyle.INK2)
        super().add(fig)

    def corpus_page(self, title: str, note: str):
        """A page with one panel per test corpus, CORPUS_COLS per row.

        Args:
            title: The page title.
            note: The note at the bottom.

        Returns:
            (fig, {test corpus: panel}).
        """
        corpora = self.data.corpora
        cols = min(self.CORPUS_COLS, len(corpora))
        rows = math.ceil(len(corpora) / cols)
        fig, axes = PlotStyle.page(title, rows=rows, cols=cols, note=note)
        flat = list(axes.flat)
        for ax in flat[len(corpora):]:
            PlotStyle.hide(ax)
        return fig, dict(zip(corpora, flat))

    # ---- drawing helpers ----
    def draw_norms(self, ax, low: float, high: float, line: bool = False) -> None:
        """Draw the two AIs (mean and ±1 SD) and KIDEVAL's table (band mean and ±1 SD) on one panel.

        Args:
            ax: The panel.
            low: The first age to draw, in months.
            high: The last age to draw, in months.
            line: True to draw the regression line of the training pair (pair C) too.
        """
        ages = np.linspace(low, high, 200)
        for model, colour, name in ((self.model, PlotStyle.MAIN, self.OURS),
                                    (self.kideval_model, self.KIDEVAL_AI, self.KIDEVAL_AI_NAME)):
            mean, sd = model.predict(ages)
            ax.fill_between(ages, mean - sd, mean + sd, color=colour, alpha=0.12, lw=0)
            ax.plot(ages, mean, color=colour, lw=2, label=f"{name} (mean, ±1 SD)")
        if line:
            line_mean, _ = self.model.line(ages)
            ax.plot(ages, line_mean, color=PlotStyle.INK2, lw=1, ls="--",
                    label=f"regression line of pair {self.data.pair.name}")
        first = True
        for band, (k_mean, k_sd, _) in self.data.norm.bands.items():
            start = KidevalNorm.start(band)
            x0, x1 = max(start, low), min(start + KidevalNorm.BAND, high)
            if x0 >= x1:
                continue
            ax.fill_between([x0, x1], k_mean - k_sd, k_mean + k_sd, color=self.KIDEVAL, alpha=0.08, lw=0)
            ax.plot([x0, x1], [k_mean, k_mean], color=self.KIDEVAL, lw=2,
                    label=f"{self.TABLE} (band mean, ±1 SD)" if first else None)
            first = False
        self.band_axis(ax, low, high)
        ax.set_ylabel("MLU (morphemes)")

    @staticmethod
    def band_axis(ax, low: float, high: float) -> None:
        """The age axis in KIDEVAL's 6-month steps: a labelled tick and a dotted line at the start of each band
        (1;6, 2;0, 2;6, 3;0), and a small tick at every month, so it can be seen where in its band a sample is.

        Args:
            ax: The panel.
            low: The first age shown, in months.
            high: The last age shown, in months.
        """
        step = KidevalNorm.BAND
        starts = [m for m in range(math.floor(low) // step * step, math.ceil(high) + 1, step) if low <= m <= high]
        ax.set_xticks(starts, [f"{m // 12};{m % 12}" for m in starts])
        ax.set_xticks(range(math.ceil(low), math.floor(high) + 1), minor=True)
        ax.grid(axis="x", visible=False)
        for m in starts:
            ax.axvline(m, color=PlotStyle.INK2, lw=0.9, ls=":", zorder=1)
        ax.set_xlim(low - 0.3, high + 0.3)
        ax.set_xlabel("age (y;m); dotted line = a KIDEVAL band starts")

    def draw_changes(self, ax, rows: list[dict], x: str, y: str, size: float = 12) -> None:
        """Draw test samples, each with the colour and marker of how its group changes from kideval-engu-toyplay-ai
        to mlu-replicate-ai (CHANGE_LOOK).

        Args:
            ax: The panel.
            rows: The test samples (rows of RQ3Result).
            x: The row key for the x axis, e.g. 'age'.
            y: The row key for the y axis, e.g. 'mlu'.
            size: The marker size.
        """
        key = self.r.key("A", "K")
        for change, (colour, marker, label) in self.CHANGE_LOOK.items():
            pts = [r for r in rows if r[key] == change]
            ax.scatter([r[x] for r in pts], [r[y] for r in pts], s=size if change == "no" else size + 6,
                       color=colour, marker=marker, lw=0, label=label, zorder=3)

    def place_legend(self, panels: dict, x: str, y: str, fontsize: float) -> None:
        """Put the legend in the upper-left corner of the panel where it hides the fewest test samples (the first such
        panel when several tie). Call it after every panel has its axis limits.

        Args:
            panels: Test corpus -> its panel.
            x: The row key for the x axis, e.g. 'age'.
            y: The row key for the y axis, e.g. 'mlu'.
            fontsize: The legend's font size.
        """
        for ax in panels.values():
            ax.apply_aspect()                            # an equal-aspect panel gets its final size first
        first = next(iter(panels.values()))
        legend = first.legend(loc="upper left", fontsize=fontsize)
        box = legend.get_window_extent().transformed(first.transAxes.inverted())   # the legend, in panel fractions
        legend.remove()

        def hidden(corpus: str) -> int:
            ax = panels[corpus]
            to_panel = ax.transData + ax.transAxes.inverted()
            points = [to_panel.transform((r[x], r[y])) for r in self.r.rows[corpus]]
            return sum(1 for px, py in points if box.x0 <= px <= box.x1 and box.y0 <= py <= box.y1)

        panels[min(panels, key=hidden)].legend(loc="upper left", fontsize=fontsize)

    def title(self, corpus: str, first: str = "A", second: str = "K") -> str:
        """A panel title: the test corpus and how many samples change group between two norms.

        Args:
            corpus: The test corpus.
            first: The first score.
            second: The second score.

        Returns:
            Three short lines, e.g. 'Howe:', '3 of 16 in a different group' and '+ 2, − 1' (yes+ and yes-).
        """
        n_changed, n = self.r.changed(corpus, first, second)
        moves = self.r.changes(corpus, first, second)
        return (f"{corpus}:\n{n_changed} of {n} in a different group\n"
                f"+ {moves['yes+']}, − {moves['yes-']}")

    def age_range(self) -> tuple[float, float]:
        """The ages of all training samples (and in step 3 the test samples), for the x axis.

        Returns:
            The youngest and the oldest age, in months.
        """
        ages = [s.age for s in self.data.training] + [s.age for s in self.data.kideval_training]
        if self.r is not None:
            ages += [x["age"] for rows in self.r.rows.values() for x in rows]
        return min(ages), max(ages)

    def mlu_top(self) -> float:
        """The top of the MLU axis, the same on the norms page (step 1) and the test page (step 3), so the two pages
        can be compared: 5% above the highest MLU of the training samples of both AIs (and in step 3 of the test
        samples, so that none is cut off).

        Returns:
            The top of the axis, in morphemes.
        """
        mlu = self.data.mlu.name
        values = [s.measures[mlu] for s in self.data.training] + [s.measures["MLU"] for s in self.data.kideval_training]
        if self.r is not None:
            values += [x["mlu"] for rows in self.r.rows.values() for x in rows]
        return max(values + [1.0]) * 1.05

    # ---- the pages ----
    def norms_page(self) -> None:
        """Page 1 of step 1: each AI with its training samples, next to the other AI and KIDEVAL's table."""
        fig, axes = PlotStyle.page(f"The two AIs and {self.TABLE}, with each AI's training samples", cols=2,
                                   note=f"Left: {self.OURS}'s training samples (pair C, the corpora that "
                                        f"replicate). Right: {self.KIDEVAL_AI_NAME}'s training samples (KIDEVAL's "
                                        "pooled database). The same AI and recipe: only the data differ. Blue: "
                                        f"{self.OURS}; purple: {self.KIDEVAL_AI_NAME} (line = expected MLU, band = ±1 "
                                        f"SD; the average of the networks). Orange: {self.TABLE}, KIDEVAL's own table "
                                        "per 6-month band (line = database mean, band = ±1 SD). Dashed: the "
                                        f"regression line of pair {self.data.pair.name}. Age axis: a tick each month; "
                                        "a dotted line where a KIDEVAL "
                                        "band starts.")
        low, high = self.age_range()
        mlu = self.data.mlu.name
        left, right = axes[0][0], axes[0][1]
        for corpus, colour in zip(self.data.pair.corpora, self.CORPUS_COLOURS):
            pts = [s for s in self.data.training if s.corpus == corpus]
            left.scatter([s.age for s in pts], [s.measures[mlu] for s in pts], s=10, color=colour, alpha=0.9, lw=0,
                         label=f"{corpus} ({len(pts)} samples)")
        pts = self.data.kideval_training
        right.scatter([s.age for s in pts], [s.measures["MLU"] for s in pts], s=6, color=PlotStyle.MUTED, alpha=0.6,
                      lw=0, label=f"KIDEVAL's database ({len(pts)} files)")
        self.draw_norms(left, low, high, line=True)
        self.draw_norms(right, low, high)
        top = self.mlu_top()
        for ax, name in ((left, f"{self.OURS}: trained on {' + '.join(self.data.pair.corpora)}"),
                         (right, f"{self.KIDEVAL_AI_NAME}: trained on KIDEVAL's database")):
            ax.set_ylim(0, top)
            ax.set_title(name)
            ax.legend(loc="upper left", fontsize=7)
        self.add(fig)

    def test_page(self) -> None:
        """Page 1 of step 3: each test corpus against the norms, each sample marked by how its group changes."""
        fig, panels = self.corpus_page("The test samples against the norms",
                                       note=f"Each mark is one test sample. Grey dot = the same group with {self.OURS} "
                                            f"as with {self.KIDEVAL_AI_NAME}; green triangle up = +, a higher group "
                                            f"with {self.OURS} (e.g. {self.KIDEVAL_AI_NAME} says low, {self.OURS} "
                                            f"typical); red triangle down = −, a lower group with {self.OURS}. "
                                            f"Blue: {self.OURS}; purple: {self.KIDEVAL_AI_NAME}; orange: {self.TABLE} "
                                            "(line = mean, band = ±1 SD). A dotted line where a KIDEVAL band "
                                            "starts.")
        low, high = self.age_range()
        top = self.mlu_top()                     # the same MLU axis as the norms page of step 1
        for corpus, ax in panels.items():
            self.draw_norms(ax, low, high)
            self.draw_changes(ax, self.r.rows[corpus], "age", "mlu", size=8)
            ax.set_ylim(0, top)
            ax.set_xlabel("")
            ax.set_title(self.title(corpus), fontsize=7.5)
        self.place_legend(panels, "age", "mlu", 5)
        self.add(fig)

    def scores_page(self) -> None:
        """Page 2 of step 3: the mlu-replicate-ai score against the kideval-engu-toyplay-ai score for each test corpus,
        with the 1 and 2 SD lines."""
        fig, panels = self.corpus_page(f"The {self.OURS} score against the {self.KIDEVAL_AI_NAME} score",
                                       note="Each mark is one test sample, marked as on page 1. Dotted lines: the 1 "
                                            "and 2 SD lines (-2, -1, +1 and +2) that make the five groups. Dashed: "
                                            "the same score with "
                                            f"both. Above the dashed line, {self.OURS} gives the sample a higher score "
                                            f"than {self.KIDEVAL_AI_NAME}.")
        values = [v for rows in self.r.rows.values() for x in rows for v in (x["A"], x["K"])]
        lim = max(3.0, float(np.ceil(max(abs(v) for v in values)))) if values else 3.0
        for corpus, ax in panels.items():
            self.draw_changes(ax, self.r.rows[corpus], "K", "A")
            for v in (-KidevalNorm.LINE2, -KidevalNorm.LINE, KidevalNorm.LINE, KidevalNorm.LINE2):
                ax.axvline(v, color=PlotStyle.INK2, lw=0.8, ls=":")
                ax.axhline(v, color=PlotStyle.INK2, lw=0.8, ls=":")
            ax.plot([-lim, lim], [-lim, lim], color=PlotStyle.INK2, lw=0.8, ls="--")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xlabel(f"{self.KIDEVAL_AI_NAME} score", fontsize=7)
            ax.set_ylabel(f"{self.OURS} score", fontsize=7)
            ax.set_title(self.title(corpus), fontsize=7.5)
        self.place_legend(panels, "K", "A", 5)
        self.add(fig)

    def groups_page(self, first: str, second: str) -> None:
        """Pages 3 to 5 of step 3: the 5 x 5 table of each test corpus for one pair of norms.

        Args:
            first: The first score, e.g. 'A'.
            second: The second score, e.g. 'K'.
        """
        name1, name2 = self.r.SCORES[first], self.r.SCORES[second]
        result = " (the RQ3 result)" if (first, second) == self.r.COMPARISONS[0] else ""
        fig, panels = self.corpus_page(f"Groups: {name1} against {name2}{result}",
                                       note="In each table, rows: the group by the second norm (the name on the "
                                            "left); columns: the group by the first norm (the name below). The "
                                            "diagonal = the same group; right of it = + (a higher group with the "
                                            "first norm); left of it = − (a lower group).")
        groups = self.r.GROUPS
        size = len(groups)
        for corpus, ax in panels.items():
            table = self.r.table(corpus, first, second)
            grid = np.array([[table[(b, a)] for a in groups] for b in groups])
            ax.imshow(grid, cmap=PlotStyle.SEQUENTIAL, vmin=0, vmax=max(1, grid.max()))
            for i in range(size):
                for j in range(size):
                    dark = grid[i, j] > grid.max() * 0.55
                    ax.text(j, i, str(grid[i, j]), ha="center", va="center", fontsize=7,
                            color="white" if dark else PlotStyle.INK, fontweight="bold" if i != j else "normal")
            ax.set_xticks(range(size), groups, fontsize=6, rotation=45, ha="right")
            ax.set_yticks(range(size), groups, fontsize=6)
            ax.set_xlabel(name1, fontsize=7)
            ax.set_ylabel(name2, fontsize=7)
            ax.grid(False)
            n_changed, n = self.r.changed(corpus, first, second)
            ax.set_title(f"{corpus}:\n{n_changed} of {n} in a different group",
                         fontsize=8)
        self.add(fig)

    def same_norms_page(self) -> None:
        """Page 4 of step 1: each AI with its own version of the network and made again with the other AI's version."""
        ours_v, kai_v = self.model.chosen[0], self.kideval_model.chosen[0]
        fig, axes = PlotStyle.page("Same network: each AI also made with the other AI's version", cols=2,
                                   note="Solid line and band: the AI with its own version of the network (line = "
                                        "expected MLU, band = ±1 SD). Black dashed line: the same training data with "
                                        "the other AI's version (expected MLU); black dotted lines: its ±1 SD. Where "
                                        "the black lines lie on the coloured ones, the version of the network hardly "
                                        f"changes the norm. Left: {self.OURS} (its own version {ours_v}; dashed "
                                        f"{kai_v}). Right: {self.KIDEVAL_AI_NAME} (its own version {kai_v}; dashed "
                                        f"{ours_v}). The numbers are in RQ3_train_ai.xlsx, sheet Same network norms.")
        low, high = self.age_range()
        ages = np.linspace(low, high, 200)
        panels = ((axes[0][0], self.model, self.same.ours_with_kai, PlotStyle.MAIN, self.OURS, ours_v, kai_v),
                  (axes[0][1], self.kideval_model, self.same.kai_with_ours, self.KIDEVAL_AI, self.KIDEVAL_AI_NAME,
                   kai_v, ours_v))
        for ax, own, other, colour, name, v_own, v_other in panels:
            mean, sd = own.predict(ages)
            ax.fill_between(ages, mean - sd, mean + sd, color=colour, alpha=0.12, lw=0)
            ax.plot(ages, mean, color=colour, lw=2, label=f"its own version {v_own} (mean, ±1 SD)")
            o_mean, o_sd = other.predict(ages)
            ax.plot(ages, o_mean, color=PlotStyle.INK, lw=1.2, ls="--",
                    label=f"the other AI's version {v_other} (mean)")
            ax.plot(ages, o_mean - o_sd, color=PlotStyle.INK, lw=0.9, ls=":", label=f"version {v_other}: ±1 SD")
            ax.plot(ages, o_mean + o_sd, color=PlotStyle.INK, lw=0.9, ls=":")
            self.band_axis(ax, low, high)
            ax.set_ylabel("MLU (morphemes)")
            ax.set_ylim(0, self.mlu_top())
            ax.set_title(name)
            ax.legend(loc="upper left", fontsize=7)
        self.add(fig)

    def same_result_page(self) -> None:
        """Page 6 of step 3: the RQ3 result for the main pair and for the two pairs that share a network."""
        ours_v, kai_v = self.model.chosen[0], self.kideval_model.chosen[0]
        fig, axes = PlotStyle.page("Same network: the RQ3 result when the two AIs share a network",
                                   note=f"Each bar: the share of test samples in a different group with {self.OURS} "
                                        f"than with {self.KIDEVAL_AI_NAME}; the number on top is how many. Grey: the "
                                        f"main result, each AI with its own version ({ours_v} and {kai_v}). Blue: both "
                                        f"AIs with {self.OURS}'s version ({ours_v}). Purple: both with "
                                        f"{self.KIDEVAL_AI_NAME}'s version ({kai_v}). Where the three bars of a corpus "
                                        "are about equally high, the difference between the AIs comes from their "
                                        "training data, not from their networks. The numbers are in "
                                        "RQ3_test_ai_real.xlsx, sheet Same network.")
        ax = axes[0][0]
        colours = (PlotStyle.INK2, PlotStyle.MAIN, self.KIDEVAL_AI)
        width = 0.8 / len(self.same.pairs)
        parts, top = [], 0.0
        for j, ((name, _, _, r), colour) in enumerate(zip(self.same.pairs, colours)):
            parts = self.same.real_parts(r)
            for i, (_, _, rows) in enumerate(parts):
                changed, _, _ = self.same.counted(r, rows)
                share = 100 * changed / len(rows) if rows else 0.0
                x = i + (j - (len(self.same.pairs) - 1) / 2) * width
                ax.bar(x, share, width * 0.92, color=colour, zorder=3, label=name if i == 0 else None)
                top = max(top, share)
                ax.text(x, share + 0.8, str(changed), ha="center", va="bottom", fontsize=7, color=PlotStyle.INK)
        ax.set_xticks(range(len(parts)), [f"{c}\n({len(rows)} {unit})" for c, unit, rows in parts])
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("test samples in a different group (%)")
        ax.set_ylim(0, top * 1.12 + 2)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=8)
        self.add(fig)

    def check_page(self, model: NormModel, name: str) -> None:
        """Pages 2 and 3 of step 1: the leave-one-child-out check of each version of one AI's network and of the
        straight line.

        Args:
            model: One of the two AIs.
            name: Its name in the title, e.g. 'mlu-replicate-ai'.
        """
        fig, axes = PlotStyle.page(f"How {name} was chosen: the leave-one-child-out check", cols=2,
                                   note="Each version was trained with each child left out in turn and judged on the "
                                        "left-out child. Large dots: the average of the networks (blue = the chosen "
                                        "version; red, last = the chosen version after the SD calibration, the AI "
                                        "used); small grey dots, a little to the left: the single networks, mean "
                                        "±1 SD over the random starts. NLL: lower is better. Within 1 SD: about 0.68 "
                                        "if the SD is right (dotted line).")
        rows = model.check
        names = [r["version"][0] if r["single"] else "line" for r in rows] + [f"{model.chosen[0]} cal."]
        x = np.arange(len(rows) + 1)
        for ax, k, label in ((axes[0][0], 0, "NLL (lower is better)"), (axes[0][1], 2, "share within 1 SD")):
            avg = [r["average"][k] for r in rows] + [model.calibrated[k]]
            colours = [PlotStyle.MAIN if model.chosen and r["version"][0] == model.chosen[0]
                       else PlotStyle.INK2 for r in rows] + [PlotStyle.FLAG]
            for i, r in enumerate(rows):                 # the single networks: their mean ± SD, a little to the left
                if r["single"]:
                    values = [s[k] for s in r["single"]]
                    ax.errorbar(i - 0.15, np.mean(values), yerr=np.std(values, ddof=1), fmt="o", ms=3,
                                color=PlotStyle.MUTED, capsize=3)
            ax.scatter(x, avg, c=colours, s=30, zorder=3)
            if k == 2:
                ax.axhline(0.6827, color=PlotStyle.INK2, lw=0.8, ls=":")
            ax.set_xticks(x, names, rotation=90)
            ax.set_ylabel(label)
            ax.set_title(label)
        self.add(fig)
