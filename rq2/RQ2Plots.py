# RQ2Plots.py
"""The plot pages of the RQ2 report: which measures replicate, the differences with their CIs, the band test, the
data of each pair with the fitted lines, and the residual checks."""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats

from common.CorpusPair import CorpusPair
from common.PlotStyle import PlotStyle
from rq2.RQ2Analysis import RQ2Analysis


class RQ2Plots:
    """Draws the RQ2 plot pages into a report (RQ2Report). Each method draws one kind of page."""

    SECOND = "#d97b29"                    # the second corpus of a pair (the first is PlotStyle.MAIN)
    MIN_CHILDREN = 3                      # pair_data(): a band mean from fewer children is drawn as an open circle
    VERDICT_COLOURS = {"replicated": PlotStyle.MAIN, "not replicated": PlotStyle.FLAG, "inconclusive": "#e6e5e1",
                       "no age effect": "white", "": "white"}
    VERDICT_SIGNS = {"replicated": "yes", "not replicated": "no", "inconclusive": "?", "no age effect": "0"}
    Q = 0.05                              # the false discovery rate of Benjamini-Hochberg
    BAND_LIMIT = 36                       # band(): the months axis is cut at +-36 months

    def __init__(self, analysis: RQ2Analysis, report):
        """Set up the plots.

        Args:
            analysis: The RQ2Analysis, after run().
            report: The report the pages go into (it has add(fig)).
        """
        self.a = analysis
        self.report = report

    def replication_grid(self) -> None:
        """One page: for every measure (rows) and every pair and margin, and the band test (columns), whether it
        replicates."""
        measures = [m.name for m in self.a.measures]
        columns = [(p.name, m) for p in self.a.pairs for m in self.a.margins + tuple(self.a.BANDS)]
        fig, axes = PlotStyle.page("Which measures replicate, at which margin (mixed model)", note=(
            "Replicated = both the level difference (at the middle of the shared ages) and the rate difference are "
            "equivalent (TOST, Benjamini-Hochberg) and "
            "neither is clearly different. Not replicated = one of them is clearly different, even if smaller than "
            "the margin. Inconclusive = the CIs are too wide to tell. 0 = no age effect: neither corpus's own line "
            "clearly rises or falls, so there is nothing to replicate (and two lines that both clearly change, in "
            f"opposite directions, count as not replicated). {self.a.margins[0]} is the planned margin (SD of the "
            f"measure); {', '.join(str(m) for m in self.a.margins[1:])} are checks; {self.a.HALF_BAND_MONTHS:g} mo "
            f"and {self.a.BAND_MONTHS:g} mo = the band tests: the two lines within {self.a.HALF_BAND_MONTHS:g} or "
            f"{self.a.BAND_MONTHS:g} months of growth at the start and at the end of the shared ages."))
        fig.subplots_adjust(left=0.1, right=0.85, bottom=0.17)   # room for the measure names, legend and note
        ax = axes[0][0]
        for i, measure in enumerate(measures):
            for j, (pair, margin) in enumerate(columns):
                verdict = self.a.replication(self.a.main, pair, measure, margin)[2]
                edge = PlotStyle.MUTED if verdict == "no age effect" else self.VERDICT_COLOURS[verdict]
                ax.add_patch(Rectangle((j, i), 0.95, 0.9, facecolor=self.VERDICT_COLOURS[verdict], edgecolor=edge))
                ax.text(j + 0.47, i + 0.45, self.VERDICT_SIGNS.get(verdict, ""), ha="center", va="center", fontsize=9,
                        color="white" if verdict in ("replicated", "not replicated") else PlotStyle.INK2)
        ax.set_xlim(0, len(columns))
        ax.set_ylim(len(measures), 0)
        ax.set_xticks([j + 0.47 for j in range(len(columns))])
        ax.set_xticklabels([f"{p}\n{self.a.BANDS[m]:g} mo" if m in self.a.BANDS else f"{p}\n{m}" for p, m in columns],
                           fontsize=8)
        first_band = next(iter(self.a.BANDS))             # the first band column of each pair (3 months)
        for j, (_, m) in enumerate(columns):              # a gap line before each pair's band columns
            if m == first_band:
                ax.axvline(j - 0.025, color=PlotStyle.INK2, linewidth=0.8)
        ax.set_yticks([i + 0.45 for i in range(len(measures))])
        ax.set_yticklabels(measures)
        ax.grid(False)
        ax.tick_params(length=0)
        ax.set_xlabel("pair and margin")
        ax.legend(handles=[Patch(facecolor=self.VERDICT_COLOURS[v], edgecolor=PlotStyle.MUTED, label=v) for v in
                           ("replicated", "not replicated", "inconclusive", "no age effect")], loc="upper left",
                  bbox_to_anchor=(1.0, 1.0))
        self.report.add(fig)

    @classmethod
    def matched_alpha(cls, adjusted: list[float]) -> float:
        """The alpha of the CIs that agree with Benjamini-Hochberg (Benjamini & Yekutieli 2005, FCR-adjusted CIs).

        Args:
            adjusted: The BH-adjusted p-values of the whole family.

        Returns:
            R x q / m (R = the number rejected, m = the number of tests); q / m when R is 0; q when m is 0.
        """
        if not adjusted:
            return cls.Q
        rejected = sum(p < cls.Q for p in adjusted)
        return max(rejected, 1) * cls.Q / len(adjusted)

    def differences(self, term: str) -> None:
        """One page per term: every pair's differences (second corpus minus first) with the CI that agrees with
        Benjamini-Hochberg over the 60 differences: it leaves out 0 exactly when the difference is 'different'.

        Args:
            term: 'level' or 'rate'.
        """
        what = "level (at the middle of the shared ages)" if term == "level" else "rate"
        unit = "SD of the measure" if term == "level" else "SD of the measure per SD of age"
        usable = [d for d in self.a.main if d.p_bh is not None]
        alpha = self.matched_alpha([d.p_bh for d in usable])
        rejected = sum(d.p_bh < self.Q for d in usable)
        fig, axes = PlotStyle.page(f"Differences in {what}: second corpus minus first (mixed model, BH)", 1, 3,
                                   note=(
            f"In {unit}. Each line is the {1 - alpha:.1%} CI, the one that agrees with Benjamini-Hochberg: BH over "
            f"all {len(usable)} differences called {rejected} different, which is the same as p <= {max(rejected, 1)} "
            f"x 0.05 / {len(usable)} = {alpha:.4f}, so this CI leaves out 0 exactly when the difference is "
            "'different' in the results (Benjamini & Yekutieli 2005). Red: different after BH; grey: not shown "
            "different. The number on the right is p(BH). Dashed: the planned margin "
            f"+-{self.a.MAIN_MARGIN}; dotted: the check margins. The 95% CIs in the Excel file are before BH, so one "
            "can leave out 0 when p(BH) is above 0.05."))
        fig.subplots_adjust(left=0.09, right=0.97, bottom=0.15)   # room for the names, the p(BH) and the note
        measures = [m.name for m in self.a.measures]
        for ax, pair in zip(axes[0], self.a.pairs):
            for i, measure in enumerate(measures):
                d = self.a.find(self.a.main, pair.name, measure, term)
                if d is None or d.p_bh is None:
                    continue
                lo, hi = d.ci(1 - alpha)
                colour = PlotStyle.FLAG if d.p_bh < self.Q else PlotStyle.MUTED
                ax.plot([lo, hi], [i, i], color=colour, linewidth=2.5, solid_capstyle="butt")
                ax.plot([d.estimate], [i], "o", color=colour, markersize=6, markeredgecolor="white")
                ax.text(1.01, i, f"{d.p_bh:.3f}", transform=ax.get_yaxis_transform(), va="center", fontsize=7,
                        color=PlotStyle.FLAG if d.p_bh < self.Q else PlotStyle.INK2)
            ax.axvline(0, color=PlotStyle.INK2, linewidth=0.8)
            for k, margin in enumerate(self.a.margins):
                for sign in (-1, 1):
                    ax.axvline(sign * margin, color=PlotStyle.INK2 if k == 0 else PlotStyle.MUTED,
                               linestyle="--" if k == 0 else ":", linewidth=0.9)
            ax.set_yticks(range(len(measures)))
            ax.set_yticklabels(measures if ax is axes[0][0] else [])
            ax.set_ylim(len(measures) - 0.5, -0.5)
            ax.set_title(f"{pair.name}: {pair.corpora[1]} minus {pair.corpora[0]}")
            ax.set_xlabel(unit)
        fig.legend(handles=[Line2D([], [], color=PlotStyle.FLAG, linewidth=2.5, label="different after BH"),
                            Line2D([], [], color=PlotStyle.MUTED, linewidth=2.5, label="not shown different")],
                   loc="upper right", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.98, 0.955))
        self.report.add(fig)

    def band(self) -> None:
        """One page: the band test. For every pair and measure, the gap between the two corpora's lines at the start
        and at the end of the shared ages, in months of the pair's growth, with the CI that agrees with
        Benjamini-Hochberg over the band test (inside +-one band exactly when the gap is within one band)."""
        family = [d.tost_bh[self.a.BAND] for d in self.a.starts + self.a.ends if self.a.BAND in d.tost_bh]
        months = self.a.BAND_MONTHS
        if family:
            alpha = self.matched_alpha(family)
            level = 1 - 2 * alpha
            ci_text = (f"Each line is the {level:.1%} CI, the one that agrees with Benjamini-Hochberg over the "
                       f"{len(family)} band tests (TOST: within one band exactly when the CI lies inside "
                       f"+-{months:g}).")
        else:
            level, ci_text = 0.90, "No band test could be run; the lines are 90% CIs."
        fig, axes = PlotStyle.page("The band test: the gap between the two lines, in months of growth", 1, 3, note=(
            f"Second corpus minus first, in months of the pair's own growth (+ = the second corpus ahead). Circle: the "
            f"gap at the start of the shared ages; square: at the end. {ci_text} Dotted: one band (+-{months:g} "
            f"months). Colour: the band test's verdict (replicated: both gaps within one band, no clear difference in "
            f"level or rate, and an age effect). Lines are cut at +-{self.BAND_LIMIT} months. A measure whose lines "
            "do not grow has no months (no band test)."))
        fig.subplots_adjust(left=0.09, right=0.97, bottom=0.17)
        measures = [m.name for m in self.a.measures]
        for ax, pair in zip(axes[0], self.a.pairs):
            for i, measure in enumerate(measures):
                pm = next((p for p in self.a.comparisons if p.pair is pair and p.measure == measure), None)
                verdict = self.a.band_verdict(pair.name, measure) if pm is not None else ""
                start_d = self.a.find(self.a.starts, pair.name, measure, "level_start")
                end_d = self.a.find(self.a.ends, pair.name, measure, "level_end")
                if pm is None or start_d is None or end_d is None or self.a.BAND not in start_d.tost_bh:
                    growth = None if pm is None else self.a.growth(pm)
                    ax.text(0, i, "no growth: no band test" if growth is not None and growth <= 0 else "not estimated",
                            ha="center", va="center", fontsize=7, color=PlotStyle.INK2)
                    continue
                k = pm.value_sd / self.a.growth(pm)        # z scale -> months of growth
                colour = {"replicated": PlotStyle.MAIN, "not replicated": PlotStyle.FLAG}.get(verdict, PlotStyle.MUTED)
                for d, marker, dy in ((start_d, "o", -0.15), (end_d, "s", 0.15)):
                    lo, hi = d.ci(level)
                    ax.plot([lo * k, hi * k], [i + dy, i + dy], color=colour, linewidth=2, solid_capstyle="butt")
                    ax.plot([d.estimate * k], [i + dy], marker, color=colour, markersize=5, markeredgecolor="white")
            ax.axvline(0, color=PlotStyle.INK2, linewidth=0.8)
            for sign in (-1, 1):
                ax.axvline(sign * months, color=PlotStyle.INK2, linestyle=":", linewidth=1)
            ax.set_xlim(-self.BAND_LIMIT, self.BAND_LIMIT)
            ax.set_yticks(range(len(measures)))
            ax.set_yticklabels(measures if ax is axes[0][0] else [])
            ax.set_ylim(len(measures) - 0.5, -0.5)
            ax.set_title(f"{pair.name}: {pair.corpora[1]} minus {pair.corpora[0]}")
            ax.set_xlabel("months of growth")
        fig.legend(handles=[Line2D([], [], color=self.VERDICT_COLOURS["replicated"], linewidth=2, label="replicated"),
                            Line2D([], [], color=self.VERDICT_COLOURS["not replicated"], linewidth=2,
                                   label="not replicated"),
                            Line2D([], [], color=PlotStyle.MUTED, linewidth=2, label="inconclusive or no age effect"),
                            Line2D([], [], color=PlotStyle.INK2, marker="o", linestyle="", label="gap at the start"),
                            Line2D([], [], color=PlotStyle.INK2, marker="s", linestyle="", label="gap at the end")],
                   loc="upper right", ncol=5, fontsize=8, frameon=False, bbox_to_anchor=(0.98, 0.955))
        self.report.add(fig)

    def pair_data(self, measure: str) -> None:
        """One page per measure: for each pair, every sample of the two corpora at the shared ages, the mean per
        half-year age band, and each corpus's fitted line from the mixed model.

        Args:
            measure: The measure name.
        """
        fig, axes = PlotStyle.page(f"{measure}: the two corpora of each pair at their shared ages", 1, 3, note=(
            "Small dots: samples. Large dots joined by a line: the corpus mean per half-year age band, at the mean "
            "age of its samples (open circle: fewer than 3 children in that band). Straight line: the corpus's line "
            "from the mixed model (back on the measure's own scale). Dotted line: the middle of the shared ages, "
            "where the level is compared. Blue: the pair's first corpus; orange: its second."))
        for ax, pair in zip(axes[0], self.a.pairs):
            pm = next((p for p in self.a.comparisons if p.pair is pair and p.measure == measure), None)
            ax.set_title(f"{pair.name}: {pair.corpora[0]} and {pair.corpora[1]}")
            ax.set_xlabel("age (months)")
            if pm is None:
                PlotStyle.hide(ax)
                continue
            for second, colour in ((0, PlotStyle.MAIN), (1, self.SECOND)):
                pts = [(a, v, child) for s, child, a, v in pm.points if s == second]
                ax.scatter([a for a, _, _ in pts], [v for _, v, _ in pts], s=6, color=colour, alpha=0.25,
                           linewidths=0)
                # each band mean is drawn at the mean age of its samples (the first and last band may be only partly
                # inside the shared ages); a mean from fewer than MIN_CHILDREN children is drawn as an open circle
                means = []
                for b in sorted({CorpusPair.band_of(a) for a, _, _ in pts}):
                    inside = [(a, v, c) for a, v, c in pts if CorpusPair.band_of(a) == b]
                    means.append((np.mean([a for a, _, _ in inside]), np.mean([v for _, v, _ in inside]),
                                  len({c for _, _, c in inside})))
                ax.plot([x for x, _, _ in means], [y for _, y, _ in means], "-", color=colour, linewidth=1,
                        label=f"{pair.corpora[second]} (band means)")
                for x, y, n in means:
                    few = n < self.MIN_CHILDREN
                    ax.plot([x], [y], "o", markersize=5, color=colour, markerfacecolor="white" if few else colour)
                line = self.a.line(pm, second)
                if line is not None:
                    xs = np.array([pair.low, pair.high])
                    zs = line[0] + line[1] * np.array([pm.z_age(x) for x in xs])
                    ax.plot(xs, pm.value_mean + pm.value_sd * zs, color=colour, linewidth=2.2)
            ax.axvline(pm.centres[pm.MAIN_CENTRE], color=PlotStyle.INK2, linestyle=":", linewidth=1)
            ax.legend(fontsize=7, loc="upper left")
        axes[0][0].set_ylabel(measure)
        self.report.add(fig)

    def residuals(self, measure: str) -> None:
        """One page per measure: the main model's residuals against age, and their Q-Q plot, for each pair.

        Args:
            measure: The measure name.
        """
        fig, axes = PlotStyle.page(f"{measure}: residual checks of the mixed models", 2, 3, note=(
            "Top: residuals against age (z scale, counted from the middle of the shared ages), with a smooth trend; "
            "a curve means a straight line fits poorly, a funnel means the spread changes. Bottom: Q-Q plot; points "
            "on the line mean roughly normal residuals."))
        rows = self.a.rows
        for col, pair in enumerate(self.a.pairs):
            pm = next((p for p in self.a.comparisons if p.pair is pair and p.measure == measure), None)
            top, bottom = axes[0][col], axes[1][col]
            top.set_title(f"{pair.name}: {pair.corpora[0]} and {pair.corpora[1]}")
            res = [] if pm is None else [r for r in self.a.residuals if r["key"] == pm.key("main")]
            if not res:
                PlotStyle.hide(top)
                PlotStyle.hide(bottom)
                continue
            for second, colour in ((0, PlotStyle.MAIN), (1, self.SECOND)):
                xy = [(rows[r["row"] - 1]["age"], r["residual"]) for r in res
                      if rows[r["row"] - 1]["second"] == second]
                top.scatter([x for x, _ in xy], [y for _, y in xy], s=6, color=colour, alpha=0.35, linewidths=0)
            PlotStyle.trend(top, [rows[r["row"] - 1]["age"] for r in res], [r["residual"] for r in res],
                            color=PlotStyle.INK2)
            top.axhline(0, color=PlotStyle.INK2, linewidth=0.8)
            top.set_xlabel("age (z, from the middle)")
            (osm, osr), (slope, intercept, _) = stats.probplot([r["residual"] for r in res])
            bottom.scatter(osm, osr, s=6, color=PlotStyle.MAIN, alpha=0.5, linewidths=0)
            bottom.plot(osm, slope * np.asarray(osm) + intercept, color=PlotStyle.INK2, linewidth=1)
            bottom.set_xlabel("normal quantiles")
        axes[0][0].set_ylabel("residual")
        axes[1][0].set_ylabel("residual")
        self.report.add(fig)
