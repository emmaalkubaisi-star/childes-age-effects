# RQ1Plots.py
"""The plot pages of the RQ1 report: one method per kind of page."""
from __future__ import annotations

import statistics
from collections import defaultdict

import numpy as np
from scipy import stats

from common.Measures import Measure, Ndw
from common.PdfReport import PdfReport
from common.PlotStyle import PlotStyle
from rq1.RQ1Analysis import RQ1Analysis
from rq1.Rmcorr import Rmcorr
from rq1.Spearman import Spearman


class RQ1Plots:
    """Draws the plot pages of the RQ1 report into it (report.add(fig) adds one page).
    One method per kind of page (RQ1Report decides which pages are drawn and in which order):
      heatmap()          all results on one page: r for every corpus and measure (Spearman with its 95% CI)
      age_trends()       each measure against age, one panel per corpus: the picture behind every test
      forest()           every test as a dot (Spearman with its 95% CI)
      rmcorr_residuals() the residual checks of the rmcorr tests of one measure
      distributions()    histograms and boxplots: how a measure is spread in each corpus
      rmcorr_fits()      the rmcorr lines per child of one measure
      ndw_vs_mlu()       NDW against MLU: do the two measures say the same thing?
    The look (colours, fonts, the page) comes from common\\PlotStyle.py; the pages with one panel per corpus get
    their grid from _corpus_grid() (Spearman corpora on the top row, rmcorr corpora on the bottom row).
    """

    def __init__(self, analysis: RQ1Analysis, report: PdfReport):
        """Keep the analysis and the report that the pages are added to.

        Args:
            analysis: The RQ1Analysis, after run().
            report: The report the pages are added to (an RQ1Report).
        """
        self.a = analysis
        self.report = report                             # the report the pages are added to (an RQ1Report)

    @staticmethod
    def signed(value: float, digits: int = 2) -> str:
        """A number with its sign, e.g. +0.35 or -0.25 (a number that rounds to 0 is 0.00, never -0.00).

        Args:
            value: The number, e.g. an r or a slope.
            digits: The decimals to show.

        Returns:
            The number as text.
        """
        if round(value, digits) == 0:
            return f"{0:.{digits}f}"
        return f"{value:+.{digits}f}"

    # ------------------------------------------------------------------------------------------------------
    # One panel per corpus
    # ------------------------------------------------------------------------------------------------------
    # The pages with one panel per corpus (age_trends, distributions, ndw_vs_mlu) put each test on its own row:
    # the cross-sectional corpora (Spearman) on the top row, the longitudinal corpora (rmcorr) on the bottom row.
    # So the three rmcorr panels are side by side, and so are the two Spearman panels.

    def _corpus_grid(self, title: str, note: str = ""):
        """A page with one panel per corpus: the cross-sectional corpora on the top row and the longitudinal corpora on
        the bottom row, each row in the order of the analysis.

        Args:
            title: The page title.
            note: The note at the bottom ('' for none).

        Returns:
            (fig, {corpus: ax} in the order of the panels, the first empty panel or None). Any other empty panel is
            hidden.
        """
        corpora = list(self.a.samples)
        rows = [[c for c in corpora if not self.a.longitudinal[c]], [c for c in corpora if self.a.longitudinal[c]]]
        rows = [row for row in rows if row]
        cols = max([PlotStyle.PANEL_COLS] + [len(row) for row in rows])
        fig, axes = PlotStyle.page(title, len(rows), cols, note=note)
        panels, empty = {}, []
        for i, row in enumerate(rows):
            for j in range(cols):
                if j < len(row):
                    panels[row[j]] = axes[i][j]
                else:
                    empty.append(axes[i][j])
        for ax in empty[1:]:
            PlotStyle.hide(ax)
        return fig, panels, (empty[0] if empty else None)

    # ------------------------------------------------------------------------------------------------------
    # Overview
    # ------------------------------------------------------------------------------------------------------
    # Two pages; each page note says what its colours mean:
    # - heatmap(): rows = corpora (the cross-sectional corpora first, then the longitudinal corpora), columns =
    #   measures, colour = r (blue rises with age, red falls, pale close to 0).
    # - forest(): every test as a dot (r), Spearman with its 95% confidence interval; colour = significance (blue =
    #   significant after BH, grey = not); the side of the 0 line gives the direction.
    # 'Significant' is marked interim while not all measures are built (RQ1Analysis.bh_label()).

    HEATMAP_NOTE = ("Colour = r: blue = rises with age, red = falls with age, pale = close to 0. r = Spearman rho "
                    "(Gleason, Garvey) or rmcorr r (Champaign, Manchester, Wells). * = {label} (p(BH) < 0.05). In "
                    "brackets: the 95% confidence interval of Spearman rho; rmcorr r has no CI (its CI is for the "
                    "slope: RQ1_results.xlsx, sheet Correlations). RQ1 looks at each corpus on its own; do not rank "
                    "corpora by r.")
    FOREST_NOTE = ("Blue = {label} (p(BH) < 0.05); grey = not significant. A dot right of the 0 line rises with age, "
                   "left of it falls. r = Spearman rho (Gleason, Garvey) or rmcorr r (Champaign, Manchester, Wells). "
                   "Bars: 95% confidence intervals of Spearman rho, not corrected for the number of tests, so a grey "
                   "bar can leave out 0; rmcorr r has no CI (its CI is for the slope: RQ1_results.xlsx, sheet "
                   "Correlations). Do not rank corpora by r.")

    def heatmap(self, measures: list[Measure]) -> None:
        """Draw the overview page: r for every corpus and measure (Spearman with its 95% CI), as a coloured table.

        Args:
            measures: The measures, in the order of the columns.
        """
        note = self.HEATMAP_NOTE.format(label=self.a.bh_label())
        fig, axes = PlotStyle.page("RQ1 overview: how strongly each measure goes with age", 1, 1, note)
        fig.subplots_adjust(left=0.1, right=0.95, bottom=0.2)   # room for the corpus names and the measure names
        self._heatmap(axes[0][0], measures)
        self.report.add(fig)

    def forest(self) -> None:
        """Draw every test as a dot (r), Spearman with its 95% CI, on a page of its own."""
        note = self.FOREST_NOTE.format(label=self.a.bh_label())
        fig, axes = PlotStyle.page("RQ1 overview: every test (Spearman with its 95% confidence interval)", 1, 1, note)
        fig.subplots_adjust(left=0.2, bottom=0.13)            # room for the 'corpus · measure' names and the note
        self._forest(axes[0][0])
        self.report.add(fig)

    def _heatmap(self, ax, measures: list[Measure]) -> None:
        """Draw the heatmap: one cell per corpus and measure, with r, a * if significant, and (Spearman) the 95% CI.
        The rows are the cross-sectional corpora (Spearman) first, then the longitudinal corpora (rmcorr), each group
        in the order of the analysis, so the corpora of each test are next to each other.

        Args:
            ax: The panel to draw in.
            measures: The measures, in the order of the columns.
        """
        corpora = ([c for c in self.a.samples if not self.a.longitudinal[c]]
                   + [c for c in self.a.samples if self.a.longitudinal[c]])
        names = [m.name for m in measures]
        grid = np.full((len(corpora), len(names)), np.nan)
        ax.grid(False)
        for i, corpus in enumerate(corpora):
            for j, name in enumerate(names):
                r = self.a.result(corpus, name)
                if r is None:
                    continue
                grid[i, j] = r.r
                ci = f"\n[{self.signed(r.ci_low)}, {self.signed(r.ci_high)}]" if r.ci_low is not None else ""
                ax.text(j, i, f"{self.signed(r.r)}{' *' if r.significant else ''}{ci}",
                        ha="center", va="center", fontsize=7, color=PlotStyle.INK)
        image = ax.imshow(grid, cmap=PlotStyle.DIVERGING, vmin=-1, vmax=1, aspect="auto")
        ax.set_xticks(range(len(names)), names, rotation=30, ha="right")
        ax.set_yticks(range(len(corpora)), corpora)
        ax.set_title("Correlation with age (r); 95% CI for Spearman", loc="left")
        ax.figure.colorbar(image, ax=ax, fraction=0.04, pad=0.02, label="r")

    def _forest(self, ax) -> None:
        """Draw every test as a dot (r), Spearman with its 95% CI; blue = significant after BH.

        Args:
            ax: The panel to draw in.
        """
        results = self.a.results
        labels = [f"{r.corpus} · {r.measure}" for r in results]
        y = list(range(len(results)))[::-1]
        for yi, r in zip(y, results):
            color = PlotStyle.MAIN if r.significant else PlotStyle.MUTED
            if r.ci_low is not None:                     # rmcorr r has no CI
                ax.plot([r.ci_low, r.ci_high], [yi, yi], color=color, linewidth=2)
            ax.scatter([r.r], [yi], s=36, color=color, zorder=3, edgecolors="white", linewidths=0.8)
        ax.axvline(0, color=PlotStyle.INK2, linewidth=0.8)
        ax.set_yticks(y, labels, fontsize=7 if len(results) > 20 else None)
        ax.set_xlim(-1, 1)
        ax.set_xlabel("r (bars: 95% confidence interval of Spearman rho)")
        ax.set_title(f"Every test (blue = {self.a.bh_label(short=True)})", loc="left")

    # ------------------------------------------------------------------------------------------------------
    # Each measure against age
    # ------------------------------------------------------------------------------------------------------
    # Cross-sectional corpora (top row): grey dots = single samples, blue dots = the child means used by Spearman,
    # blue line = trend through the child means.
    # Longitudinal corpora (bottom row): one thin grey line per child (a 'spaghetti plot'). Only the samples rmcorr
    # uses are drawn (Rmcorr.groups(): children with 2 or more samples). Two trend lines:
    # - blue straight line: the rmcorr slope (how the average child changes per month), through the mean age and mean
    #   value of the samples. No test, no blue line.
    # - grey dashed curve: LOWESS through all samples together.
    # The page note follows the same order (TREND_NOTE). Outliers are not marked (they are in the Excel sheet Outliers).

    # The note must stay within three lines, or it runs into the 'age (months)' labels of the bottom panels.
    TREND_NOTE = ("Spearman panels (top row): grey dots = samples; blue dots = child means (what Spearman uses); blue"
                  " curve = their trend (LOWESS). rmcorr panels (bottom row): grey lines = one child over time "
                  "(children with 2+ samples); blue straight line = the rmcorr slope, how the average child changes "
                  "per month; grey dashed curve = trend (LOWESS) of all samples together, which mixes differences "
                  "between children with growth, so it can differ from r. Every sample drawn is used in the test; "
                  "none is removed. Same scales everywhere. * = {label}.")

    def age_trends(self, measure: Measure) -> None:
        """Draw the page of one measure against age, one panel per corpus.

        Args:
            measure: The measure.
        """
        m = measure.name
        fig, panels, spare = self._corpus_grid(f"{measure.label} against age",
                                               self.TREND_NOTE.format(label=self.a.bh_label(short=True)))
        xs, ys = [], []
        for corpus, ax in panels.items():
            used = [s for s in self.a.used(corpus) if s.age is not None and s.measures.get(m) is not None]
            if self.a.longitudinal[corpus]:
                used = [s for group in Rmcorr().groups(m, used).values() for s in group]   # the samples rmcorr uses
            xs += [s.age for s in used if s.age is not None]
            ys += [s.measures[m] for s in used]
            if self.a.longitudinal[corpus]:
                self._spaghetti(ax, used, m, self.a.result(corpus, m))
            else:
                self._child_means(ax, used, m)
            ax.set_title(self._trend_title(corpus, m), loc="left")
            ax.set_xlabel("age (months)")
            ax.set_ylabel(m)
        PlotStyle.same_limits(panels, xs, ys)
        if spare is not None:
            PlotStyle.hide(spare)
        self.report.add(fig)

    @staticmethod
    def _spaghetti(ax, used, m, result) -> None:
        """Draw one longitudinal panel: a grey line per child, the rmcorr slope and the trend of all samples.

        Args:
            ax: The panel of the corpus.
            used: The samples rmcorr uses (children with 2 or more samples).
            m: The measure name, e.g. MLU.
            result: The rmcorr result of this corpus and measure, or None if there is no test.
        """
        by_child = defaultdict(list)
        for s in used:
            by_child[s.child].append((s.age, s.measures[m]))
        for points in by_child.values():
            points.sort()
            ax.plot([p[0] for p in points], [p[1] for p in points], color=PlotStyle.MUTED, linewidth=0.7)
        ax.scatter([s.age for s in used], [s.measures[m] for s in used], s=6, color=PlotStyle.MUTED, zorder=2)
        ages, values = [s.age for s in used], [s.measures[m] for s in used]
        before = len(ax.lines)
        PlotStyle.trend(ax, ages, values, color=PlotStyle.INK2)          # all samples together: dashed, thin
        for line in ax.lines[before:]:
            line.set(linestyle="--", linewidth=1.2, zorder=3)
        if result is not None and result.slope is not None and ages:
            mean_age, mean_value = statistics.fmean(ages), statistics.fmean(values)
            x = [min(ages), max(ages)]
            ax.plot(x, [mean_value + result.slope * (a - mean_age) for a in x], color=PlotStyle.MAIN, linewidth=2,
                    zorder=4)

    @staticmethod
    def _child_means(ax, used, m) -> None:
        """Draw one cross-sectional panel: the samples (grey), the child means that Spearman uses (blue) and the trend
        of the child means.

        Args:
            ax: The panel of the corpus.
            used: The corpus's used samples that have an age and a value.
            m: The measure name, e.g. MLU.
        """
        ax.scatter([s.age for s in used], [s.measures[m] for s in used], s=8, color=PlotStyle.MUTED, zorder=2)
        rows = Spearman.merge(used, m)
        ax.scatter([r.age for r in rows], [r.value for r in rows], s=22, color=PlotStyle.MAIN, zorder=3,
                   edgecolors="white", linewidths=0.6)
        PlotStyle.trend(ax, [r.age for r in rows], [r.value for r in rows])

    def _trend_title(self, corpus: str, m: str) -> str:
        """The title of one panel: the corpus, and the test's r (Spearman with its 95% CI; * if significant).

        Args:
            corpus: The corpus name, e.g. Gleason.
            m: The measure name, e.g. MLU.

        Returns:
            The title, on two lines; 'no test' on the second line if the test was not run.
        """
        r = self.a.result(corpus, m)
        if r is None:
            return f"{corpus}\nno test"
        star = "  *" if r.significant else ""
        ci = f" [{self.signed(r.ci_low)}, {self.signed(r.ci_high)}]" if r.ci_low is not None else ""
        return f"{corpus}\n{r.method} r = {self.signed(r.r)}{ci}{star}"

    # ------------------------------------------------------------------------------------------------------
    # The rmcorr fits and their residual checks
    # ------------------------------------------------------------------------------------------------------
    # Page 1: each child's samples (grey) with the child's fitted line (blue). rmcorr fits ONE slope for all
    # children, so the lines are parallel; only their height differs per child.
    # Page 2: residual checks (residual = value - fitted line), one row per corpus:
    #   residual vs fitted value -> a funnel shape means the spread grows with the value
    #   residual vs age          -> a curve means the straight line does not fit (e.g. MLU levelling off)
    #   Q-Q plot                 -> points off the diagonal mean the residuals are not normal (skew, outliers)

    def _fits(self, measure: Measure) -> list:
        """Get the rmcorr results of one measure that have a fit.

        Args:
            measure: The measure.

        Returns:
            A list of CorrelationResult, one per longitudinal corpus with an rmcorr fit (empty if there is none).
        """
        return [r for r in self.a.results if r.measure == measure.name and r.method == "rmcorr" and r.fit]

    def rmcorr_fits(self, measure: Measure) -> None:
        """Draw the page of rmcorr lines per child for one measure (nothing if no corpus has an rmcorr fit).

        Args:
            measure: The measure.
        """
        fits = self._fits(measure)
        if fits:
            self._fit_lines(measure, fits)

    def rmcorr_residuals(self, measure: Measure) -> None:
        """Draw the page of rmcorr residual checks for one measure (nothing if no corpus has an rmcorr fit).

        Args:
            measure: The measure.
        """
        fits = self._fits(measure)
        if fits:
            self._residuals(measure, fits)

    def _fit_lines(self, measure: Measure, fits: list) -> None:
        """Draw the page of rmcorr lines per child, one panel per corpus.

        Args:
            measure: The measure.
            fits: The rmcorr results that have a fit (see _fits()).
        """
        fig, axes = PlotStyle.page(f"{measure.label}: rmcorr fits (one parallel line per child)", 1, len(fits),
                                   note="Grey dots: samples. Blue lines: each child's fitted line; all have the "
                                        "same slope (the rmcorr slope), only the height differs.")
        for ax, r in zip(axes[0], fits):
            by_child = defaultdict(list)
            for p in r.fit["points"]:                      # FitPoint: sample, value, fitted line (see FitPoint.py)
                by_child[p.child].append((p.age, p.value, p.fitted))
            for points in by_child.values():
                points.sort()
                ax.scatter([p[0] for p in points], [p[1] for p in points], s=7, color=PlotStyle.MUTED, zorder=2)
                ax.plot([p[0] for p in points], [p[2] for p in points], color=PlotStyle.MAIN, linewidth=0.9, alpha=0.7)
            ax.set_title(f"{r.corpus}\nr = {self.signed(r.r)}, slope = {self.signed(r.fit['slope'], 3)} per month",
                         loc="left")
            ax.set_xlabel("age (months)")
            ax.set_ylabel(measure.name)
        self.report.add(fig)

    def _residuals(self, measure: Measure, fits: list) -> None:
        """Draw the page of rmcorr residual checks, one row per corpus: residual against fitted value, residual against
        age, and the Q-Q plot.

        Args:
            measure: The measure.
            fits: The rmcorr results that have a fit (see _fits()).
        """
        fig, axes = PlotStyle.page(f"{measure.label}: rmcorr residual checks", len(fits), 3,
                                   note="Residual = the sample's value minus its child's fitted line. Look for "
                                        "funnels (left), curves (middle) and points far off the diagonal (right).")
        for row, r in zip(axes, fits):
            points = r.fit["points"]
            ages = [p.age for p in points]
            fitted = [p.fitted for p in points]
            resid = [p.residual for p in points]
            row[0].scatter(fitted, resid, s=7, color=PlotStyle.MUTED)
            row[0].axhline(0, color=PlotStyle.INK2, linewidth=0.8)
            row[0].set_title(f"{r.corpus}: residual vs fitted", loc="left")
            row[0].set_xlabel("fitted value")
            row[1].scatter(ages, resid, s=7, color=PlotStyle.MUTED)
            row[1].axhline(0, color=PlotStyle.INK2, linewidth=0.8)
            PlotStyle.trend(row[1], ages, resid)
            row[1].set_title(f"{r.corpus}: residual vs age", loc="left")
            row[1].set_xlabel("age (months)")
            (theory, ordered), (slope, intercept, _) = stats.probplot(resid, dist="norm")
            row[2].scatter(theory, ordered, s=7, color=PlotStyle.MUTED)
            row[2].plot(theory, slope * theory + intercept, color=PlotStyle.MAIN, linewidth=1.2)
            row[2].set_title(f"{r.corpus}: Q-Q plot of residuals", loc="left")
            row[2].set_xlabel("normal quantiles")
            for ax in row:
                ax.set_ylabel("residual")
        self.report.add(fig)

    # ------------------------------------------------------------------------------------------------------
    # The two scale checks: log age and square root
    # ------------------------------------------------------------------------------------------------------
    # Log-age check (every measure): residual against age, with the line in age (as in the test) and with the line in
    # log(age). A curve on the left that flattens on the right = growth that is fast at first and then slows.
    # Square-root check (the grammatical forms): residual against fitted value and the Q-Q plot, on the rate scale
    # (as in the test) and on the square-root scale. A funnel or a skewed Q-Q plot that shrinks on the square-root
    # scale = the spread of the rate, not the age effect. One row per longitudinal corpus; numbers in the sheets
    # Log-age check and Square-root check.

    LOG_AGE_NOTE = ("Residual = the sample's value minus its child's fitted line. Left: the line in age (months), as "
                    "in the test. Right: the line in log(age), the log-age check. A curve on the left that flattens "
                    "on the right means growth that is fast at first and then slows; the larger |r| fits better "
                    "(sheet Log-age check).")
    SQRT_NOTE = ("Residual = the sample's value minus its child's fitted line, age in months. Columns 1-2: residual "
                 "against fitted value on the rate scale (as in the test) and on the square-root scale: a funnel that "
                 "shrinks = the spread came from the scale. Columns 3-4: Q-Q plots of the same residuals: points "
                 "closer to the line = less skewed (sheet Square-root check).")

    def log_age_fits(self, measure: Measure) -> None:
        """Draw the log-age check page of one measure (nothing if no corpus has an rmcorr fit).

        Args:
            measure: The measure.
        """
        fits = self._fits(measure)
        if not fits:
            return
        fig, axes = PlotStyle.page(f"{measure.label}: log-age check (residual against age)", len(fits), 2,
                                   note=self.LOG_AGE_NOTE)
        for row, r in zip(axes, fits):
            log = Rmcorr(log_age=True).run(r.corpus, r.measure, self.a.used(r.corpus))
            self._residual_panel(row[0], [p.age for p in r.fit["points"]], [p.residual for p in r.fit["points"]],
                                 f"{r.corpus}: line in age, r = {self.signed(r.r)}", "age (months)", trend=True)
            if log is None:
                row[1].set_title(f"{r.corpus}: line in log age: no result", loc="left")
                PlotStyle.hide(row[1])
                continue
            self._residual_panel(row[1], [p.age for p in log.fit["points"]], [p.residual for p in log.fit["points"]],
                                 f"{r.corpus}: line in log age, r = {self.signed(log.r)}", "age (months)", trend=True)
        self.report.add(fig)

    def square_root_fits(self, measure: Measure) -> None:
        """Draw the square-root check page of one grammatical form (nothing if no corpus has the check).

        Args:
            measure: The grammatical form.
        """
        pairs = [(r, self.a.sqrt_results[(r.corpus, r.measure)]) for r in self._fits(measure)
                 if (r.corpus, r.measure) in self.a.sqrt_results]
        if not pairs:
            return
        fig, axes = PlotStyle.page(f"{measure.label}: square-root check (rate scale and square-root scale)",
                                   len(pairs), 4, note=self.SQRT_NOTE)
        fig.subplots_adjust(hspace=0.75)                     # room for the two-line panel titles
        for row, (r, root) in zip(axes, pairs):
            for col, (scale, result) in enumerate((("rate", r), ("square root", root))):
                points = result.fit["points"]
                resid = [p.residual for p in points]
                self._residual_panel(row[col], [p.fitted for p in points], resid,
                                     f"{r.corpus}\n{scale}, r = {self.signed(result.r)}", "fitted value", trend=False)
                (theory, ordered), (slope, intercept, _) = stats.probplot(resid, dist="norm")
                ax = row[col + 2]
                ax.scatter(theory, ordered, s=7, color=PlotStyle.MUTED)
                ax.plot(theory, slope * theory + intercept, color=PlotStyle.MAIN, linewidth=1.2)
                ax.set_title(f"{r.corpus}\nQ-Q plot, {scale}", loc="left")
                ax.set_xlabel("normal quantiles")
                ax.set_ylabel("residual")
        self.report.add(fig)

    @staticmethod
    def _residual_panel(ax, x: list[float], resid: list[float], title: str, xlabel: str, trend: bool) -> None:
        """Draw residuals against x, with the 0 line and, if asked, their trend (LOWESS).

        Args:
            ax: The panel.
            x: Age or fitted value, one per residual.
            resid: The residuals.
            title: The panel title.
            xlabel: The x-axis label.
            trend: True to draw the trend line.
        """
        ax.scatter(x, resid, s=7, color=PlotStyle.MUTED)
        ax.axhline(0, color=PlotStyle.INK2, linewidth=0.8)
        if trend:
            PlotStyle.trend(ax, x, resid)
        ax.set_title(title, loc="left")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("residual")

    # ------------------------------------------------------------------------------------------------------
    # How the values are spread
    # ------------------------------------------------------------------------------------------------------
    # One page per measure: a histogram per corpus (same bins everywhere) and, in the empty panel at the end of the
    # top row, a boxplot of all corpora side by side.

    DISTRIBUTION_NOTE = ("Histogram: how many samples have each value (all used samples, ages mixed). Dashed line: "
                         "the median. Boxplot: box = middle half of the samples, line = median, whiskers = 1.5 x box, "
                         "dots = values beyond.")

    def distributions(self, measure: Measure) -> None:
        """Draw the page of how one measure is spread: a histogram per corpus and, in the spare panel, a boxplot of all
        corpora (no page if no sample has a value).

        Args:
            measure: The measure.
        """
        m = measure.name
        corpora = list(self.a.samples)
        values = {c: [s.measures[m] for s in self.a.used(c) if s.measures.get(m) is not None] for c in corpora}
        everything = [v for vs in values.values() for v in vs]
        if not everything:
            return
        low, high = min(everything), max(everything)
        if high - low < 1e-9:                        # all values the same: give the bins some width
            low, high = low - 0.5, high + 0.5
        bins = np.linspace(low, high, 21)
        fig, panels, spare = self._corpus_grid(f"{measure.label}: how the values are spread", self.DISTRIBUTION_NOTE)
        for corpus, ax in panels.items():
            vs = values[corpus]
            ax.hist(vs, bins=bins, color=PlotStyle.MAIN, edgecolor="white", linewidth=0.8)
            if vs:
                ax.axvline(statistics.median(vs), color=PlotStyle.INK, linestyle="--", linewidth=1)
            ax.set_title(f"{corpus}  (n = {len(vs)})", loc="left")
            ax.set_xlabel(m)
            ax.set_ylabel("samples")
            ax.set_xlim(bins[0], bins[-1])
            PlotStyle.whole_numbers(ax)
        if spare is not None:
            self._boxplot(spare, list(panels), values, m)             # the boxes in the order of the panels
        self.report.add(fig)

    @staticmethod
    def _boxplot(ax, corpora, values, m) -> None:
        """Draw all corpora side by side as boxplots.

        Args:
            ax: The spare panel of the page.
            corpora: The corpus names, in order.
            values: Corpus name -> the values of its used samples.
            m: The measure name, for the y-axis.
        """
        ax.boxplot([values[c] for c in corpora], tick_labels=corpora, widths=0.5, patch_artist=True,
                   boxprops={"facecolor": "#cde2fb", "edgecolor": PlotStyle.MAIN},
                   medianprops={"color": PlotStyle.INK}, whiskerprops={"color": PlotStyle.INK2},
                   capprops={"color": PlotStyle.INK2},
                   flierprops={"marker": "o", "markersize": 3, "markerfacecolor": PlotStyle.MUTED, "markeredgecolor": "none"})
        ax.set_title("All corpora side by side", loc="left")
        ax.set_ylabel(m)
        ax.tick_params(axis="x", labelrotation=30)

    # ------------------------------------------------------------------------------------------------------
    # NDW against MLU
    # ------------------------------------------------------------------------------------------------------
    # NDW against MLU, per corpus, with the r of the two in each title (no test, no CI).

    def ndw_vs_mlu(self) -> None:
        """Draw the page of NDW against MLU: one panel per corpus, each used sample with both values as a dot, a trend
        line, and a descriptive Pearson r in the title (not a test)."""
        fig, panels, spare = self._corpus_grid("NDW against MLU (do the two measures say the same thing?)",
                                               f"Each dot is one used sample with both values. NDW = different "
                                               f"words in the first {Ndw.FIRST_N} words. r = Pearson correlation of "
                                               f"the two, to describe the plot only (not a test: samples of the "
                                               f"same child are not independent). A very high r would mean NDW "
                                               f"adds little beyond MLU.")
        xs, ys = [], []
        for corpus, ax in panels.items():
            used = [s for s in self.a.used(corpus)
                    if s.measures.get("NDW") is not None and s.measures.get("MLU") is not None]
            x = [s.measures["MLU"] for s in used]
            y = [s.measures["NDW"] for s in used]
            xs += x
            ys += y
            ax.scatter(x, y, s=8, color=PlotStyle.MUTED)
            PlotStyle.trend(ax, x, y)
            title = corpus
            if len(x) >= 3 and len(set(x)) > 1 and len(set(y)) > 1:
                title += f": r = {self.signed(stats.pearsonr(x, y)[0])} (descriptive)"
            ax.set_title(title, loc="left")
            ax.set_xlabel("MLU")
            ax.set_ylabel("NDW")
        PlotStyle.same_limits(panels, xs, ys)
        if spare is not None:
            PlotStyle.hide(spare)
        self.report.add(fig)
