# RQ1Report.py
"""The RQ1 PDF: plots only, the pages that are needed first and the optional ones at the end (see _pages()).

The PDF has no text or table pages: the numbers (the rules with the sample counts, RQ1 results, rmcorr checks,
Outliers, Log-age check, Square-root check, Gleason check, Garvey check and KIDEVAL check) are
sheets in Results\\RQ1_results.xlsx, and the explanations are in its About sheet. The run date is at the top right
of every page (see add()).
"""
from __future__ import annotations

import datetime
from pathlib import Path

from common.GrammaticalMeasures import GrammaticalForm
from common.Measures import Measure
from common.PdfReport import PdfReport
from common.PlotStyle import PlotStyle
from rq1.RQ1Analysis import RQ1Analysis
from rq1.RQ1Plots import RQ1Plots


class RQ1Report(PdfReport):
    """Builds Results\\RQ1_report.pdf. It is a PdfReport (common\\PdfReport.py makes the pages); this class says
    what goes on them, and RQ1Plots draws the plot pages into it."""

    def __init__(self, analysis: RQ1Analysis, measures: list[Measure]):
        """Set up the report; save() draws the pages and writes the PDF.

        Args:
            analysis: The RQ1Analysis, after run().
            measures: The measures, in the order their pages are drawn.
        """
        super().__init__()
        self.a = analysis
        self.measures = measures
        self.run_date = datetime.date.today()          # shown on every page (see add())

    def save(self, path: Path) -> None:
        """Write the PDF. The file is closed even if a page fails.

        Args:
            path: Where to save the PDF.
        """
        self.open(path, "RQ1 report")
        try:
            self._pages()
        finally:
            self.close()                                 # always close the file, even if a page fails

    def add(self, fig) -> None:
        """Add a page: PdfReport.add() (the page number at the bottom right), plus the run date at the top right.

        Args:
            fig: The page (a matplotlib figure).
        """
        fig.text(0.98, 0.975, f"RQ1 report, run on {self.run_date:%d %b %Y}", ha="right", va="top", fontsize=8,
                 color=PlotStyle.INK2)
        super().add(fig)

    def _pages(self) -> None:
        """Draw the pages: first the ones every reader needs, then the optional ones.

        Needed: the overview (r of every test, Spearman with its CI), then each measure against age (the picture behind
        each test). Optional, at the end: every test as a dot (Spearman with its CI); the rmcorr residual checks of each
        measure (do the straight line and the spread fit?); how each grammatical form is spread (many zeros?); the
        rmcorr lines per child for MLU only (one example of how rmcorr works); NDW against MLU; the log-age check of
        each measure; the square-root check of each grammatical form.
        """
        plots = RQ1Plots(self.a, self)                   # the plot pages are drawn into this report
        # ---- needed ----
        plots.heatmap(self.measures)
        for m in self.measures:
            plots.age_trends(m)
        # ---- optional ----
        plots.forest()
        for m in self.measures:
            plots.rmcorr_residuals(m)
        for m in self.measures:
            if isinstance(m, GrammaticalForm):
                plots.distributions(m)
        for m in self.measures:
            if m.name == "MLU":
                plots.rmcorr_fits(m)
        plots.ndw_vs_mlu()
        for m in self.measures:
            plots.log_age_fits(m)
        for m in self.measures:
            if isinstance(m, GrammaticalForm):
                plots.square_root_fits(m)
