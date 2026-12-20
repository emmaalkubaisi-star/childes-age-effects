# RQ2Report.py
"""The RQ2 PDF: plots only (the numbers and their explanations are in Results\\RQ2_results.xlsx, sheet About)."""
from __future__ import annotations

import datetime
from pathlib import Path

from common.PdfReport import PdfReport
from common.PlotStyle import PlotStyle
from rq2.RQ2Analysis import RQ2Analysis
from rq2.RQ2Plots import RQ2Plots


class RQ2Report(PdfReport):
    """Builds Results\\RQ2_report.pdf. It is a PdfReport (common\\PdfReport.py makes the pages); this class says
    what goes on them, and RQ2Plots draws them."""

    LABEL = "RQ2 report"         # the PDF's title, also shown at the top right of every page

    def __init__(self, analysis: RQ2Analysis):
        """Set up the report; save() draws the pages and writes the PDF.

        Args:
            analysis: The RQ2Analysis, after run().
        """
        super().__init__()
        self.a = analysis
        self.label = self.LABEL
        self.run_date = datetime.date.today()          # shown on every page (see add())

    def save(self, path: Path) -> None:
        """Write the PDF. The file is closed even if a page fails.

        Args:
            path: Where to save the PDF.
        """
        self.open(path, self.label)
        try:
            self._pages()
        finally:
            self.close()

    def add(self, fig) -> None:
        """PdfReport.add() (the page number), plus the run date at the top right of the page.

        Args:
            fig: The page (a matplotlib figure).
        """
        fig.text(0.98, 0.975, f"{self.label}, run on {self.run_date:%d %b %Y}", ha="right", va="top", fontsize=8,
                 color=PlotStyle.INK2)
        super().add(fig)

    def _pages(self) -> None:
        """Draw the pages. Needed: which measures replicate at which margin, the level and rate differences, the
        band test, and each measure's data in the three pairs with the fitted lines. Optional, at the end: the
        residual checks of each measure."""
        plots = RQ2Plots(self.a, self)
        plots.replication_grid()
        for term in ("level", "rate"):
            plots.differences(term)
        plots.band()
        for m in self.a.measures:
            plots.pair_data(m.name)
        for m in self.a.measures:
            plots.residuals(m.name)
