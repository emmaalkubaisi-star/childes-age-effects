# PdfReport.py
"""One PDF file that collects every page: text pages, tables and plots (like an R Markdown PDF)."""
from __future__ import annotations

import datetime
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from common.PlotStyle import PlotStyle


class PdfReport:
    """Open it, add pages in order, close it. Every page is A4 landscape.
    A parent class: a report class that inherits from it says what goes on the pages, this class makes the pages."""

    ROWS_PER_PAGE = 24
    MAX_CHARS = 165       # a table whose columns need more letters than this gets a smaller font, so it fits the page
    LINES_PER_TEXT_PAGE = 36   # a text page holds 37 lines; more go on to the next page

    def __init__(self):
        """Start a report with no PDF file open yet (open() opens it) and no pages."""
        self.pdf: PdfPages | None = None                 # the open PDF file, between open() and close()
        self.pages = 0                                   # pages added so far (for the page numbers)

    def open(self, path: Path, title: str) -> None:
        """Open the PDF file and set the look of the plots.

        Args:
            path: Where to save the PDF.
            title: The title in the PDF's properties.
        """
        PlotStyle.apply()
        self.pdf = PdfPages(path)
        self.pdf.infodict()["Title"] = title
        self.pages = 0

    def add(self, fig) -> None:
        """Add one finished figure as the next page, with a page number.

        Args:
            fig: The page (a matplotlib figure).
        """
        self.pages += 1
        fig.text(0.98, 0.015, str(self.pages), ha="right", fontsize=8, color=PlotStyle.INK2)
        self.pdf.savefig(fig)
        plt.close(fig)

    def text_page(self, title: str, paragraphs: list[str]) -> None:
        """A page of plain text: a title and short paragraphs (lines starting with '- ' are bullet points).
        More than LINES_PER_TEXT_PAGE lines continue on the next page, with (1), (2), ... after the title.

        Args:
            title: The page title.
            paragraphs: The lines of text, one per paragraph.
        """
        size = self.LINES_PER_TEXT_PAGE
        chunks = [paragraphs[i:i + size] for i in range(0, len(paragraphs), size)] or [[]]
        for n, chunk in enumerate(chunks, 1):
            fig, axes = PlotStyle.page(title + (f" ({n})" if len(chunks) > 1 else ""))
            ax = axes[0][0]
            PlotStyle.hide(ax)
            ax.text(0, 1, "\n".join(chunk), va="top", ha="left", fontsize=9.5, color=PlotStyle.INK,
                    wrap=True, linespacing=1.5, transform=ax.transAxes)
            self.add(fig)

    def table_page(self, title: str, header: list[str], rows: list[tuple], note: str = "",
                   highlight=None) -> None:
        """A table over as many pages as needed. highlight(row) -> True makes a row bold.

        Args:
            title: The page title.
            header: The column names.
            rows: The rows, one tuple each.
            note: The note under the table.
            highlight: A function that gets a row and returns True to make it bold, or None.
        """
        if not rows:
            rows = [tuple("" for _ in header)]
        for start in range(0, len(rows), self.ROWS_PER_PAGE):
            chunk = rows[start:start + self.ROWS_PER_PAGE]
            part = f" ({start // self.ROWS_PER_PAGE + 1})" if len(rows) > self.ROWS_PER_PAGE else ""
            fig, axes = PlotStyle.page(title + part, note=note)
            ax = axes[0][0]
            PlotStyle.hide(ax)
            cells = [["" if v is None else str(v) for v in row] for row in chunk]
            # each column as wide as its longest text; a header counts 1.2 times, because bold letters are wider
            # (so the headers of a wide table do not run into each other)
            longest = [max(1.2 * len(str(h)), *(len(row[i]) for row in cells)) + 2 for i, h in enumerate(header)]
            widths = [n / sum(longest) for n in longest]
            table = ax.table(cellText=cells, colLabels=header, colWidths=widths, loc="upper left",
                             cellLoc="left", colLoc="left")
            table.auto_set_font_size(False)
            table.set_fontsize(min(8.0, 8.0 * self.MAX_CHARS / sum(longest)))   # 8, or smaller for a wide table
            table.scale(1, 1.25)
            for (r, _), cell in table.get_celld().items():
                cell.set_edgecolor(PlotStyle.GRID)
                if r == 0:
                    cell.set_text_props(fontweight="bold", color=PlotStyle.INK)
                elif highlight is not None and highlight(chunk[r - 1]):
                    cell.set_text_props(fontweight="bold")
            self.add(fig)

    def close(self) -> None:
        """Write the date into the PDF and close the file."""
        self.pdf.infodict()["CreationDate"] = datetime.datetime.now()
        self.pdf.close()
        self.pdf = None
