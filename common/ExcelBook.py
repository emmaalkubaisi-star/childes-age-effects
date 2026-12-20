# ExcelBook.py
"""An Excel file built sheet by sheet, all sheets with the same simple layout."""
from __future__ import annotations

from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

from common.ChildCodes import ChildCodes


class ExcelBook:
    """An Excel file built sheet by sheet: bold header row, filter buttons, top row frozen, readable column widths."""

    def __init__(self):
        """Start an empty Excel file (no sheets yet; add_sheet() adds them)."""
        self.wb = Workbook()
        self.wb.remove(self.wb.active)               # start without the empty default sheet

    @staticmethod
    def clean(v):
        """Remove characters Excel cannot store (e.g. the CHAT time-code bullet \\x15).

        Args:
            v: One cell value.

        Returns:
            The value without those characters (a value that is not text is returned as it is).
        """
        return ILLEGAL_CHARACTERS_RE.sub("", v) if isinstance(v, str) else v

    def add_sheet(self, title: str, header: list[str], rows: list[tuple], max_width: int = 45) -> None:
        """Add one sheet: the header row in bold, then the rows, with filter buttons, the top row frozen and column
        widths that fit the text. When a program has started ChildCodes, children and files are shown as codes, not
        names (ChildCodes.code_rows).

        Args:
            title: The sheet name.
            header: The column names.
            rows: The rows, one tuple each.
            max_width: The widest a column may be, in characters.
        """
        rows = ChildCodes.code_rows(header, rows)
        ws = self.wb.create_sheet(title)
        ws.append(header)
        for row in rows:
            ws.append([self.clean(v) for v in row])
            for cell in ws[ws.max_row]:
                if cell.data_type == "f":
                    cell.data_type = "s"                 # text starting with '=' is text, not a formula
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for i, h in enumerate(header, 1):
            width = max([len(str(h))] + [len(str(row[i - 1])) for row in rows])
            ws.column_dimensions[get_column_letter(i)].width = min(width + 2, max_width)

    def save(self, path: Path) -> None:
        """Save the Excel file. Gives a PermissionError if the file is open in Excel.

        Args:
            path: Where to save the file.
        """
        self.wb.save(path)                           # PermissionError if the file is open in Excel
