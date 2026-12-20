# KidevalNorm.py
"""KIDEVAL's norm for MLU: the mean and SD of its database for each 6-month age band, and score B."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path


class KidevalNorm:
    """KIDEVAL's MLU norm, read from KIDEVAL outputs made with the database comparison.

    Each output (.xls, as CLAN writes it) was made for one age band, e.g. kideval +leng +t*CHI: +dtoyplay~"2;0-2;5".
    Under its file rows it has the rows 'Mean Database', 'SD Database' and 'Number files', and below them the line
    'Database keywords: 2;0-2;5'. Only the column MLU_Morphemes is used. The mean and SD come from KIDEVAL's database,
    not from the files that were run, so every output of the same band must give the same numbers (checked).

    Score B of a sample = (MLU - the database mean of its band) / the database SD of its band.
    The band is taken from the age as written, in whole months: 1;11.20 is in 1;6-1;11.
    """

    NS = "{urn:schemas-microsoft-com:office:spreadsheet}"   # the XML namespace of CLAN's .xls files
    BAND = 6                                                # months per KIDEVAL age band
    COLUMN = "MLU_Morphemes"
    LINE = 1.0                                              # the first SD line: below -1 low, above +1 high
    LINE2 = 2.0                                             # the second SD line: below -2 very low, above +2 very high
    GROUPS = ("very low", "low", "typical", "high", "very high")    # lowest first: further right is higher

    def __init__(self, folders: list[Path]):
        """Read every KIDEVAL output in the folders (a folder that does not exist is skipped).

        Args:
            folders: The folders with the KIDEVAL outputs (one or more outputs per age band).

        Raises:
            ValueError: If no output is found, an output has no MLU_Morphemes database rows, or two outputs of one
                band disagree.
        """
        self.folders = [f for f in folders if f.is_dir()]
        self.bands: dict[str, tuple[float, float, int]] = {}   # band, e.g. '2;0-2;5' -> (mean, SD, number of files)
        self.database = ""                                      # e.g. 'engu toyplay TD', from 'Database type:'
        self.outputs = 0                                        # how many outputs were read
        for folder in self.folders:
            for path in sorted(folder.glob("*.xls")):
                if not path.name.startswith("~$"):      # Excel's lock file while an output is open in Excel
                    self.read(path)
        if not self.bands:
            raise ValueError("No KIDEVAL output with a database comparison found in "
                             + ", ".join(str(f) for f in folders))

    def read(self, path: Path) -> None:
        """Read one KIDEVAL output: its band, and the database mean, SD and number of files of MLU_Morphemes.

        Args:
            path: The .xls file.

        Raises:
            ValueError: If the output has no band or no database rows, or the band was already read with other numbers.
        """
        try:
            table = self.read_table(path)
        except ET.ParseError as e:
            raise ValueError(f"{path.name}: not a KIDEVAL output as CLAN writes it ({e})") from e
        if not table or self.COLUMN not in table[0]:
            raise ValueError(f"{path.name}: no column {self.COLUMN}")
        col = table[0].index(self.COLUMN)
        found: dict[str, str] = {}
        band = ""
        for row in table:
            first = row[0] if row else ""
            if first in ("Mean Database", "SD Database", "Number files") and col < len(row):
                found[first] = row[col]
            elif first.startswith("Database keywords:"):
                band = first.split(":", 1)[1].strip()
            elif first.startswith("Database type:"):
                database = first.split(":", 1)[1].strip()
                if self.database and database != self.database:
                    raise ValueError(f"{path.name}: database {database}, another output used {self.database}")
                self.database = database
        if not band or len(found) < 3:
            raise ValueError(f"{path.name}: not a KIDEVAL output with a database comparison (band or database rows "
                             f"missing)")
        try:
            numbers = (float(found["Mean Database"]), float(found["SD Database"]),
                       int(float(found["Number files"])))
        except ValueError as e:
            raise ValueError(f"{path.name}: a database number is not a number ({e})") from e
        if band in self.bands and self.bands[band] != numbers:
            raise ValueError(f"{path.name}: band {band} gives {numbers}, another output gave {self.bands[band]}")
        self.bands[band] = numbers
        self.outputs += 1

    def read_table(self, path: Path) -> list[list[str]]:
        """Read a .xls file as CLAN writes it: 'XML Spreadsheet 2003' text, where a cell may skip columns (ss:Index).

        Args:
            path: The .xls file.

        Returns:
            The rows of the sheet, each a list of cell texts.
        """
        table = []
        for row in ET.parse(path).getroot().iter(self.NS + "Row"):
            values: list[str] = []
            for cell in row.findall(self.NS + "Cell"):
                index = cell.get(self.NS + "Index")
                if index is not None:
                    values += [""] * (int(index) - 1 - len(values))
                data = cell.find(self.NS + "Data")
                values.append("" if data is None or data.text is None else data.text.strip())
            table.append(values)
        return table

    @classmethod
    def band_of(cls, age: float) -> str:
        """The KIDEVAL age band of an age, written as KIDEVAL writes it.

        Args:
            age: The age in months.

        Returns:
            The band, e.g. '1;6-1;11' for 23.6 months (1;11.18) or '2;0-2;5' for 24.0 months.
        """
        start = math.floor(age + 1e-9) // cls.BAND * cls.BAND      # 1e-9: 24 months stored as 23.999... stays 24
        end = start + cls.BAND - 1
        return f"{start // 12};{start % 12}-{end // 12};{end % 12}"

    def score(self, mlu: float, age: float) -> float | None:
        """Score B: how many database SDs the MLU is from the database mean of its age band.

        Args:
            mlu: The sample's MLU (our count).
            age: The sample's age in months.

        Returns:
            (MLU - mean) / SD, or None if KIDEVAL's norm for the band was not read.
        """
        norm = self.bands.get(self.band_of(age))
        if norm is None:
            return None
        mean, sd, _ = norm
        return (mlu - mean) / sd

    @classmethod
    def group(cls, score: float) -> str:
        """The group of a score, by the 1 and 2 SD lines (CLAN's EVAL marks 1 SD or more with '*' and 2 SD or more
        with '**').

        Args:
            score: An SD score.

        Returns:
            'very low' (below -2), 'low' (-2 to -1), 'typical' (-1 to +1), 'high' (+1 to +2) or 'very high'
            (above +2).
        """
        if score < -cls.LINE2:
            return "very low"
        if score < -cls.LINE:
            return "low"
        if score > cls.LINE2:
            return "very high"
        if score > cls.LINE:
            return "high"
        return "typical"

    def lines(self) -> list[str]:
        """The norms as console lines.

        Returns:
            One line per band, e.g. '2;0-2;5: mean 2.813, SD 1.023 (429 database files)'.
        """
        out = [f"KIDEVAL's norm ({self.outputs} outputs, database {self.database or 'not named'}):"]
        for band, (mean, sd, n) in sorted(self.bands.items(), key=lambda kv: self.start(kv[0])):
            out.append(f"  {band}: mean {mean:.3f}, SD {sd:.3f} ({n} database files)")
        return out

    @staticmethod
    def start(band: str) -> int:
        """The first month of a band, for sorting.

        Args:
            band: A band as KIDEVAL writes it, e.g. '2;6-2;11'.

        Returns:
            The first month, e.g. 30.
        """
        m = re.match(r"(\d+);(\d+)", band)
        return int(m.group(1)) * 12 + int(m.group(2)) if m else 0
