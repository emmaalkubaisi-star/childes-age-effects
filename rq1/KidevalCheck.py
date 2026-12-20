# KidevalCheck.py
"""Our MLU in morphemes next to KIDEVAL's, for every sample that both have."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook

from common.Age import Age
from common.Sample import Sample


class KidevalCheck:
    """Our MLU next to KIDEVAL's MLU_Morphemes for every sample RQ1 uses: a check that our morpheme count agrees
    with CLAN's, not an RQ1 test.

    KIDEVAL's outputs: the .xls (or .xlsx) files that KIDEVAL writes in CLAN, run with no database comparison, all in
    one folder (KidEval\\all_files). Each output file is named after the folder it was run in when the files of that
    run have no folder in KIDEVAL's File column (e.g. Champaign.21p.kideval.xls, Gleason.father.kideval.xls).

    Which sample a KIDEVAL row belongs to: the same corpus (KIDEVAL's Corpus, from @ID), the same file name and the
    same speaker code. When several samples fit (the same file name in several folders):
    1. the folder: the one in KIDEVAL's File column, or else a part of the output file's name (21p, father);
    2. the age: KIDEVAL's Age(Month) against our age written the way KIDEVAL writes it (kideval_month()).
    Every sample is looked at, also the ones RQ1 leaves out (e.g. fewer than 50 utterances). For the files whose @ID
    age is corrected (Corpus.AGE_FIXES) or missing, the folder or the file name decides, not the age.

    The difference = our MLU minus KIDEVAL's. The average and the largest are taken with the sign ignored, so
    differences up and down do not cancel out.
    """

    NS = "{urn:schemas-microsoft-com:office:spreadsheet}"   # the XML names in CLAN's .xls files
    NOT_USED, UNCLEAR, NO_MLU = "not used", "unclear", "no MLU"

    def __init__(self, folder: Path):
        """Set up the check; run() reads KIDEVAL's outputs and matches them.

        Args:
            folder: The folder with KIDEVAL's output files (KidEval\\all_files).
        """
        self.folder = folder
        self.pairs: list[tuple[dict, Sample]] = []      # (KIDEVAL row, our sample), for the samples compared
        self.skipped: dict[str, int] = {self.NOT_USED: 0, self.UNCLEAR: 0, self.NO_MLU: 0}
        self.why_not = ""                                 # why the check did not run ('' if it ran)
        self.order: list[str] = []                        # the corpora in the order of the samples

    # ---- KIDEVAL's side ----
    def kideval_rows(self) -> list[dict]:
        """Read every KIDEVAL row that is a file (not a database or +/-SD row) from the .xls and .xlsx files.

        Returns:
            One dict per row, column name -> value, plus 'File' (the file name as KIDEVAL wrote it) and 'Output'
            (the name of the output file it came from, in small letters).
        """
        rows = []
        for path in sorted(self.folder.iterdir()):
            if path.name.startswith("~$"):              # Excel's lock file while the workbook is open
                continue
            if path.suffix.lower() == ".xls":
                table = self.read_spreadsheet_xml(path)
            elif path.suffix.lower() == ".xlsx":
                table = self.read_xlsx(path)
            else:
                continue
            if not table:
                continue
            header = table[0]
            file_col = next((i for i, h in enumerate(header) if h.startswith("File")), None)
            if file_col is None or "MLU_Morphemes" not in header:
                continue
            for values in table[1:]:
                row = dict(zip(header, values))
                if row.get(header[file_col], "").lower().endswith(".cha"):
                    row["File"] = row[header[file_col]]
                    row["Output"] = path.name.lower()
                    rows.append(row)
        return rows

    def read_spreadsheet_xml(self, path: Path) -> list[list[str]]:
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

    @staticmethod
    def read_xlsx(path: Path) -> list[list[str]]:
        """Read a KIDEVAL output that was saved again as .xlsx in Excel.

        Args:
            path: The .xlsx file.

        Returns:
            The rows of the first sheet, each a list of cell texts.
        """
        book = load_workbook(path, read_only=True)
        try:
            return [["" if v is None else str(v).strip() for v in row]
                    for row in book.active.iter_rows(values_only=True)]
        finally:
            book.close()                                 # (on Windows the file stays locked otherwise)

    # ---- our side ----
    @staticmethod
    def code(s: Sample) -> str:
        """The speaker code of the sample's child, as in KIDEVAL's Code column.

        Args:
            s: The sample.

        Returns:
            'CHI', or for the second child of a Garvey file its own code (its child key), e.g. ANN.
        """
        if s.corpus == "Garvey" and s.child != Path(s.file.replace("\\", "/")).stem[:3].upper():
            return s.child
        return "CHI"

    @staticmethod
    def kideval_month(age: float) -> int:
        """Our age in months written the way KIDEVAL writes Age(Month): the whole months, plus one when the days
        are 15 or more (1;05.28 = 18, 1;05.14 = 17). Used only to find a KIDEVAL row's sample.

        Args:
            age: Our age in months (years x 12 + months + days / 30.4375, see Age.py).

        Returns:
            KIDEVAL's age in whole months.
        """
        whole = math.floor(age + 1e-9)
        days = round((age - whole) * Age.DAYS_PER_MONTH)
        return whole + (1 if days >= 15 else 0)

    # ---- matching ----
    def run(self, samples: dict[str, list[Sample]]) -> None:
        """Read KIDEVAL's outputs and pair each row with its sample. If the folder is missing or holds no KIDEVAL
        output, the check does not run and why_not says why.

        Args:
            samples: Every sample (used and left out), grouped by corpus name.
        """
        if not self.folder.is_dir():
            self.why_not = f"no folder {self.folder}"
            return
        rows = self.kideval_rows()
        if not rows:
            self.why_not = f"no KIDEVAL output (.xls or .xlsx with MLU_Morphemes) in {self.folder}"
            return
        self.order = list(samples)
        by_name: dict[str, list[Sample]] = {}           # file name in small letters -> the samples of that name
        for corpus in samples.values():
            for s in corpus:
                by_name.setdefault(self.file_name(s.file), []).append(s)
        found: list[tuple[dict, Sample]] = []
        for row in rows:
            fits = self.fitting(row, by_name.get(self.file_name(row["File"]), []))
            if not fits:                                 # a file the project does not use
                self.skipped[self.NOT_USED] += 1
            elif len(fits) > 1:
                self.skipped[self.UNCLEAR] += 1
            elif fits[0].excluded or fits[0].measures.get("MLU") is None:
                self.skipped[self.NOT_USED] += 1
            elif self.kideval_mlu(row) is None:
                self.skipped[self.NO_MLU] += 1
            else:
                found.append((row, fits[0]))
        rows_on = Counter(id(s) for _, s in found)
        for row, s in found:
            if rows_on[id(s)] > 1:                       # two KIDEVAL rows on one sample: neither is trusted
                self.skipped[self.UNCLEAR] += 1
            else:
                self.pairs.append((row, s))

    @staticmethod
    def file_name(path: str) -> str:
        """The file name without its folders, in small letters.

        Args:
            path: A file path as KIDEVAL or Sample writes it, e.g. Anne\\011007.cha.

        Returns:
            The file name, e.g. 011007.cha.
        """
        return path.replace("/", "\\").split("\\")[-1].lower()

    def fitting(self, row: dict, named: list[Sample]) -> list[Sample]:
        """The samples a KIDEVAL row can belong to (see the class notes): one when the row is found.

        Args:
            row: One KIDEVAL row.
            named: Our samples with the row's file name, in all corpora.

        Returns:
            The samples that still fit after the corpus, the speaker code, the folder and the age: none (a file
            the project does not use), one, or more than one (the row cannot be placed).
        """
        parts = row["File"].replace("/", "\\").split("\\")
        folder = parts[-2].lower() if len(parts) > 1 else ""
        fits = [s for s in named if self.code(s) == row.get("Code", "CHI")]
        same_corpus = [s for s in fits if s.corpus.lower() == row.get("Corpus", "").lower()]
        if same_corpus:
            fits = same_corpus
        if folder:                                       # KIDEVAL names the folder: only samples in that folder
            fits = [s for s in fits if s.folder.lower() == folder]
        elif len(fits) > 1:                              # else a part of the output file's name, e.g. 21p, father
            hints = set(re.split(r"[^a-z0-9]+", row["Output"]))
            fits = [s for s in fits if s.folder.lower() in hints] or fits
        if len(fits) > 1:
            month = self.age_month(row)
            fits = [s for s in fits if s.age is not None and self.kideval_month(s.age) == month] or fits
        return fits

    @staticmethod
    def age_month(row: dict) -> int | None:
        """KIDEVAL's Age(Month) of a row.

        Args:
            row: One KIDEVAL row.

        Returns:
            The age in whole months, or None if it is not a number.
        """
        try:
            return int(float(row.get("Age(Month)", "")))
        except ValueError:
            return None

    @staticmethod
    def kideval_mlu(row: dict) -> float | None:
        """KIDEVAL's MLU in morphemes of a row.

        Args:
            row: One KIDEVAL row.

        Returns:
            MLU_Morphemes, or None when KIDEVAL gives none (NA).
        """
        try:
            return float(row["MLU_Morphemes"])
        except ValueError:
            return None

    # ---- the results ----
    def corpus_rows(self) -> list[tuple]:
        """One row per corpus and one for all corpora together.

        Returns:
            (corpus, samples compared, average difference, largest difference); the differences with the sign
            ignored, rounded to 3 decimals. An empty list if the check did not run.
        """
        by: dict[str, list[float]] = {}
        for row, s in self.pairs:
            by.setdefault(s.corpus, []).append(abs(s.measures["MLU"] - self.kideval_mlu(row)))
        out = [(c, len(by[c]), round(sum(by[c]) / len(by[c]), 3), round(max(by[c]), 3)) for c in self.order if c in by]
        every = [x for d in by.values() for x in d]
        if every:
            out.append(("All", len(every), round(sum(every) / len(every), 3), round(max(every), 3)))
        return out

    def sample_rows(self) -> list[tuple]:
        """One row per sample compared.

        Returns:
            (corpus, child, file, age in months, our utterances, KIDEVAL's MLU utterances, our MLU, KIDEVAL's MLU,
            difference = ours minus KIDEVAL's), the MLU and the difference rounded to 3 decimals.
        """
        out = []
        for row, s in self.pairs:
            ours, theirs = s.measures["MLU"], self.kideval_mlu(row)
            utts = row.get("MLU_Utts", "")
            out.append((s.corpus, s.child, s.file, round(s.age, 2), s.utterances,
                        int(utts) if utts.isdigit() else utts, round(ours, 3), theirs, round(ours - theirs, 3)))
        return out

    def skipped_text(self) -> str:
        """The KIDEVAL rows that were not compared, in words.

        Returns:
            For example '66 are samples RQ1 does not use', or '' if every row was compared.
        """
        parts = [f"{self.skipped[self.NOT_USED]} are samples RQ1 does not use (or files the project does not use)",
                 f"{self.skipped[self.UNCLEAR]} fit more than one sample",
                 f"{self.skipped[self.NO_MLU]} have no MLU in KIDEVAL"]
        return ", ".join(p for p, key in zip(parts, (self.NOT_USED, self.UNCLEAR, self.NO_MLU)) if self.skipped[key])

    def console_lines(self) -> list[str]:
        """The check for the console: a table per corpus and the rows not compared.

        Returns:
            The lines to print.
        """
        if self.why_not:
            return [f"Check against KIDEVAL (MLU in morphemes): not run, {self.why_not}"]
        lines = ["Check against KIDEVAL (MLU in morphemes), difference = ours minus KIDEVAL's, sign ignored:",
                 f"  {'Corpus':<11} {'Samples':>7} {'Average difference':>19} {'Largest difference':>19}"]
        for corpus, n, average, largest in self.corpus_rows():
            lines.append(f"  {corpus:<11} {n:>7} {average:>19.3f} {largest:>19.3f}")
        if self.skipped_text():
            lines.append("  KIDEVAL rows not compared: " + self.skipped_text())
        return lines
