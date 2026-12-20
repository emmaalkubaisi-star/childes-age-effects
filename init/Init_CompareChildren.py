# Init_CompareChildren.py
"""The data overview: what data do we have, and what goes into the analysis?

Run on your own computer; saves Results\\compare_children.xlsx. main-init.py runs the four Init programs one after the
other; this one alone: python init\\Init_CompareChildren.py

The three Init programs each answer one question:
  compare_children.xlsx (this program)     what data do we have, and what goes into the analysis? (Methods, report)
  corpora_check.xlsx (Init_CorporaCheck)   is anything wrong with the files? (checked before the analysis)
  repetitions.xlsx (Init_Repetitions)      how much do the children repeat, and how is it marked?
The file problems (ASR files, files with no target child, files that could not be read) are only there.

Sample = one target child in one file (Garvey files have two target children, so one file gives two samples).
The samples come from Corpus.samples(), so they are the same samples as in the analysis:
  - usable utterance = the child's main-tier line with no xxx, yyy or www, at least one spoken word, and a %mor
    tier with at least one word on it.
  - a sample is used in the analysis when it has at least 50 usable utterances and a known age.
  - ages: known wrong @ID ages are corrected (Corpus.AGE_FIXES), as in the analysis. The ages as written in the
    files, and every correction, are in corpora_check.xlsx, sheet File problems.
  - files with an ASR comment and files with no target child give no samples.
Corpora: the five in Corpus.USED (Champaign, Garvey, Gleason, Manchester, Wells).
Age in months = years * 12 + months + days / 30.4375 (the average month length, 365.25 / 12).
Ages are shown as y;mm in whole months, rounded down. Age bands are half years: 2;06+ = 2;06 to 2;11.
The RQ2 pairs and their shared ages come from CorpusPair (see CorpusPair.py).

This file holds ChildrenComparison (reads the samples of every corpus and makes the sheets of
compare_children.xlsx) and main().
"""
from __future__ import annotations

import statistics
import sys
from collections import defaultdict
from pathlib import Path

# The project folder = the folder above init\ (this file is in init\)
# Another folder can be given when running: python init\Init_CompareChildren.py D:\some\other\folder
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))        # so that common\ is found when this file is run on its own

from common.Age import Age  # noqa: E402  (after the line above)
from common.ChildCodes import ChildCodes  # noqa: E402  (after the line above)
from common.Corpus import Corpus  # noqa: E402  (after the line above)
from common.CorpusPair import CorpusPair  # noqa: E402  (after the line above)
from common.ExcelBook import ExcelBook  # noqa: E402  (after the line above)
from common.Sample import Sample  # noqa: E402  (after the line above)


class ChildrenComparison:
    """The samples of every corpus (add_corpus(), from Corpus.samples()) and the rows for each sheet of
    compare_children.xlsx: per corpus, per age band, per RQ2 pair, per child and per sample."""

    BAND_MONTHS = 6                                 # age band width: half a year
    LOW, VERY_LOW = 100, 50                         # "fewer than" limits for short samples (50 = Corpus.MIN_UTTERANCES)

    # The notes of the About sheet, one note per row (the data folder is added when the file is saved).
    ABOUT = [
        "This file answers: what data do we have, and what goes into the analysis? "
        "Whether anything is wrong with the files is in corpora_check.xlsx (Init_CorporaCheck.py).",

        "Sample: one target child in one file. Garvey files have two children, so one file gives two samples. "
        "Files with an ASR comment and files with no target child give no samples (they are listed in "
        "corpora_check.xlsx, sheet File problems).",

        "Usable utterance: a target child's main-tier line with no "
        "xxx, yyy or www, at least one spoken word (not only 0, fillers like &-um, sounds like &=laughs, or "
        "punctuation), and a %mor tier with at least one word. Wrapped lines are joined first.",

        "Used (in the analysis): at least 50 usable utterances and a known age. Otherwise the reason is given "
        "(sheet Samples).",

        "Summary: Samples < 50 / < 100 = samples with fewer usable utterances than that. "
        "Children at 2+ ages = children recorded at more than one age "
        "(in Gleason the mother and father sessions are usually a few weeks apart, "
        "so most Gleason children count here although the corpus is cross-sectional). "
        "Sample min/median/max: usable utterances per sample. "
        "Child total: all samples of a child added together.",

        "Ages: known wrong @ID ages are corrected (Corpus.AGE_FIXES), as in the analysis; the ages as written "
        "and every correction are in corpora_check.xlsx, sheet File problems. "
        "Age in months = years x 12 + months + days / 30.4375. "
        "Ages as y;mm are whole months, rounded down.",

        "Age bands: 2;06+ means 2;06 to 2;11 (half-year steps, by whole months).",

        "RQ2 pairs: for each pair (A Manchester vs Wells, B Gleason vs Garvey, C Manchester vs Champaign), the "
        "shared ages and the children and samples of each corpus there (used samples only). "
        "Shared ages: the overlap, from the older of the two youngest ages to the younger of the two oldest ages. "
        "Every used sample inside it is counted; nothing is trimmed (see common\\CorpusPair.py for why).",

        "RQ2 pairs by age: the same, per half-year band of the shared ages. The first and last band may be only "
        "partly inside the shared ages; they count only the samples inside them.",

        "Corpora: Champaign, Garvey, Gleason, Manchester and Wells (Corpus.USED). "
        "Files used: "
        "Champaign parent sessions only (folders ending in P); "
        "Gleason Mother and Father lab sessions only (not Dinner); "
        "every file in Garvey, Manchester and Wells. "
        "Files used and not used are counted in corpora_check.xlsx.",
    ]

    def __init__(self, data_folder: Path):
        """Start an empty comparison; add_corpus() adds the corpora.

        Args:
            data_folder: The folder with the corpora (shown on the About sheet).
        """
        self.data_folder = data_folder              # shown on the About sheet
        self.corpora: list[str] = []                # in the order they were added
        self.samples: list[Sample] = []
        self.pairs: list[CorpusPair] = []           # made by make_pairs() once every corpus is added

    # ---- reading ----
    def add_corpus(self, corpus: Corpus) -> None:
        """Add the samples of one corpus (from Corpus.samples(), with no measures; its file problems are not kept).

        Args:
            corpus: The corpus to add.
        """
        self.corpora.append(corpus.name)
        samples, _ = corpus.samples([])
        self.samples += samples

    def make_pairs(self) -> None:
        """Make the three RQ2 pairs from the samples of every corpus.

        Call it after every corpus is added. Each pair uses only the samples inside its shared ages (see
        CorpusPair.py).
        """
        by_corpus = defaultdict(list)
        for s in self.samples:
            by_corpus[s.corpus].append(s)
        self.pairs = CorpusPair.all(by_corpus)

    # ---- small helpers ----
    @staticmethod
    def ymm(age: float | None) -> str:
        """Show an age in months as y;mm (whole months, rounded down).

        Args:
            age: The age in months, or None.

        Returns:
            The age as y;mm text (e.g. 30.5 months gives '2;06'), or an empty text if the age is None.
        """
        return Age.fmt(age) if age is not None else ""

    @staticmethod
    def r2(x: float | None) -> float | None:
        """Round a number to 2 decimals.

        Args:
            x: The number, or None.

        Returns:
            The rounded number, or None if x is None.
        """
        return round(x, 2) if x is not None else None

    def of(self, corpus: str) -> list[Sample]:
        """Get the samples of one corpus.

        Args:
            corpus: The corpus name.

        Returns:
            A list of the corpus's samples, in the order they were read.
        """
        return [s for s in self.samples if s.corpus == corpus]

    def console_line(self, corpus: str) -> str:
        """Make a short summary line of one corpus for the console.

        It can be compared with the last compare_children.xlsx to see whether anything changed.

        Args:
            corpus: The corpus name.

        Returns:
            One line of text: samples, samples used, children, children used, and the median number of usable
            utterances per sample.
        """
        samples = self.of(corpus)
        used = [s for s in samples if not s.excluded]
        median = statistics.median(s.utterances for s in samples) if samples else None
        return (f"{corpus:<11} samples {len(samples):>4}, used {len(used):>4}, children "
                f"{len({s.child for s in samples}):>3}, used {len({s.child for s in used}):>3}, "
                f"median usable utterances per sample {median}")

    # ---- rows for each sheet ----
    def summary_rows(self) -> list[tuple]:
        """Make the rows for the Summary sheet.

        Returns:
            A list containing one row per corpus, with the columns of the Summary sheet (see save()). A corpus with no
            samples gets zeros and empty cells.
        """
        child_rows = self.child_rows()
        rows = []
        for corpus in self.corpora:
            samples = self.of(corpus)
            if not samples:                             # corpus folder with no usable files
                rows.append((corpus, 0, 0, 0, 0, 0, 0, 0) + (None,) * 8)
                continue
            used = [s for s in samples if not s.excluded]
            per_sample = sorted(s.utterances for s in samples)
            per_child = sorted(r[5] for r in child_rows if r[0] == corpus)      # total utterances per child
            ages = [s.age for s in samples if s.age is not None]
            rows.append((corpus, len(samples), len(used),
                         sum(n < self.VERY_LOW for n in per_sample), sum(n < self.LOW for n in per_sample),
                         len(per_child), len({s.child for s in used}),
                         sum(1 for r in child_rows if r[0] == corpus and r[4] > 1),          # children at 2+ ages
                         self.ymm(min(ages)) if ages else "", self.ymm(max(ages)) if ages else "",
                         per_sample[0], statistics.median(per_sample), per_sample[-1],
                         per_child[0], statistics.median(per_child), sum(n < self.LOW for n in per_child)))
        return rows

    def band_rows(self) -> list[tuple]:
        """Make the rows for the Age bands sheet: the samples of each corpus per half-year age band.

        Returns:
            A list containing one row per corpus and age band: corpus name, age band (e.g. 2;06+), the first month of
            the band, samples, samples used, and samples with fewer than VERY_LOW and fewer than LOW usable
            utterances. Samples with no age are in a band called 'no age'.
        """
        bands = defaultdict(lambda: [0, 0, 0, 0])       # samples, used, under VERY_LOW, under LOW
        for s in self.samples:
            start = int(s.age) // self.BAND_MONTHS * self.BAND_MONTHS if s.age is not None else -1
            b = bands[(s.corpus, start)]
            b[0] += 1
            b[1] += not s.excluded
            b[2] += s.utterances < self.VERY_LOW
            b[3] += s.utterances < self.LOW
        return [(corpus, f"{Age.fmt(band)}+" if band >= 0 else "no age", band if band >= 0 else None, *v)
                for (corpus, band), v in sorted(bands.items())]

    def child_rows(self) -> list[tuple]:
        """Make the rows for the Children sheet.

        Returns:
            A list containing one row per child, sorted by corpus and child: corpus name, child, samples, samples
            used, ages recorded (the number of different ages), total usable utterances, and the first and last age
            as y;mm and in months.
        """
        kids = defaultdict(lambda: {"samples": 0, "used": 0, "total": 0, "ages": []})
        for s in self.samples:
            k = kids[(s.corpus, s.child)]
            k["samples"] += 1
            k["used"] += not s.excluded
            k["total"] += s.utterances
            if s.age is not None:
                k["ages"].append(s.age)
        rows = []
        for (corpus, child), k in sorted(kids.items()):
            lo, hi = (min(k["ages"]), max(k["ages"])) if k["ages"] else (None, None)
            rows.append((corpus, child, k["samples"], k["used"], len(set(k["ages"])), k["total"],
                         self.ymm(lo), self.ymm(hi), self.r2(lo), self.r2(hi)))
        return rows

    def sample_rows(self) -> list[tuple]:
        """Make the rows for the Samples sheet.

        Returns:
            A list containing one row per sample: corpus name, child, file, age as y;mm and in months, usable
            utterances, and 'yes' if the sample is used in the analysis (otherwise the reason it is not used).
        """
        return [(s.corpus, s.child, s.file, self.ymm(s.age), self.r2(s.age), s.utterances, s.excluded or "yes")
                for s in self.samples]

    def save(self, path: Path) -> None:
        """Write compare_children.xlsx with all its sheets.

        Args:
            path: Where to save the Excel file.
        """
        book = ExcelBook()
        book.add_sheet("Summary",
                       ["Corpus", "Samples", "Samples used", f"Samples < {self.VERY_LOW}", f"Samples < {self.LOW}",
                        "Children", "Children used", "Children at 2+ ages", "Youngest", "Oldest", "Sample min",
                        "Sample median", "Sample max", "Child total min", "Child total median",
                        f"Children < {self.LOW}"],
                       self.summary_rows(), max_width=16)
        book.add_sheet("Age bands",
                       ["Corpus", "Age band", "Band start (months)", "Samples", "Samples used",
                        f"Samples < {self.VERY_LOW}", f"Samples < {self.LOW}"],
                       self.band_rows())
        book.add_sheet("RQ2 pairs", ["Pair", "Differ in", "Corpus", "Shared ages", "Children", "Samples"],
                       [r for p in self.pairs for r in p.summary_rows()], max_width=22)
        book.add_sheet("RQ2 pairs by age", ["Pair", "Age band", "Band start (months)", "Corpus 1", "Children 1",
                                            "Samples 1", "Corpus 2", "Children 2", "Samples 2"],
                       [r for p in self.pairs for r in p.band_rows()], max_width=22)
        book.add_sheet("Children",
                       ["Corpus", "Child", "Samples", "Samples used", "Ages recorded", "Total utterances",
                        "First age", "Last age", "First age (months)", "Last age (months)"],
                       self.child_rows())
        book.add_sheet("Samples", ["Corpus", "Child", "File", "Age", "Age (months)", "Usable utterances",
                                   "Used in the analysis"],
                       self.sample_rows(), max_width=40)
        book.add_sheet("About", ["Note"], [(t,) for t in self.ABOUT] + [(f"Data folder: {self.data_folder}",)],
                       max_width=130)
        book.save(path)


def main(base: Path = BASE) -> None:
    """Read every corpus in TrainingData and save compare_children.xlsx in the Results folder.

    Prints one line per corpus and one per RQ2 pair, to compare with the last run.

    Args:
        base: The project folder: the folder above init\\, unless another folder is given when running.
    """
    root = base / "TrainingData"
    results = base / "Results"                  # all program results go here
    out = results / "compare_children.xlsx"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")

    folders, skipped = Corpus.folders(root)
    if skipped:
        print(f"Not used (left out of the project): {', '.join(skipped)}")

    ChildCodes.start(base)                      # no child names in Results: codes (key in Private\child_codes.xlsx)
    comparison = ChildrenComparison(root)
    for folder in folders:
        comparison.add_corpus(Corpus(folder))
        print(comparison.console_line(folder.name))  # check these against the last compare_children.xlsx
    ChildCodes.register(comparison.samples)

    # the RQ2 pairs at their shared ages
    comparison.make_pairs()
    for pair in comparison.pairs:
        print(pair.console_line())

    results.mkdir(exist_ok=True)
    try:
        comparison.save(out)
        ChildCodes.save()
    except PermissionError as e:
        sys.exit(f"Could not save {e.filename}. Close it in Excel and run again.")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
