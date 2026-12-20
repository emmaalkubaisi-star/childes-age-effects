# SensitivityTest.py
"""The two RQ2 sensitivity tests: RQ2 run again on data changed in one way, and compared with the main run."""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

from openpyxl import load_workbook

from common.Age import Age
from common.ChildCodes import ChildCodes
from common.Corpus import Corpus
from common.CorpusPair import CorpusPair
from common.Measures import Measure
from common.Sample import Sample
from rq1.AgeTest import AgeTest
from rq1.Rmcorr import Rmcorr
from rq1.Spearman import Spearman
from rq2.MixedModels import MixedModels
from rq2.RQ2Analysis import RQ2Analysis
from rq2.RQ2Excel import RQ2Excel
from rq2.SensitivityReport import SensitivityReport


class SensitivityTest:
    """One sensitivity test of RQ2: the RQ2 analysis (RQ2Analysis, not changed in any way) run on
    data changed in one way, then compared with the main run on the usual data, verdict by verdict.

    A child class says how the data change (change()) and what that means (KEY, LABEL, TITLE, WHAT):
    - ShortWellsTest (test 1, less strict data): the short Wells files are used again
    - StricterDataTest (test 2, stricter data): the thin end bands and the RQ1 outliers are left out
    The data are changed on copies of the samples, so the main run keeps its own.

    When a test's result counts as small: no verdict of a pair and measure changes between 'replicated' and 'not
    replicated', at any margin or band (BIG). A move between either of these and 'inconclusive' (or 'no age effect')
    is small. conclusion() says which of the two a test's result is.

    Each test saves its own Excel file and its own PDF (save()): Results\\RQ2_results_<KEY>.xlsx starts with the
    comparison with the main run, then holds all the usual RQ2 sheets; Results\\RQ2_report_<KEY>.pdf holds the usual
    RQ2 plots (plots only). Both from the run on the changed data.
    """

    KEY = ""                     # in the file names, e.g. 'test1' -> RQ2_results_test1.xlsx
    LABEL = ""                   # e.g. 'sensitivity test 1', at the top right of every PDF page
    TITLE = ""                   # the first line of the sheet About this test
    WHAT: tuple[str, ...] = ()   # what the test changes, one paragraph per line
    BIG = {"replicated", "not replicated"}    # a change between these two is big; any other change is small
    SAME, SMALL, LARGE = "same", "small", "BIG"   # the three kinds of change (sheet Compared with main)
    ADDED, LEFT_OUT, VALUE_LEFT_OUT = "used again", "left out", "value left out"   # the changes (self.changes)
    COUNTS = ("replicated", "not replicated", "inconclusive", "no age effect")   # the columns of a summary row

    def __init__(self, measures: list[Measure]):
        """Set up the test; run() runs it.

        Args:
            measures: The measures, the same as in the main run.
        """
        self.measures = measures
        self.analysis: RQ2Analysis | None = None        # RQ2 on the changed data, after run()
        self.changes: list[tuple] = []                   # (sample, measure or 'all', change, detail), see change()

    def change(self, corpora: list[tuple[Corpus, list[Sample]]]) -> list[tuple[Corpus, list[Sample]]]:
        """The changed data: copies of the samples that change, the others as they are. Each change is added to
        self.changes.

        Args:
            corpora: Each corpus with all its samples (used and excluded), as Corpus.samples() gives them.

        Returns:
            The same list with the changed samples.
        """
        raise NotImplementedError

    def run(self, corpora: list[tuple[Corpus, list[Sample]]], models: MixedModels) -> None:
        """Change the data and run RQ2 on them (the same RQ2Analysis as the main run).

        Args:
            corpora: Each corpus with all its samples (used and excluded).
            models: The bridge to R that fits the mixed models.
        """
        self.changes = []
        self.analysis = RQ2Analysis(self.measures)
        for corpus, samples in self.change(corpora):
            self.analysis.add(corpus, samples)
        self.analysis.run(models)

    def cross_check(self, results: Path) -> str:
        """A cross-check of the changed data against a saved run, for the console (see StricterDataTest).

        Args:
            results: The Results folder.

        Returns:
            One line, or '' if the test has no cross-check.
        """
        return ""

    # ---- the comparison with the main run ----
    @staticmethod
    def scales(analysis: RQ2Analysis) -> list:
        """The margins and band tests a verdict is given at.

        Args:
            analysis: An RQ2Analysis.

        Returns:
            The margins (0.2, 0.5, 0.7), then the keys of the band tests (RQ2Analysis.BANDS).
        """
        return list(analysis.margins) + list(analysis.BANDS)

    @staticmethod
    def scale_label(analysis: RQ2Analysis, scale) -> str:
        """A margin or band test as text.

        Args:
            analysis: An RQ2Analysis.
            scale: A margin (e.g. 0.2) or a key of RQ2Analysis.BANDS.

        Returns:
            E.g. '0.2' or 'band (6 months)'.
        """
        return analysis.BAND_LABELS[scale] if scale in analysis.BANDS else str(scale)

    def keys(self, main: RQ2Analysis) -> list[tuple[str, str]]:
        """Every pair and measure that was compared in the main run or in this test.

        Args:
            main: The main run.

        Returns:
            (pair, measure) in the main run's order, then any that only this test has.
        """
        keys = [(pm.pair.name, pm.measure) for pm in main.comparisons]
        return keys + [k for k in ((pm.pair.name, pm.measure) for pm in self.analysis.comparisons) if k not in keys]

    @classmethod
    def kind_of_change(cls, before: str, after: str) -> str:
        """How big a change of verdict is.

        Args:
            before: The verdict in the main run ('' if it was not run).
            after: The verdict in this test ('' if it was not run).

        Returns:
            SAME (no change), LARGE (between 'replicated' and 'not replicated') or SMALL (any other change).
        """
        if before == after:
            return cls.SAME
        return cls.LARGE if {before, after} == cls.BIG else cls.SMALL

    def verdict_rows(self, main: RQ2Analysis) -> list[tuple]:
        """Every verdict of the main run next to the same verdict in this test (sheet Compared with main).

        Args:
            main: The main run.

        Returns:
            Rows: pair, measure, margin or band, verdict in the main run, verdict in this test, kind of change.
        """
        rows = []
        for pair, measure in self.keys(main):
            for scale in self.scales(main):
                before = main.replication(main.main, pair, measure, scale)[2]
                after = self.analysis.replication(self.analysis.main, pair, measure, scale)[2]
                rows.append((pair, measure, self.scale_label(main, scale), before, after,
                             self.kind_of_change(before, after)))
        return rows

    def count_rows(self, main: RQ2Analysis) -> list[tuple]:
        """The counts of each verdict per pair and margin, in the main run and in this test (sheet Counts compared).

        Args:
            main: The main run.

        Returns:
            Rows: pair, margin or band, the counts in the main run (replicated / not replicated / inconclusive /
            no age effect), the same in this test, the measures that replicate in each, and whether anything changed.
        """
        test = {(r[0], r[1]): r for r in self.analysis.summary_rows(self.analysis.main)}
        rows = []
        for r in main.summary_rows(main.main):
            t = test.get((r[0], r[1]))
            before = "/".join(str(x) for x in r[3:7])
            after = "" if t is None else "/".join(str(x) for x in t[3:7])
            rows.append((r[0], str(r[1]), before, after, r[7], "" if t is None else t[7],
                         "same" if (t is not None and before == after and r[7] == t[7]) else "changed"))
        return rows

    def difference_rows(self, main: RQ2Analysis) -> list[tuple]:
        """Each level and rate difference of the main run next to the same one in this test, so the numbers can be
        seen to move even where no verdict changes (sheet Differences compared).

        Args:
            main: The main run.

        Returns:
            Rows: pair, measure, difference (level or rate), children and samples (first / second corpus) in each
            run, the estimate in each run (z scale) and how much it moved, the p(BH) in each run, and the outcome at
            the main margin in each run.
        """
        rows = []
        for pair, measure in self.keys(main):
            for term in RQ2Analysis.TERMS:
                a = main.find(main.main, pair, measure, term)
                b = self.analysis.find(self.analysis.main, pair, measure, term)
                cells = []
                for d in (a, b):
                    cells += [None, None] if d is None else [f"{d.children[0]} / {d.children[1]}",
                                                              f"{d.samples[0]} / {d.samples[1]}"]
                moved = None if a is None or b is None else round(b.estimate - a.estimate, 4)
                rows.append((pair, measure, term, *cells, None if a is None else round(a.estimate, 4),
                             None if b is None else round(b.estimate, 4), moved, None if a is None else a.p_bh,
                             None if b is None else b.p_bh, "" if a is None else a.outcome(main.MAIN_MARGIN),
                             "" if b is None else b.outcome(main.MAIN_MARGIN)))
        return rows

    def pair_rows(self, main: RQ2Analysis) -> list[tuple]:
        """Each pair's shared ages, children and samples in the main run and in this test (sheet Pairs compared).

        Args:
            main: The main run.

        Returns:
            Rows: pair, corpus, then shared ages, children and samples in the main run, then the same in this test.
        """
        test = {p.name: p for p in self.analysis.pairs}
        rows = []
        for p in main.pairs:
            t = test[p.name]
            for corpus in p.corpora:
                rows.append((p.name, corpus, p.range_text, p.children(corpus), len(p.used(corpus)), t.range_text,
                             t.children(corpus), len(t.used(corpus))))
        return rows

    def change_rows(self, main: RQ2Analysis) -> list[tuple]:
        """Every sample (or value) this test adds or leaves out (sheet Samples changed).

        Args:
            main: The main run (for the shared ages of its pairs).

        Returns:
            Rows: corpus, child, file, age (months), measure ('all' = the whole sample), change, detail, and the pairs
            of the main run whose shared ages hold the sample's age.
        """
        rows = []
        for s, measure, change, detail in self.changes:
            pairs = ", ".join(p.name for p in main.pairs if s.corpus in p.corpora and p.low is not None
                              and p.low <= s.age <= p.high)
            rows.append((s.corpus, s.child, s.file, round(s.age, 2), measure, change, detail, pairs))
        return rows

    def change_counts(self, main: RQ2Analysis) -> dict[str, int]:
        """How many verdicts change, and how many of those are big.

        Args:
            main: The main run.

        Returns:
            {'verdicts': all verdicts compared, SMALL: small changes, LARGE: big changes}.
        """
        kinds = [r[5] for r in self.verdict_rows(main)]
        return {"verdicts": len(kinds), self.SMALL: kinds.count(self.SMALL), self.LARGE: kinds.count(self.LARGE)}

    def conclusion(self, main: RQ2Analysis) -> str:
        """Whether the test's result is small or big (the rule in the class notes).

        Args:
            main: The main run.

        Returns:
            One line that says so.
        """
        n = self.change_counts(main)
        if n[self.LARGE]:
            return (f"BIG: {n[self.LARGE]} verdict(s) change between 'replicated' and 'not replicated' "
                    f"(sheet Compared with main).")
        changed = n[self.SMALL]
        what = "No verdict changes" if not changed else (
            f"{changed} of {n['verdicts']} verdicts change, none between 'replicated' and 'not replicated'")
        return f"Small: {what}"

    def summary_lines(self, main: RQ2Analysis) -> list[str]:
        """What the test changed and what came out, for the console and the sheet About this test.

        Args:
            main: The main run.

        Returns:
            The lines.
        """
        rows = self.change_rows(main)
        parts = []
        for change, what in ((self.ADDED, "samples used again"), (self.LEFT_OUT, "samples left out"),
                             (self.VALUE_LEFT_OUT, "single values left out")):
            mine = [r for r in rows if r[5] == change]
            inside = sum(1 for r in mine if r[7])        # inside the shared ages of a pair of the main run
            if mine:
                parts.append(f"{len(mine)} {what}, {inside} of them inside the shared ages of a pair")
        lines = [f"Changed: {'; '.join(parts) or 'nothing'} (the others lie outside the shared ages of every pair "
                 f"of the main run; sheet Samples changed)."]
        for r in self.pair_rows(main):
            if r[2:5] != r[5:8]:
                lines.append(f"Pair {r[0]}, {r[1]}: shared ages {r[2]} -> {r[5]}, children {r[3]} -> {r[6]}, "
                             f"samples {r[4]} -> {r[7]}.")
        n = self.change_counts(main)
        rows = self.verdict_rows(main)
        by_scale = ", ".join(f"{label}: {sum(1 for r in rows if r[2] == label and r[5] != self.SAME)}"
                             for label in (self.scale_label(main, s) for s in self.scales(main)))
        lines.append(f"Verdicts that change: {n[self.SMALL] + n[self.LARGE]} of {n['verdicts']} ({by_scale}); between "
                     f"'replicated' and 'not replicated': {n[self.LARGE]}.")
        lines.append(self.conclusion(main))
        return lines

    def about_lines(self, main: RQ2Analysis) -> list[str]:
        """The notes of the sheet About this test.

        Args:
            main: The main run.

        Returns:
            The notes, one per row.
        """
        return [self.TITLE, *self.WHAT, *self.summary_lines(main),
                "How the result is judged (set before the runs): it is small when no verdict of a "
                "pair and measure changes between 'replicated' and 'not replicated', at any margin (0.2, 0.5, 0.7) "
                "or band (3 and 6 months). A move between either of these and 'inconclusive' or 'no age effect' is "
                "small.",
                "Sheets: Counts compared (each pair and margin: replicated / not replicated / inconclusive / no age "
                "effect, main run and this test), Compared with main (every verdict), Differences compared (every "
                "level and rate difference, so the numbers can be seen to move even when no verdict changes), Pairs "
                "compared (shared ages, children, samples), Samples changed (every sample or value added or left "
                "out). The sheets after these are the usual RQ2 sheets, from the run on the changed data; their "
                "About sheet explains them (its sentence on which samples are used is the main run's rule: this "
                "test changes it as said above). The main run itself is not saved by this program: it is "
                "Results\\RQ2_results.xlsx."]

    def first_sheets(self, main: RQ2Analysis) -> list[tuple]:
        """The sheets that come before the usual RQ2 sheets in this test's Excel file.

        Args:
            main: The main run.

        Returns:
            (title, header, rows, max_width) per sheet, for RQ2Excel.
        """
        return [
            ("About this test", ["Note"], [(t,) for t in self.about_lines(main)], 130),
            ("Counts compared", ["Pair", "Margin or band", "Main run (repl./not/inconcl./no age eff.)",
                                 "This test (repl./not/inconcl./no age eff.)", "Replicate in the main run",
                                 "Replicate in this test", "Change"], self.count_rows(main), 45),
            ("Compared with main", ["Pair", "Measure", "Margin or band", "Main run", "This test", "Change"],
             self.verdict_rows(main), 40),
            ("Differences compared", ["Pair", "Measure", "Difference", "Children, main (first / second)",
                                      "Samples, main (first / second)", "Children, test (first / second)",
                                      "Samples, test (first / second)", "Estimate, main", "Estimate, test",
                                      "Test minus main", "p(BH), main", "p(BH), test",
                                      f"Outcome {main.MAIN_MARGIN}, main", f"Outcome {main.MAIN_MARGIN}, test"],
             self.difference_rows(main), 34),
            ("Pairs compared", ["Pair", "Corpus", "Shared ages, main", "Children, main", "Samples, main",
                                "Shared ages, test", "Children, test", "Samples, test"], self.pair_rows(main), 30),
            ("Samples changed", ["Corpus", "Child", "File", "Age (months)", "Measure", "Change", "Detail",
                                 "Inside the shared ages of pair (main run)"], self.change_rows(main), 70),
        ]

    def save(self, results: Path, main: RQ2Analysis) -> tuple[Path, Path]:
        """Save this test's own Excel file and PDF.

        Args:
            results: The Results folder.
            main: The main run.

        Returns:
            (the Excel file, the PDF).
        """
        excel = results / f"RQ2_results_{self.KEY}.xlsx"
        pdf = results / f"RQ2_report_{self.KEY}.pdf"
        RQ2Excel(self.analysis, self.first_sheets(main)).save(excel)
        SensitivityReport(self, main).save(pdf)
        return excel, pdf

    # ---- a cross-check of the main run ----
    @staticmethod
    def same_as_saved(main: RQ2Analysis, path: Path) -> str:
        """Whether the main run of this program gives the same sheet Replication as the saved main run.

        Args:
            main: The main run of this program.
            path: The saved main run, Results\\RQ2_results.xlsx.

        Returns:
            One line that says whether every row is the same.
        """
        if not path.is_file():
            return f"Main run not checked: {path.name} not found."
        book = load_workbook(path, read_only=True)
        try:
            saved = [tuple("" if v is None else str(v) for v in row)
                     for row in list(book["Replication"].iter_rows(values_only=True))[1:]]
        finally:
            book.close()                                 # (on Windows the file stays locked otherwise)
        ours = [tuple("" if v is None else str(v) for v in row) for row in main.replication_rows(main.main)]
        if saved == ours:
            return f"Main run: the same verdicts as {path.name} (sheet Replication, {len(ours)} of {len(ours)} rows)."
        differ = sum(a != b for a, b in zip(saved, ours)) + abs(len(saved) - len(ours))
        return (f"Main run: {differ} row(s) of sheet Replication differ from {path.name}. The data or the code "
                f"changed since that run: run main-rq2.py again first, so the tests are compared with the right run.")


class ShortWellsTest(SensitivityTest):
    """Test 1, less strict data: the Wells samples with fewer than Corpus.MIN_UTTERANCES usable utterances are used
    again, with no lower minimum. NDW and the forms still need 100 words (Ndw.FIRST_N, GrammaticalForm.MIN_WORDS).
    Only pair A has Wells, so only pair A's estimates change.
    """

    KEY = "test1"
    LABEL = "sensitivity test 1"
    TITLE = "RQ2 sensitivity test 1: less strict data (the short Wells files used again)"
    CORPUS = "Wells"
    SHORT = f"fewer than {Corpus.MIN_UTTERANCES} usable utterances"   # Corpus.samples()'s reason for a short sample
    WHAT = (f"The Wells samples left out of the main run because they have fewer than {Corpus.MIN_UTTERANCES} usable "
            f"utterances are used again, with no lower minimum. Question: does the {Corpus.MIN_UTTERANCES}-utterance "
            f"rule push Wells' level up in pair A?",
            "NDW and the 8 forms still need 100 words, as in the main run, so a short sample mostly adds its MLU. "
            "Only pair A has Wells, so only pair A's estimates change. Pairs B and C keep the same estimates, but "
            "their adjusted p (Benjamini-Hochberg over all 60 differences) can move a little with pair A's. "
            "Everything else is as in the main run.")

    def change(self, corpora: list[tuple[Corpus, list[Sample]]]) -> list[tuple[Corpus, list[Sample]]]:
        """Use the short Wells samples again (see SensitivityTest.change()).

        Args:
            corpora: Each corpus with all its samples (used and excluded).

        Returns:
            The same list, with the short Wells samples no longer excluded.
        """
        out = []
        for corpus, samples in corpora:
            if corpus.name == self.CORPUS:
                samples = [self._use_again(s) if s.excluded == self.SHORT else s for s in samples]
            out.append((corpus, samples))
        return out

    def _use_again(self, s: Sample) -> Sample:
        """A copy of a short sample that is used, and the change noted.

        Args:
            s: A sample left out for having too few usable utterances (its measures are already computed).

        Returns:
            The copy, no longer excluded.
        """
        with_value = [m.name for m in self.measures if s.measures.get(m.name) is not None]
        which = (f"all {len(self.measures)} measures" if len(with_value) == len(self.measures)
                 else (", ".join(with_value) or "no measure") + " only")
        self.changes.append((s, "all", self.ADDED, f"{s.utterances} usable utterances, {s.words} words; a value for "
                                                   f"{which}"))
        return dataclasses.replace(s, excluded="", measures=dict(s.measures))


class StricterDataTest(SensitivityTest):
    """Test 2, stricter data: the thin age bands at the ends of the shared ages and the outliers are left out.
    - End bands (KEEP_BANDS): the end bands where one corpus has only 1 or 2 children. The whole sample is left out,
      so the start or the end of the pair's shared ages moves, and the level (at the middle) and the gaps at the
      start and the end are taken at the new ages.
    - Outliers: the RQ1 list (RQ1 sheet Outliers; the rule is in rq1\\AgeTest.py: robust z above 3.5 against the
      child's own line in the longitudinal corpora, against the corpus age trend in the others), found again here
      on the main run's samples in the same way as RQ1Analysis.run(). Each listed value is left out only for its
      own measure; the sample stays for the other measures.
    """

    KEY = "test2"
    LABEL = "sensitivity test 2"
    TITLE = "RQ2 sensitivity test 2: stricter data (the thin end bands and the outliers left out)"
    # the half-year bands kept in each pair: (first band kept, last band kept), each by its first month
    # (CorpusPair.band_of); None = nothing cut at that end. Cut: A 3;00+; B 2;06+, 4;06+ and 5;00+; C 3;00+.
    KEEP_BANDS = {"A": (None, 30), "B": (36, 48), "C": (None, 30)}
    WHAT = ("End bands left out (whole samples): pair A 3;00 and older; pair B 2;06-2;11 and 4;06 and older; pair C "
            "3;00 and older: the end bands where one corpus has only 1 or 2 children. The shared ages then start or "
            "end at the new ages.",
            f"Outliers left out (single values): the RQ1 list (robust z above {AgeTest.OUTLIER_LIMIT} against the "
            f"child's own line, or against the corpus age trend in Gleason and Garvey), found again on the same "
            f"samples as RQ1. Each value is left out only for its own measure; the sample stays for the others.",
            "Everything else is as in the main run.")

    def __init__(self, measures: list[Measure]):
        """Set up the test; run() runs it.

        Args:
            measures: The measures, the same as in the main run.
        """
        super().__init__(measures)
        self.outliers: list[tuple] = []                  # the RQ1 outlier rows (AgeTest.flag_outliers), see change()

    def change(self, corpora: list[tuple[Corpus, list[Sample]]]) -> list[tuple[Corpus, list[Sample]]]:
        """Leave out the end bands and the outliers (see SensitivityTest.change()).

        Args:
            corpora: Each corpus with all its samples (used and excluded).

        Returns:
            The same list: samples in a cut band excluded, outlier values set to None for their own measure.
        """
        self.outliers = self.outlier_rows(corpora)
        flagged: dict[tuple[str, str, str], dict[str, float]] = {}    # (corpus, child, file) -> measure -> robust z
        for corpus, child, file, _, measure, _, _, z in self.outliers:
            flagged.setdefault((corpus, child, file), {})[measure] = z
        windows = self.windows()
        out = []
        for corpus, samples in corpora:
            keep = windows.get(corpus.name)
            changed = []
            for s in samples:
                if s.excluded:                           # already left out of the main run: stays out
                    changed.append(s)
                elif keep is not None and not self.inside(s.age, keep):
                    self.changes.append((s, "all", self.LEFT_OUT, f"end band {Age.fmt(CorpusPair.band_of(s.age))}+"))
                    changed.append(dataclasses.replace(s, excluded="end band (sensitivity test 2)",
                                                       measures=dict(s.measures)))
                else:
                    changed.append(self._without_outliers(s, flagged.get((s.corpus, s.child, s.file), {})))
            out.append((corpus, changed))
        return out

    def _without_outliers(self, s: Sample, marks: dict[str, float]) -> Sample:
        """A copy of a sample without its outlier values (the sample itself if it has none), and the changes noted.

        Args:
            s: A used sample.
            marks: Its outlier measures -> robust z (empty if none).

        Returns:
            The sample, or a copy with the outlier values set to None.
        """
        if not marks:
            return s
        measures = dict(s.measures)
        for measure, z in marks.items():
            measures[measure] = None
            self.changes.append((s, measure, self.VALUE_LEFT_OUT, f"outlier in RQ1, robust z {z:+.2f}"))
        return dataclasses.replace(s, measures=measures)

    def windows(self) -> dict[str, tuple[int | None, int | None]]:
        """The bands kept in each corpus, from the bands kept in each pair (KEEP_BANDS; both corpora of a pair are cut
        at the same bands).

        Returns:
            Corpus name -> (first band kept, last band kept).

        Raises:
            ValueError: If a corpus that is in two pairs would be cut differently in them.
        """
        windows: dict[str, tuple[int | None, int | None]] = {}
        for name, first, second, _ in CorpusPair.PAIRS:
            keep = self.KEEP_BANDS.get(name)
            if keep is None:
                continue
            for corpus in (first, second):
                if windows.setdefault(corpus, keep) != keep:
                    raise ValueError(f"{corpus} would keep the bands {windows[corpus]} in one pair and {keep} in "
                                     f"pair {name}; KEEP_BANDS must cut a corpus the same way in every pair")
        return windows

    @staticmethod
    def inside(age: float, keep: tuple[int | None, int | None]) -> bool:
        """Whether an age lies in the bands kept.

        Args:
            age: Age in months.
            keep: (first band kept, last band kept), each by its first month; None = no cut at that end.

        Returns:
            True if the age's half-year band (CorpusPair.band_of) is kept.
        """
        band = CorpusPair.band_of(age)
        first, last = keep
        return (first is None or band >= first) and (last is None or band <= last)

    def outlier_rows(self, corpora: list[tuple[Corpus, list[Sample]]]) -> list[tuple]:
        """The RQ1 outlier list, found again on the used samples in the same way as RQ1Analysis.run(): per corpus
        and measure the RQ1 test (Rmcorr for the longitudinal corpora, Spearman for the others), then its outliers.

        Args:
            corpora: Each corpus with all its samples (used and excluded).

        Returns:
            The outlier rows (AgeTest.flag_outliers): corpus, child, file, age, measure, value, expected, robust z.
        """
        rows = []
        for corpus, samples in corpora:
            used = [s for s in samples if not s.excluded]
            test = Rmcorr() if corpus.longitudinal else Spearman()
            for m in self.measures:
                result = test.test_corpus(corpus.name, m.name, used)
                if result is not None and not (math.isfinite(result.r) and math.isfinite(result.p)):
                    result = None                        # as in RQ1Analysis.run(): no usable test, no rmcorr outliers
                rows += test.outliers(used, m.name, result) or []
        return rows

    def cross_check(self, results: Path) -> str:
        """The outliers found here against the saved RQ1 run (same_as_rq1()).

        Args:
            results: The Results folder.

        Returns:
            One line that says whether the two lists are the same.
        """
        return self.same_as_rq1(results / "RQ1_results.xlsx")

    def same_as_rq1(self, path: Path) -> str:
        """Whether the outliers found here are the same as in the saved RQ1 run (sheet Outliers), for the measures of
        RQ2.

        Args:
            path: The saved RQ1 run, Results\\RQ1_results.xlsx.

        Returns:
            One line that says whether the two lists are the same.
        """
        if not path.is_file():
            return f"Outliers not checked: {path.name} not found."
        names = {m.name for m in self.measures}
        book = load_workbook(path, read_only=True)
        try:
            saved = [row for row in list(book["Outliers"].iter_rows(values_only=True))[1:] if row[4] in names]
        finally:
            book.close()                                 # (on Windows the file stays locked otherwise)

        def key(row: tuple) -> tuple:
            return str(row[0]), str(row[1]), str(row[2]), str(row[4]), round(float(row[7]), 2)

        # the saved sheet shows codes for children and files (ChildCodes); ours get the same codes
        coded = ChildCodes.code_rows(["Corpus", "Child", "File"] + [""] * 5, self.outliers)
        theirs, ours = sorted(key(r) for r in saved), sorted(key(r) for r in coded)
        if theirs == ours:
            return f"Outliers: the same as {path.name} (sheet Outliers, {len(ours)} of {len(ours)})."
        return (f"Outliers: {len(ours)} found here, {len(theirs)} in {path.name}, {len(set(ours) ^ set(theirs))} "
                f"differ. The data or the code changed since that RQ1 run: run main-rq1.py again first.")
