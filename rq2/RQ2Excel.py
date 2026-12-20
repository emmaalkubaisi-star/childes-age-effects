# RQ2Excel.py
"""Writes the RQ2 numbers to Results\\RQ2_results.xlsx (one sheet per topic)."""
from __future__ import annotations

import math
from pathlib import Path

from common.ExcelBook import ExcelBook
from rq2.Difference import Difference
from rq2.RQ2Analysis import RQ2Analysis


class RQ2Excel:
    """All RQ2 numbers in one Excel file: the comparison table (which measures replicate at which margin), the
    differences behind it, the checks, and what each margin means in the measures' own units."""

    # the notes of the About sheet, one note per row
    ABOUT = [
        "RQ2: when two corpora differ mainly in one or two named factors, do their age effects replicate at the ages "
        "they share? Pairs: A Manchester vs Wells (recording situation), B Gleason vs Garvey (conversation partner), "
        "C Manchester vs Champaign (country and place). Samples: the same as RQ1 (at least 50 usable utterances and "
        "a known age; NDW and the forms also need 100 words), at the pair's shared ages: from the older of the two "
        "youngest ages to the younger of the two oldest (common\\CorpusPair.py; children and samples per half-year: "
        "compare_children.xlsx).",
        "Scale: within each pair, the measure and age are put on a z scale with the mean and SD of all samples of both "
        "corpora together (every sample counts, as in pooled data). Age is counted from the middle of the shared "
        "ages (halfway between the youngest and the oldest shared age), so 'level' is the difference in level at the "
        "middle (second corpus minus first, in SD of the measure) and 'rate' the difference in rate (SD of the "
        "measure per SD of age). Sheet Margins in units says what that is in each measure's own units.",
        "Main test: one linear mixed model per pair and measure, value ~ age x corpus + (1 + age | child), fitted in "
        "R (lme4, lmerTest; rq2\\RQ2Models.R), REML, p and CIs with Satterthwaite degrees of freedom. Pair B "
        "(each child at about one age): (1 | child). If a model is singular, does not converge or cannot be fitted "
        "at all (an error in R), the next simpler form is used: (1 + age || child), then (1 | child) (sheet Model "
        "notes; every R run is in Results\\RQ2_R_log.txt).",
        "Two tests per difference (Lakens 2017): 'different' = the usual two-sided test that the difference is 0 (95% "
        "CI); 'equivalent' = two one-sided tests (TOST) that it lies inside -margin to +margin (90% CI). "
        "Benjamini-Hochberg over the 60 differences: once for the two-sided p, once per margin for the TOST p. The "
        "outcomes use the adjusted p; the CIs are not corrected for the number of tests.",
        "Outcomes: equivalent (TOST significant, the difference test not); different (the difference test "
        "significant, TOST not); different but within the margin (both: a real difference smaller than the "
        "margin); inconclusive (neither: the CI is too wide to tell).",
        "Replicated (sheet Replication): a measure replicates in a pair at a margin when both its level and its rate "
        "are equivalent; not replicated when either is clearly different ('different', or 'different but within "
        "the margin': a clear difference is never counted as replicated, even when it is smaller than the margin); "
        "otherwise inconclusive. Before that, the direction of "
        "each corpus's own age effect is checked (sheet Age effect in each corpus: the rate of each corpus's line in "
        "the main model, with its 95% CI, not corrected for the number of tests): if neither corpus's line clearly "
        "rises or falls (both CIs hold 0), the verdict is 'no age effect', because there is no age effect to "
        "replicate; if both lines clearly change, in opposite directions, the verdict is 'not replicated', at every "
        "margin (when only one line clearly changes, the level and rate tests decide). In those two cases the Rate cells of the sheets Replication and Per-child "
        "replication say so ('different (opposite directions)' or 'no age effect') instead of the rate test's "
        "outcome, which stays in the sheets Differences and Per-child check.",
        "Margins: 0.2 is the planned margin (Cohen's small effect), set before any analysis. 0.5 and 0.7 are "
        "checks, set before the first run: they show which conclusions change with a wider margin. A simulation "
        "with each pair's real children and ages showed that at 0.2 a level "
        "difference can hardly ever be shown equivalent with these numbers of children, so most level outcomes at "
        "0.2 are 'different' or 'inconclusive'.",
        "Months of growth (sheet Margins in units): the level margin in the measure's units divided by the pair's "
        "growth per month, which is the mean of the two corpora's rates in the main model (their two straight "
        "lines). It says how many months of the pair's own growth the margin is worth. Empty when the measure does "
        "not grow at these ages (growth per month 0 or less); when it grows only a little, the months are large and "
        "say little. The age bands are half a year wide, so a margin of about 6 months is about one band.",
        "Readings (reading aids, not tests). Margins: 0.2 strict equivalence, 0.5 moderate tolerance, 0.7 more "
        "permissive tolerance. Months of growth (the age bands are 6 months wide): under 2 = small (under a third "
        "of a band); 2 to under 3 = inside one band: we can't tell; 3 to under 6 = close to one band; 6 or more = "
        "one band or more. The months are read as rounded in the sheet.",
        "Band tests (sheets Band test 3 months and Band test, and the band columns of Replication and Replication "
        "summary): the margin is half an age band, 3 months of the pair's own growth, or one band, 6 months (growth "
        "per month = the mean of the two corpora's rates in the main model), so it means the same for every measure. "
        "Two equivalence tests (TOST) with that margin: the gap between the two corpora's lines at the start of the "
        "shared ages and at the end (level + rate x the distance from the middle, from the same model in R, each with "
        "its own Satterthwaite df). Benjamini-Hochberg over all these TOST p, separately for 3 and for 6 months. A "
        "measure replicates when both gaps are within the band (then the lines are within the band at every shared "
        "age, as they are straight), neither the level nor the rate of the main test is clearly different (p(BH) of "
        "the usual test below 0.05), and there is an age effect (as above). A measure whose lines do not "
        "grow on average (growth 0 or less) has no band test (inconclusive). The months treat the growth per month "
        "as known; it is itself estimated from the same samples, as the SD of the z scale is.",
        "Level in months: each level difference of the main test (second corpus minus first) in months of the "
        "pair's growth: + = the second corpus is that many months ahead at the middle of the shared ages, - = "
        "behind, with the 95% CI in months; the reading is of its size. Empty when the measure does not grow at these "
        "ages.",
        "Checks (not RQ2 tests): Per-child check = each child counts once: pairs A and C each child's own line "
        "(at least 3 ages) and Welch's t-test; pair B one row per child and a regression with HC3 standard errors; "
        "its own Benjamini-Hochberg over its 60 differences. Level checks = the same model with age 0 at another "
        "age: the start of the shared ages, the mean age of the samples (both corpora together), and the balanced "
        "mean age (the mean of the two corpora's own mean ages); the rate does not change. Each check has its own "
        "Benjamini-Hochberg over its 30 levels with the 30 main rates (sheet Level checks), and sheet Level checks "
        "summary counts the verdicts and how many are the same as the main test's. Pair B without one child = pair B "
        "run again leaving out each child in turn; each run takes the place of the main difference and "
        "Benjamini-Hochberg is redone.",
        "Kenward-Roger check (not an RQ2 test): the main test again with the Kenward-Roger standard errors and degrees "
        "of freedom of the same models (R package pbkrtest) in place of Satterthwaite's. The estimates, the margins "
        "and the bands are the same; the tests, Benjamini-Hochberg, the age-effect rule and the band tests are "
        "redone. Sheet Kenward-Roger check gives each level and rate difference with both, and whether its outcome "
        "is the same; sheet Kenward-Roger summary counts the verdicts at each margin and band and lists the ones "
        "that differ from the main test's.",
    ]

    def __init__(self, analysis: RQ2Analysis, first_sheets: list[tuple] | None = None):
        """Set up the Excel file; save() writes it.

        Args:
            analysis: The RQ2Analysis, after run().
            first_sheets: Extra sheets that come before all the others, as (title, header, rows, max_width); used by
                the sensitivity tests (rq2\\SensitivityTest.py). None for none.
        """
        self.a = analysis
        self.first_sheets = first_sheets or []

    def save(self, path: Path) -> None:
        """Write the Excel file.

        Args:
            path: Where to save it.
        """
        book = ExcelBook()
        for title, header, rows, max_width in self.first_sheets:
            book.add_sheet(title, header, rows, max_width)
        margins = self.a.margins
        rep_header = ["Pair", "Corpora", "Measure", "Model used", "Age effect in each corpus"]
        for m in margins:
            rep_header += [f"Level at {m}", f"Rate at {m}", f"Replicated at {m}"]
        band_header = rep_header + [x for key in self.a.BANDS for x in (
            f"Start gap, {self.a.BAND_LABELS[key]}", f"End gap, {self.a.BAND_LABELS[key]}",
            f"Replicated, {self.a.BAND_LABELS[key]}")]
        book.add_sheet("Replication", band_header, self.a.replication_rows(self.a.main), max_width=32)
        book.add_sheet("Replication summary", ["Pair", "Margin", "Margin reading", "Replicated", "Not replicated",
                                               "Inconclusive", "No age effect", "Measures that replicate"],
                       self.a.summary_rows(self.a.main), 90)
        for key, sheet, size in ((self.a.HALF_BAND, "Band test 3 months", "Half a band"),
                                 (self.a.BAND, "Band test", "One band")):
            book.add_sheet(sheet, ["Pair", "Measure", "Growth per month (units)", f"{size} (units)",
                                   f"{size} (SD of the measure)",
                                   *[x for g in ("start", "end") for x in (
                                       f"Gap at the {g} (months)", f"90% CI low, {g} (months)",
                                       f"90% CI high, {g} (months)", f"TOST p(BH), {g}", f"Outcome, {g}")],
                                   "Level p(BH)", "Rate p(BH)", "Age effect in each corpus", "Replicated"],
                           self.a.band_rows(key), max_width=40)
        book.add_sheet("Differences", self._header(), self._rows(self.a.main), max_width=34)
        book.add_sheet("Margins in units", ["Pair", "Measure", "SD of the measure", "SD of age (months)",
                                            "Growth per month (units)",
                                            *[x for m in margins for x in (f"Level {m} (units)",
                                                                           f"Level {m} (months of growth)",
                                                                           f"Level {m} (reading)",
                                                                           f"Rate {m} (units per month)")]],
                       self.a.unit_rows())
        book.add_sheet("Level in months", ["Pair", "Measure", "Growth per month (units)", "Level difference (units)",
                                           "Level difference (months of growth)", "95% CI low (months)",
                                           "95% CI high (months)", "Reading (months)",
                                           f"Outcome {self.a.MAIN_MARGIN}"], self.a.month_rows(), max_width=40)
        book.add_sheet("Age effect in each corpus", ["Pair", "Measure", *[x for c in ("first", "second") for x in (
            f"Corpus ({c})", f"Rate per month ({c})", f"95% CI low ({c})", f"95% CI high ({c})", f"p ({c})")],
            "Direction"], self.a.direction_rows(), max_width=40)
        book.add_sheet("Per-child check", self._header() + ["Same outcome as the main test (0.2)"],
                       self._rows(self.a.per_child, compare=True), max_width=34)
        book.add_sheet("Per-child replication", rep_header, self.a.replication_rows(self.a.per_child), 32)
        book.add_sheet("Per-child left out", ["Pair", "Measure", "Children without a line (first corpus)",
                                              "Children without a line (second corpus)"], self.a.per_child_left_out)
        book.add_sheet("Level checks", self._header() + ["Age 0 (months)", "Main estimate",
                                                         "Change from the main estimate",
                                                         *[f"Same outcome as the main test ({m})" for m in margins]],
                       self._check_rows(), max_width=34)
        book.add_sheet("Level checks summary", ["Check", "Margin", "Age 0: largest distance from the middle (months)",
                                                "Largest change in a level difference (SD)", "Replicated",
                                                "Not replicated", "Inconclusive", "No age effect",
                                                "Same verdict as the main test", "Verdicts that differ"],
                       self.a.level_check_summary(), max_width=90)
        book.add_sheet("Kenward-Roger check", self._header() + ["SE (Satterthwaite)", "df (Satterthwaite)",
                                                                "SE ratio (Kenward-Roger / Satterthwaite)",
                                                                "p(BH) (Satterthwaite)",
                                                                *[f"Same outcome as the main test ({m})"
                                                                  for m in margins]],
                       self._kenward_roger_rows(), max_width=34)
        book.add_sheet("Kenward-Roger summary", ["Margin", "Replicated", "Not replicated", "Inconclusive",
                                                 "No age effect", "Same verdict as the main test",
                                                 "Verdicts that differ", "Same outcomes as the main test"],
                       self.a.kenward_roger_summary(), max_width=90)
        book.add_sheet("Pair B without one child", ["Pair", "Measure", "Difference", "Main estimate",
                                                    f"Main outcome ({self.a.MAIN_MARGIN})", "Runs", "Lowest estimate",
                                                    "Child left out (lowest)", "Highest estimate",
                                                    "Child left out (highest)", "Runs with another outcome",
                                                    "Other outcomes"], self.a.leave_out_rows)
        book.add_sheet("Model notes", ["Model", "Form used", "Forms dropped", "Children", "Samples"],
                       self.a.model_notes(), max_width=70)
        book.add_sheet("Not done", ["Pair", "Measure", "Why"], self.a.not_run, max_width=90)
        about = self.ABOUT + [f"Software: {', '.join(self.a.versions)}." if self.a.versions else "Software: R not run."]
        book.add_sheet("About", ["Note"], [(t,) for t in about], max_width=130)
        book.save(path)

    def _header(self) -> list[str]:
        """The columns of a sheet of differences.

        Returns:
            The column names.
        """
        cols = ["Pair", "Measure", "Difference", "Method", "Children (first)", "Children (second)",
                "Samples (first)", "Samples (second)", "Model form", "Estimate", "SE", "df", "95% CI low",
                "95% CI high", "90% CI low", "90% CI high", "p", "p(BH)"]
        for m in self.a.margins:
            cols += [f"TOST p(BH) {m}", f"Outcome {m}"]
        return cols

    def _row(self, d: Difference) -> list | None:
        """One row of a sheet of differences.

        Args:
            d: The difference.

        Returns:
            The cells, or None if the estimate or its standard error is not a real number.
        """
        if not (math.isfinite(d.estimate) and math.isfinite(d.se)):
            return None
        lo95, hi95 = d.ci(0.95)
        lo90, hi90 = d.ci(0.90)
        row = [d.pair, d.measure, d.term, d.method, *d.children, *d.samples, d.form, round(d.estimate, 4),
               round(d.se, 4), round(d.df, 1), round(lo95, 4), round(hi95, 4), round(lo90, 4), round(hi90, 4), d.p,
               d.p_bh]
        for m in self.a.margins:
            row += [d.tost_bh.get(m), d.outcome(m)]
        return row

    @staticmethod
    def _same(main: Difference | None, d: Difference, margin: float) -> str:
        """Whether a check gives the main test's outcome at one margin.

        Args:
            main: The main test's difference, or None.
            d: The check's difference.
            margin: The margin.

        Returns:
            'same', 'different (main: <outcome>)', or '' if there is no main difference.
        """
        if main is None:
            return ""
        return "same" if main.outcome(margin) == d.outcome(margin) else f"different (main: {main.outcome(margin)})"

    def _rows(self, differences: list[Difference], compare: bool = False) -> list[tuple]:
        """The rows of a sheet of differences.

        Args:
            differences: The differences.
            compare: True to add whether the outcome at the main margin is the same as the main test's.

        Returns:
            One row per difference.
        """
        rows = []
        for d in differences:
            row = self._row(d)
            if row is None:
                continue
            if compare:
                main = self.a.find(self.a.main, d.pair, d.measure, d.term)
                row.append(self._same(main, d, self.a.MAIN_MARGIN))
            rows.append(tuple(row))
        return rows

    def _kenward_roger_rows(self) -> list[tuple]:
        """The rows of sheet Kenward-Roger check: each level and rate difference with Kenward-Roger, then the main
        test's (Satterthwaite) standard error, df and p(BH), the ratio of the two standard errors, and whether the
        outcome is the same as the main test's at each margin.

        Returns:
            One row per difference.
        """
        rows = []
        for k, main in self.a.kenward_roger_rows():
            row = self._row(k)
            if row is None:
                continue
            row += [round(main.se, 4), round(main.df, 1), round(k.se / main.se, 4), main.p_bh,
                    *[self._same(main, k, m) for m in self.a.margins]]
            rows.append(tuple(row))
        return rows

    def _check_rows(self) -> list[tuple]:
        """The rows of sheet Level checks: each level of a check, its age 0, the main level, the change, and
        whether the outcome is the same as the main test's at each margin.

        Returns:
            One row per level of a check.
        """
        rows = []
        for d, age0, main in self.a.level_check_rows():
            row = self._row(d)
            if row is None:
                continue
            row += [None if age0 is None else round(age0, 1), None if main is None else round(main.estimate, 4),
                    None if main is None else round(d.estimate - main.estimate, 4),
                    *[self._same(main, d, m) for m in self.a.margins]]
            rows.append(tuple(row))
        return rows
