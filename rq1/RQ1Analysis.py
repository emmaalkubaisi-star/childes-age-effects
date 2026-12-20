# RQ1Analysis.py
"""RQ1: which measures change with age within each corpus? One test per corpus and measure, then Benjamini-Hochberg."""
from __future__ import annotations

import math

from scipy import stats

from common.Corpus import Corpus
from common.GrammaticalMeasures import GrammaticalForm, Possessive, PossessiveWithPronouns
from common.Measures import Measure
from common.Sample import Sample
from rq1.AgeTest import AgeTest
from rq1.CorrelationResult import CorrelationResult
from rq1.Rmcorr import Rmcorr
from rq1.Spearman import Spearman


class RQ1Analysis:
    """Runs RQ1 one corpus at a time (RQ1 never compares corpora):
    - longitudinal corpora (Corpus.LONGITUDINAL): Rmcorr on every used sample
    - cross-sectional corpora: Spearman on one row per child
    Both are AgeTests, so they are used the same way: the test, then its outlier list. Then Benjamini-Hochberg
    across all tests (benjamini_hochberg), the Gleason mother/father check, for the longitudinal corpora the
    log-age check and the rmcorr checks, then the square-root check, the Garvey partner check and the possessive
    check.
    A test that cannot be run is listed in not_run with the reason.
    'Significant' is INTERIM while fewer than PLANNED_MEASURES measures are built:
    BH then covers only the tests run so far, not the proposal's family of 50 tests, so the console, the plots, the
    PDF and the Excel file say 'interim' (see interim and bh_label()).
    """

    PLANNED_MEASURES = 10        # the proposal: 10 measures x 5 corpora = 50 tests

    def __init__(self, measures: list[Measure]):
        """Set up an empty analysis: add() gives it the corpora, run() runs the tests.

        Args:
            measures: The measures to test, e.g. MLU and NDW.
        """
        self.measures = measures
        self.samples: dict[str, list[Sample]] = {}       # corpus -> all its samples (used and excluded)
        self.longitudinal: dict[str, bool] = {}
        self._clear()

    def _clear(self) -> None:
        """Empty every result list, so run() gives the same output when it is called again."""
        self.results: list[CorrelationResult] = []
        self.child_rows: list = []                       # the one-row-per-child tables (for Excel)
        self.gleason_rows: list[tuple] = []
        self.outliers: list[tuple] = []
        self.log_age_rows: list[tuple] = []
        self.sqrt_rows: list[tuple] = []                 # the square-root check, one row per test (for Excel)
        self.sqrt_results: dict[tuple[str, str], CorrelationResult] = {}   # (corpus, measure) -> its result
        self.garvey_rows: list[tuple] = []               # the Garvey check, one row per measure and set (for Excel)
        self.possessive_rows: list[tuple] = []           # the possessive check, one row per corpus (for Excel)
        self.rmcorr_checks: list[tuple] = []
        self.not_run: list[tuple] = []                   # (corpus, measure, why): tests or checks that could not run
        self.coverage: list[tuple] = []                  # (corpus, measure, used samples, with a value, missing, children)

    def add(self, corpus: Corpus, samples: list[Sample]) -> None:
        """Add one corpus with all its samples.

        Args:
            corpus: The corpus (its name and whether it is longitudinal are kept).
            samples: All the corpus's samples, used and excluded.
        """
        self.samples[corpus.name] = samples
        self.longitudinal[corpus.name] = corpus.longitudinal

    def used(self, corpus: str) -> list[Sample]:
        """The used samples of one corpus (the excluded ones are left out).

        Args:
            corpus: The corpus name, e.g. Gleason.

        Returns:
            A list of the corpus's samples that are not excluded.
        """
        return [s for s in self.samples[corpus] if not s.excluded]

    def test_for(self, corpus: str) -> AgeTest:
        """The RQ1 test for this corpus: Rmcorr if the children are recorded many times, otherwise Spearman.

        Args:
            corpus: The corpus name, e.g. Gleason.

        Returns:
            An Rmcorr for a longitudinal corpus, a Spearman otherwise.
        """
        return Rmcorr() if self.longitudinal[corpus] else Spearman()

    def run(self) -> None:
        """Run RQ1 on every corpus added with add(): for each measure the test (Rmcorr or Spearman) and the outliers;
        then Benjamini-Hochberg over all tests that could be run; then the checks that need the corrected results
        (Gleason mother/father, log age, the rmcorr checks, the square-root check, the Garvey check, the possessive
        check). Tests and checks that cannot be run go into not_run with the reason. Running it again starts from
        nothing (_clear())."""
        self._clear()
        for corpus in self.samples:
            used = self.used(corpus)
            test = self.test_for(corpus)
            for m in self.measures:
                self.coverage.append(self._coverage(corpus, m.name, used))
                # the one-row-per-child table, for the Excel file (only Spearman has one)
                self.child_rows += [(r.corpus, r.child, m.name, r.samples, round(r.age, 2), round(r.youngest, 2),
                                     round(r.oldest, 2), round(r.value, 3)) for r in test.child_rows(used, m.name)]
                result = test.test_corpus(corpus, m.name, used)
                why = test.why_not
                if result is not None and not (math.isfinite(result.r) and math.isfinite(result.p)):
                    why, result = f"test gave r = {result.r}, p = {result.p} (not a number)", None
                if result is None:
                    self.not_run.append((corpus, m.name, why))
                else:
                    self.results.append(result)
                # outliers: distance from what is expected at the sample's age (see AgeTest)
                rows = test.outliers(used, m.name, result)
                if rows is None:
                    self.not_run.append((corpus, m.name, "outliers not searched: there is no rmcorr test"))
                else:
                    self.outliers += rows
        self.benjamini_hochberg(self.results)
        for r in self.results:                           # the checks need the BH-adjusted main result
            if r.corpus == "Gleason":
                self.gleason_rows.append(Spearman().parent_check(r, self.used("Gleason")))
            if r.method == "rmcorr":
                rmcorr = Rmcorr()
                row = rmcorr.log_age_row(r, self.used(r.corpus))       # a curve instead of a straight line?
                if row is not None:
                    self.log_age_rows.append(row)
                    if row[4] is None:                                  # too few effective children, or r = +-1
                        self.not_run.append((r.corpus, r.measure,
                                             f"log-age check: p not given, {rmcorr.why_not}"))
                row = rmcorr.diagnostics(r, self.used(r.corpus))       # do the rmcorr assumptions hold?
                if row is not None:
                    self.rmcorr_checks.append(row)
        self._square_root_check()
        self._garvey_check()
        self._possessive_check()

    def _square_root_check(self) -> None:
        """The square-root check (see Rmcorr.square_root_test): rmcorr again on the square root of each grammatical
        form's rate, in the longitudinal corpora. It needs the BH-adjusted main results, so run() calls it last.

        BH for the check: the same family as the main tests, with the square-root p in place of each checked test's p
        (all other tests keep theirs). Same conclusion = the same direction and the same significance on both
        scales (see same_conclusion()). Nothing of the main results changes.
        """
        forms = GrammaticalForm.names()
        for r in self.results:
            if r.method == "rmcorr" and r.measure in forms:
                rmcorr = Rmcorr()
                result = rmcorr.square_root_test(r, self.used(r.corpus))
                if result is None:
                    self.not_run.append((r.corpus, r.measure, f"square-root check: {rmcorr.why_not}"))
                else:
                    self.sqrt_results[(r.corpus, r.measure)] = result
        if not self.sqrt_results:
            return
        ps = [self.sqrt_results.get((r.corpus, r.measure), r).p for r in self.results]
        for r, p_bh in zip(self.results, stats.false_discovery_control(ps, method="bh")):
            root = self.sqrt_results.get((r.corpus, r.measure))
            if root is not None:
                significant = bool(p_bh < 0.05)
                self.sqrt_rows.append((r.corpus, r.measure, round(r.r, 3), round(root.r, 3), root.p, float(p_bh),
                                       r.significance, "yes" if significant else "no",
                                       self.same_conclusion(r.r, r.significant, root.r, significant)))

    def _garvey_check(self) -> None:
        """The Garvey check (see Spearman.garvey_check): Spearman again on three smaller sets of Garvey children
        (children with two samples, other-sex partner only, same-sex partner only). It needs the BH-adjusted main
        results, so run() calls it last.

        BH for each set: the same family as the main tests, with the set's p in place of the main Garvey p of every
        measure (all other tests keep theirs), as in the square-root check. Same conclusion = the same direction and
        the same significance as the main result (see same_conclusion()). Nothing of the main results changes.
        """
        mains = [r for r in self.results if r.corpus == "Garvey"]
        if not mains:
            return
        spearman = Spearman()
        used = self.used("Garvey")
        kinds = spearman.partner_kinds(self.samples["Garvey"])
        unknown = sum((s.file, s.child) not in kinds for s in used)
        if unknown:
            self.not_run.append(("Garvey", "", f"Garvey check: {unknown} used samples have no kind of partner (a "
                                               f"file without two target children, or no sex in @ID), so they are "
                                               f"in neither partner set"))
        checks = {r.measure: spearman.garvey_check(r, used, kinds) for r in mains}
        p_bh = {}
        for name in Spearman.GARVEY_CHECKS:
            ps = [checks[r.measure][name].p if r.corpus == "Garvey" and checks[r.measure][name] is not None else r.p
                  for r in self.results]
            for r, p in zip(self.results, stats.false_discovery_control(ps, method="bh")):
                if r.corpus == "Garvey":
                    p_bh[(r.measure, name)] = float(p)
        for r in mains:
            for name in Spearman.GARVEY_CHECKS:
                check = checks[r.measure][name]
                if check is None:
                    self.not_run.append(("Garvey", r.measure, f"Garvey check ({name}): {Spearman.WHY_NOT}"))
                    continue
                significant = p_bh[(r.measure, name)] < 0.05
                self.garvey_rows.append((r.measure, name, check.children, round(r.r, 3), round(check.r, 3), check.p,
                                         p_bh[(r.measure, name)], r.significance, "yes" if significant else "no",
                                         self.same_conclusion(r.r, r.significant, check.r, significant,
                                                              "in the main result", "in the check")))

    def _possessive_check(self) -> None:
        """The possessive check: the RQ1 test again, in every corpus, on the possessive 's plus the possessive
        pronouns (PossessiveWithPronouns in common\\GrammaticalMeasures.py), next to the main Possessive test (the 's
        only, Brown's possessive). It needs the BH-adjusted main results, so run() calls it last. It is run only if
        the samples have the check's values (main-rq1.py computes them together with the 10 measures).

        BH for the check: the same family as the main tests, with the check's p in place of the main Possessive p in
        every corpus at once (all other tests keep theirs), as in the square-root check. Same conclusion = the same
        direction and the same significance as the main result (see same_conclusion()). Nothing of the main results
        changes.
        """
        name = PossessiveWithPronouns.name
        mains = [r for r in self.results if r.measure == Possessive.name]
        if not any(s.measures.get(name) is not None for r in mains for s in self.used(r.corpus)):
            return                                       # the check's values were not computed
        checks = {}
        for r in mains:
            test = self.test_for(r.corpus)
            result = test.test_corpus(r.corpus, name, self.used(r.corpus))
            if result is None:
                self.not_run.append((r.corpus, name, f"possessive check: {test.why_not}"))
            else:
                checks[r.corpus] = result
        if not checks:
            return
        ps = [checks[r.corpus].p if r.measure == Possessive.name and r.corpus in checks else r.p for r in self.results]
        p_bh = {r.corpus: float(p) for r, p in zip(self.results, stats.false_discovery_control(ps, method="bh"))
                if r.measure == Possessive.name}
        for r in mains:
            check = checks.get(r.corpus)
            if check is None:
                continue
            significant = p_bh[r.corpus] < 0.05
            used = self.used(r.corpus)
            self.possessive_rows.append((r.corpus, r.method, check.children, round(r.r, 3), round(check.r, 3),
                                         check.p, p_bh[r.corpus], r.significance, "yes" if significant else "no",
                                         self.same_conclusion(r.r, r.significant, check.r, significant,
                                                              "in the main result", "in the check"),
                                         self._rate(used, Possessive.name), self._rate(used, name)))

    @staticmethod
    def _rate(samples: list[Sample], measure: str) -> float | None:
        """A grammatical form's rate over all the samples together: all uses ÷ all words × 100.

        Args:
            samples: The used samples of one corpus.
            measure: The name of a grammatical form, e.g. Possessive.

        Returns:
            The rate (uses per 100 words), rounded to 3 decimals, or None if no sample has a value.
        """
        have = [s for s in samples if s.measures.get(measure) is not None]
        if not have:
            return None
        return round(sum(s.measures[measure] * s.words for s in have) / sum(s.words for s in have), 3)

    @staticmethod
    def same_conclusion(r: float, significant: bool, root_r: float, root_significant: bool,
                        only_main: str = "on the rate scale", only_check: str = "on the square-root scale") -> str:
        """Compare the main test with a check (the square-root check or the Garvey check).

        Args:
            r: r of the main test (for the square-root check: on the rate scale).
            significant: Whether the main test is significant after BH.
            root_r: r of the check (for the square-root check: on the square-root scale).
            root_significant: Whether the check is significant after BH.
            only_main: How the text names the main test, e.g. 'on the rate scale'.
            only_check: How the text names the check, e.g. 'on the square-root scale'.

        Returns:
            'yes' (both significant in the same direction, or neither significant), or 'no: ...' with the reason.
        """
        if significant and root_significant:
            return "yes" if (r > 0) == (root_r > 0) else "no: opposite directions"
        if significant:
            return f"no: significant only {only_main}"
        if root_significant:
            return f"no: significant only {only_check}"
        return "yes"

    @staticmethod
    def _coverage(corpus: str, measure: str, used: list[Sample]) -> tuple:
        """How many used samples have a value for this measure (NDW needs 100 words, so some have none).

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.
            used: The corpus's used samples.

        Returns:
            A tuple (corpus, measure, used samples, samples with a value, samples without a value, children with a
            value).
        """
        with_value = [s for s in used if s.measures.get(measure) is not None]
        return (corpus, measure, len(used), len(with_value), len(used) - len(with_value),
                len({s.child for s in with_value}))

    # ------------------------------------------------------------------------------------------------------
    # Benjamini-Hochberg
    # ------------------------------------------------------------------------------------------------------
    # Adjusts the p-values of all RQ1 tests together, so that at most 5% of the 'significant' results are
    # expected to be false.
    # Which tests (the 'family'): the proposal corrects across 50 tests (10 measures x 5 corpora). While only
    # some measures are built, the correction covers only the tests run so far, so the adjusted p-values will
    # change (get larger) when the other measures are added. Results are final only once all 10 measures are in.
    # A test that could not be run is not in the family (see not_run), so the family can be smaller than 50.
    # BH decides. The Benjamini-Yekutieli correction (p_by, Excel column p(BY)) is shown next to it; a result
    # significant with BH but not with BY is marked 'yes, BH only'.

    @staticmethod
    def benjamini_hochberg(results: list[CorrelationResult]) -> None:
        """Sets p_bh and p_by on every result.

        Args:
            results: The results of all the tests that were run; p_bh and p_by are set on each of them.
        """
        if not results:
            return
        ps = [r.p for r in results]
        for r, bh, by in zip(results, stats.false_discovery_control(ps, method="bh"),
                             stats.false_discovery_control(ps, method="by")):
            r.p_bh = float(bh)
            r.p_by = float(by)

    # ------------------------------------------------------------------------------------------------------
    # Reading the results
    # ------------------------------------------------------------------------------------------------------
    @property
    def interim(self) -> bool:
        """True while not all planned measures are built: 'significant' then holds only for the tests run so far.

        Returns:
            True while fewer than PLANNED_MEASURES measures are built; False otherwise.
        """
        return len(self.measures) < self.PLANNED_MEASURES

    def bh_label(self, short: bool = False) -> str:
        """What 'significant' means in this run, for the console, the plots and the PDF.

        Args:
            short: True for the short form (plot titles and page notes).

        Returns:
            The text that says what 'significant' means in this run.
        """
        if short:
            return "significant after BH" + (", interim" if self.interim else "")
        text = f"significant after Benjamini-Hochberg over the {len(self.results)} tests run"
        if self.interim:
            text += (f" (INTERIM: only {len(self.measures)} of the {self.PLANNED_MEASURES} measures are built; the "
                     f"proposal's family is 50 tests, so this will change)")
        return text

    def result(self, corpus: str, measure: str) -> CorrelationResult | None:
        """Find the result of one test.

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.

        Returns:
            The CorrelationResult, or None if that test was not run.
        """
        return next((r for r in self.results if r.corpus == corpus and r.measure == measure), None)

    def console_lines(self) -> list[str]:
        """One line per test, to read in the console.

        Returns:
            A list of text lines: one per test (r with its CI for Spearman; r and the slope with its CI for rmcorr),
            then one per test or check that could not be run.
        """
        out = []
        for r in self.results:
            star = "*" if r.significant else " "
            ci = (f"r = {r.r:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" if r.ci_low is not None
                  else f"r = {r.r:+.3f}, slope {r.slope:+.4f} [{r.slope_low:+.4f}, {r.slope_high:+.4f}]")
            out.append(f"{r.corpus:<11} {r.measure:<13} {r.method:<8} children {r.children:>3} points {r.points:>4}  "
                       f"{ci}  p = {r.p:.2g}  p(BH) = {r.p_bh:.2g} {star}  p(BY) = {r.p_by:.2g}")
        out += [f"{corpus:<11} {measure:<13} not done: {why}" for corpus, measure, why in self.not_run]
        return out
