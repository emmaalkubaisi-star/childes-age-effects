# RQ2Analysis.py
"""RQ2: do the age effects of two corpora replicate at the ages they share? One mixed model per pair and measure,
equivalence tests at three margins and in age bands (the band test), Benjamini-Hochberg, and the checks."""
from __future__ import annotations

import copy
import dataclasses
import math

from scipy import stats

from common.ChildCodes import ChildCodes
from common.Corpus import Corpus
from common.CorpusPair import CorpusPair
from common.Measures import Measure
from common.Sample import Sample
from rq2.Difference import Difference
from rq2.MixedModels import MixedModels
from rq2.ModelFit import ModelFit
from rq2.PairMeasure import PairMeasure
from rq2.PerChildCheck import PerChildCheck


class RQ2Analysis:
    """Runs RQ2 (RQ2_methods_and_plots.docx):
    - for each of the three pairs (CorpusPair) and each measure, one mixed model in R (MixedModels): the difference
      in level (at the middle of the shared ages) and in rate between the two corpora, on the pair's z scale
      (PairMeasure);
    - each difference gets the usual test (different?) and two one-sided tests per margin (equivalent?), and
      Benjamini-Hochberg over the 60 differences (Difference.adjust), giving one of four outcomes per margin;
    - a measure replicates in a pair at a margin when both its level and its rate are equivalent at that margin
      and neither is clearly different (Difference.replicated), but only when there is an age effect to replicate:
      if neither corpus's own line clearly rises or falls (95% CI of its rate), the verdict is 'no age effect', and
      if both lines clearly change, in opposite directions, it is 'not replicated' (direction());
    - the band test (_band_test(), band_verdict()): the margin is one age band, BAND_MONTHS months of the pair's own
      growth (growth()), in each measure's own units. A measure replicates when the gap between the two lines is
      within one band both at the start and at the end of the shared ages (so at every shared age, as the lines
      are straight), neither the level nor the rate is clearly different, and there is an age effect (as above).
      The same test is also run with half a band (HALF_BAND_MONTHS) as the margin, with its own Benjamini-Hochberg
      (BANDS);
    - the checks: the per-child comparison (PerChildCheck), the level checks (the level at the start of the shared
      ages, at the mean age of the samples and at the balanced mean age; LEVEL_CHECKS), pair B run again leaving
      out one child at a time, and the Kenward-Roger check (the main test again with Kenward-Roger standard errors
      and degrees of freedom in place of Satterthwaite's; kenward_roger).
    The planned margin is 0.2; 0.5 and 0.7 are checks that show what changes with a wider margin. Each margin is also
    given in the measure's own units and in months of growth (unit_rows), and the level differences are given in
    months of growth too (month_rows). Months are read with the labels of MONTH_READINGS (the age bands are half a
    year wide), and each margin has a reading (MARGIN_READINGS).
    A comparison that cannot be run, and a difference that cannot be tested (Difference.why_unusable(), for example
    a model in R that gave no degrees of freedom), is listed in not_run with the reason and left out of the tests.
    """

    MARGINS = (0.2, 0.5, 0.7)
    MARGIN_READINGS = {0.2: "strict equivalence", 0.5: "moderate tolerance", 0.7: "more permissive tolerance"}
    BAND = "band"                         # the band test: its key in Difference.tost_bh and in replication()
    BAND_MONTHS = 6.0                     # one age band (half a year) of the pair's own growth
    BAND_LABEL = "band (6 months)"        # the band test in the tables
    BAND_READING = "within one age band of growth at every shared age"
    HALF_BAND = "band3"                   # the same test with half an age band as the margin
    HALF_BAND_MONTHS = 3.0
    HALF_BAND_LABEL = "band (3 months)"
    HALF_BAND_READING = "within half an age band of growth at every shared age"
    # key in Difference.tost_bh -> months of growth; this order (3 months, then 6) is the order of the tables and plots
    BANDS = {HALF_BAND: HALF_BAND_MONTHS, BAND: BAND_MONTHS}
    BAND_LABELS = {HALF_BAND: HALF_BAND_LABEL, BAND: BAND_LABEL}
    BAND_READINGS = {HALF_BAND: HALF_BAND_READING, BAND: BAND_READING}
    # months of growth -> reading (the age bands are 6 months wide); each label holds below its upper limit
    MONTH_READINGS = ((2.0, "small (under a third of a band)"), (3.0, "inside one band: we can't tell"),
                      (6.0, "close to one band"), (math.inf, "one band or more"))
    NO_GROWTH = "the measure does not grow at these ages"
    DIRECTIONS = {"same": "both change, in the same direction", "first": "only the first corpus changes",
                  "second": "only the second corpus changes", "neither": "neither corpus changes with age",
                  "opposite": "opposite directions", "": "not estimated"}
    OPPOSITE_RATE = "different (opposite directions)"   # the rate's label when the lines go in opposite directions
    # the model forms of RQ2Models.R, numbered as in RQ2_methods_and_plots.docx (1.3)
    MODEL_FORMS = {"random slope": "model 1: own level and rate (full)",
                   "random slope, no corr": "model 2: own level and rate, no link",
                   "random level only": "model 3: own level only"}
    MAIN_MARGIN = 0.2
    MAIN = "mixed model"
    MAIN_LABEL = "main test: level at the middle"
    LEVEL_CHECKS = PairMeasure.CENTRES[1:]   # the level checks: age 0 at the start, the mean age, the balanced mean age
    CHECK_METHODS = {"start": "level at the start", "mean age": "level at the mean age",
                     "balanced mean age": "level at the balanced mean age"}
    TERMS = ("level", "rate")
    KENWARD_ROGER = "Kenward-Roger check"    # the method name of the Kenward-Roger check's differences

    def __init__(self, measures: list[Measure], margins: tuple[float, ...] = MARGINS):
        """Set up an empty analysis: add() gives it the corpora, run() runs it.

        Args:
            measures: The measures to compare, e.g. MLU, NDW and the 8 grammatical forms.
            margins: The equivalence margins; the first is the main one.
        """
        self.measures = measures
        self.margins = margins
        self.samples: dict[str, list[Sample]] = {}       # corpus -> all its samples (used and excluded)
        self.longitudinal: dict[str, bool] = {}
        self._clear()

    def _clear(self) -> None:
        """Empty every result, so run() gives the same output when it is called again."""
        self.pairs: list[CorpusPair] = []
        self.comparisons: list[PairMeasure] = []
        self.fits: dict[tuple[str, str], ModelFit] = {}
        self.main: list[Difference] = []                 # the 60 RQ2 differences (30 models x level and rate)
        self.starts: list[Difference] = []               # the band test: the gaps at the start of the shared ages
        self.ends: list[Difference] = []                 # the band test: the gaps at the end of the shared ages
        self.band_margins: dict[tuple[str, str], float] = {}   # (pair, measure) -> one band (6 months), in SD
        self.per_child: list[Difference] = []            # the per-child check
        # the level checks: LEVEL_CHECKS -> its levels + the main rates (each its own Benjamini-Hochberg family)
        self.level_checks: dict[str, list[Difference]] = {}
        self.leave_out_rows: list[tuple] = []            # pair B, one child left out at a time
        # the Kenward-Roger check: the main test again (main, starts, ends, BH, verdicts) with Kenward-Roger
        self.kenward_roger: RQ2Analysis | None = None
        self.per_child_left_out: list[tuple] = []        # pairs A and C: children without a line (too few ages)
        self.not_run: list[tuple] = []                   # (pair, measure, why)
        self.versions: list[str] = []
        self.rows: list[dict] = []                       # every row sent to R (the residuals refer to them)
        self.residuals: list[dict] = []                  # key, row (from 1), fitted, residual of every model

    def add(self, corpus: Corpus, samples: list[Sample]) -> None:
        """Add one corpus with all its samples.

        Args:
            corpus: The corpus (its name and whether it is longitudinal are kept).
            samples: All the corpus's samples, used and excluded.
        """
        self.samples[corpus.name] = samples
        self.longitudinal[corpus.name] = corpus.longitudinal

    def run(self, models: MixedModels) -> None:
        """Run RQ2 on the corpora added with add().

        Args:
            models: The bridge to R that fits the mixed models.
        """
        self._clear()
        self.pairs = CorpusPair.all(self.samples)
        rows = []
        for pair in self.pairs:
            longitudinal = all(self.longitudinal.get(c, False) for c in pair.corpora)
            for m in self.measures:
                pm = PairMeasure(pair, m.name, longitudinal)
                if pm.why_not:
                    self.not_run.append((pair.name, m.name, pm.why_not))
                    continue
                self.comparisons.append(pm)
                rows += [dict(row, kenward_roger=1) for row in pm.rows("main")]
                for centre in self.LEVEL_CHECKS:
                    rows += pm.rows(centre, centre=centre)
                if not longitudinal:                     # pair B: leave out one child at a time
                    for child in pm.children(0) + pm.children(1):
                        rows += pm.rows(f"without {child}", leave_out=child)
        if not rows:
            return
        self.rows = rows
        self.fits = models.fit(rows)
        self.versions = models.versions
        self.residuals = models.residuals
        for pm in self.comparisons:
            for term in self.TERMS:
                d = self.difference(pm, "main", term, self.MAIN)
                if self._usable(d):
                    self.main.append(d)
            self._per_child(pm)
        Difference.adjust(self.main, self.margins)
        Difference.adjust(self.per_child, self.margins)
        self._band_test()
        self._level_checks()
        self._leave_out_check()
        self._kenward_roger_check()

    # ---- building the differences ----
    def difference(self, pm: PairMeasure, variant: str, term: str, method: str) -> Difference:
        """One difference from one fitted model.

        Args:
            pm: The pair and measure.
            variant: Which model of the comparison ('main', a level check such as 'start', 'without <child>').
            term: 'level', 'rate', 'level_start' or 'level_end'.
            method: The name of the method, shown in the results.

        Returns:
            The Difference (not yet adjusted).
        """
        f = self.fits[(pm.key(variant), term)]
        children, samples = pm.counts()
        return Difference(pm.pair.name, pm.measure, term, method, f.estimate, f.se, f.df, children, samples, f.form)

    def _usable(self, d: Difference, what: str = "") -> bool:
        """Whether a difference can be tested; if not, it is listed in not_run with the reason.

        Args:
            d: The difference.
            what: Extra text for the list, e.g. which child was left out ('' for none).

        Returns:
            True if the difference can be tested.
        """
        why = d.why_unusable()
        if why:
            model = f"; model form: {d.form} (sheet Model notes)" if d.form else ""
            self.not_run.append((d.pair, d.measure, f"{d.method}{what}, {d.term}: {why}{model}"))
        return not why

    def _per_child(self, pm: PairMeasure) -> None:
        """The per-child check for one pair and measure.

        Args:
            pm: The pair and measure.
        """
        check = PerChildCheck()
        result = check.compare(pm)
        if result is None:
            self.not_run.append((pm.pair.name, pm.measure, f"per-child check: {check.why_not}"))
            return
        self.per_child += [d for d in result if self._usable(d)]
        if pm.longitudinal:
            self.per_child_left_out.append((pm.pair.name, pm.measure, *check.left_out))

    def _band_test(self) -> None:
        """The band test (main model). For each pair and measure whose two lines grow on average (growth() above
        0), the margin is a number of months of that growth, on the z scale: months x growth / SD of the measure,
        for each entry of BANDS (one band, BAND_MONTHS, and half a band, HALF_BAND_MONTHS). Two TOSTs with that
        margin: the gap at the start of the shared ages (R's 'level_start' = level + rate x begin) and the gap at
        the end (R's 'level_end' = level + rate x end). For each entry of BANDS its own Benjamini-Hochberg over all
        its TOST p (two per pair and measure), set as tost_bh[key]. A measure that does not grow gets no band
        test."""
        families: dict[str, list] = {key: [] for key in self.BANDS}
        for pm in self.comparisons:
            level = self.find(self.main, pm.pair.name, pm.measure, "level")
            growth = self.growth(pm)
            key = pm.key("main")
            if (level is None or growth is None or growth <= 0
                    or any((key, term) not in self.fits for term in ("level_start", "level_end"))):
                continue
            gaps = [self.difference(pm, "main", term, self.MAIN) for term in ("level_start", "level_end")]
            if not all([self._usable(d) for d in gaps]):
                continue
            start, end = gaps
            self.band_margins[(pm.pair.name, pm.measure)] = self.BAND_MONTHS * growth / pm.value_sd
            self.starts.append(start)
            self.ends.append(end)
            for band, months in self.BANDS.items():
                margin = months * growth / pm.value_sd
                families[band] += [(start, margin), (end, margin)]
        for key, family in families.items():
            if not family:
                continue
            ps = Difference._valid([d.p_tost(margin) for d, margin in family], [d for d, _ in family])
            for (d, _), bh in zip(family, stats.false_discovery_control(ps, method="bh")):
                d.tost_bh[key] = float(bh)

    def _level_checks(self) -> None:
        """The level checks: the same model with age 0 at another age (LEVEL_CHECKS). For each, its own family for
        Benjamini-Hochberg: its 30 levels in place of the 30 main levels, with the 30 main rates."""
        for centre in self.LEVEL_CHECKS:
            method = self.CHECK_METHODS[centre]
            family = []
            for pm in self.comparisons:
                level = self.difference(pm, centre, "level", method)
                if self._usable(level):
                    family.append(level)
                rate = self.find(self.main, pm.pair.name, pm.measure, "rate")
                if rate is not None:                     # a main rate that could not be tested is not in main
                    family.append(dataclasses.replace(rate, method=method, p_bh=None, tost_bh={}))
            Difference.adjust(family, self.margins)
            self.level_checks[centre] = family

    def _leave_out_check(self) -> None:
        """Pair B again, leaving out one child at a time. For each left-out child the difference takes the place of
        the main one, Benjamini-Hochberg is redone over all 60, and the outcome at the main margin is compared with
        the main outcome."""
        for pm in self.comparisons:
            if pm.longitudinal:
                continue
            for term in self.TERMS:
                main = self.find(self.main, pm.pair.name, pm.measure, term)
                if main is None:                         # the main difference could not be tested (see not_run)
                    continue
                runs = []
                for child in pm.children(0) + pm.children(1):
                    d = self.difference(pm, f"without {child}", term, "without one child")
                    if not self._usable(d, f" ({ChildCodes.child_id(child)} left out)"):   # a code, not a name
                        continue
                    family = [d if x is main else dataclasses.replace(x, p_bh=None, tost_bh={}) for x in self.main]
                    Difference.adjust(family, (self.MAIN_MARGIN,))
                    runs.append((child, d.estimate, d.outcome(self.MAIN_MARGIN)))
                if not runs:
                    continue
                low = min(runs, key=lambda r: r[1])
                high = max(runs, key=lambda r: r[1])
                changed = [r for r in runs if r[2] != main.outcome(self.MAIN_MARGIN)]
                self.leave_out_rows.append((pm.pair.name, pm.measure, term, round(main.estimate, 3),
                                            main.outcome(self.MAIN_MARGIN), len(runs), round(low[1], 3), low[0],
                                            round(high[1], 3), high[0], len(changed),
                                            ", ".join(sorted({r[2] for r in changed}))))

    def _kenward_roger_check(self) -> None:
        """The Kenward-Roger check: the main test run again with the main models' Kenward-Roger standard errors and
        degrees of freedom (RQ2Models.R) in place of Satterthwaite's. The estimates, the margins and the band sizes
        are the same; the tests, Benjamini-Hochberg, the age-effect rule and the band tests are redone. The result is
        a copy of this analysis (kenward_roger) whose main, starts and ends hold the Kenward-Roger differences, so
        that replication(), band_verdict() and summary_rows() work on it as on the main test. A difference that
        cannot be tested with Kenward-Roger is listed in not_run."""
        check = copy.copy(self)
        main_keys = {pm.key("main") for pm in self.comparisons}
        check.fits = {(key, term): f.kenward_roger() for (key, term), f in self.fits.items() if key in main_keys}
        check.main, check.starts, check.ends, check.band_margins, check.not_run = [], [], [], {}, []
        check.per_child, check.level_checks, check.leave_out_rows, check.per_child_left_out = [], {}, [], []
        check.kenward_roger = None
        for pm in check.comparisons:
            for term in self.TERMS:
                d = check.difference(pm, "main", term, self.KENWARD_ROGER)
                if check._usable(d):
                    check.main.append(d)
        Difference.adjust(check.main, check.margins)
        check._band_test()
        self.not_run += check.not_run
        self.kenward_roger = check

    def kenward_roger_rows(self) -> list[tuple[Difference, Difference]]:
        """Each main difference next to the same difference in the Kenward-Roger check (sheet Kenward-Roger check).

        Returns:
            (the Kenward-Roger difference, the main difference) for every main level and rate that the check could
            test too.
        """
        if self.kenward_roger is None:
            return []
        out = []
        for d in self.main:
            k = self.find(self.kenward_roger.main, d.pair, d.measure, d.term)
            if k is not None:
                out.append((k, d))
        return out

    def kenward_roger_summary(self) -> list[tuple]:
        """The Kenward-Roger check next to the main test (sheet Kenward-Roger summary): for each margin and each band
        test, the verdict counts with Kenward-Roger, how many verdicts and how many outcomes are the same as the main
        test's, and which verdicts differ.

        Returns:
            Rows: the margin (BAND_LABELS for the band tests), replicated, not replicated, inconclusive, no age effect
            (all with Kenward-Roger), the verdicts that are the same as the main test's ('n of N'), the verdicts that
            differ ('pair measure: verdict (main: verdict)'), and the outcomes that are the same as the main test's
            ('n of N': the level and the rate, or for a band test the gaps at the start and at the end). No rows when
            the check was not run.
        """
        check = self.kenward_roger
        if check is None:
            return []
        rows = []
        for margin in self.margins + tuple(self.BANDS):
            counts = dict.fromkeys(("replicated", "not replicated", "inconclusive", Difference.NO_AGE_EFFECT), 0)
            same, differ, same_outcomes, outcomes = 0, [], 0, 0
            for pm in self.comparisons:
                main = self.replication(self.main, pm.pair.name, pm.measure, margin)
                kr = check.replication(check.main, pm.pair.name, pm.measure, margin)
                if not main[2] or not kr[2]:             # not run, or a difference that could not be tested
                    continue
                counts[kr[2]] += 1
                if kr[2] == main[2]:
                    same += 1
                else:
                    differ.append(f"{pm.pair.name} {pm.measure}: {kr[2]} (main: {main[2]})")
                same_outcomes += sum(a == b for a, b in zip(kr[:2], main[:2]))
                outcomes += 2
            rows.append((self.BAND_LABELS[margin] if margin in self.BANDS else margin, *counts.values(),
                         f"{same} of {same + len(differ)}", "; ".join(differ), f"{same_outcomes} of {outcomes}"))
        return rows

    # ---- reading the results ----
    @staticmethod
    def find(differences: list[Difference], pair: str, measure: str, term: str) -> Difference | None:
        """Find one difference.

        Args:
            differences: The list to look in (e.g. main, per_child, starts or ends).
            pair: 'A', 'B' or 'C'.
            measure: The measure name.
            term: 'level', 'rate', 'level_start' or 'level_end'.

        Returns:
            The Difference, or None if it is not there.
        """
        return next((d for d in differences if (d.pair, d.measure, d.term) == (pair, measure, term)), None)

    def replication(self, differences: list[Difference], pair: str, measure: str, margin: float) -> tuple[str, str,
                                                                                                         str]:
        """The level outcome, the rate outcome and whether the measure replicates, at one margin.

        Args:
            differences: The differences of one method (main or per_child).
            pair: 'A', 'B' or 'C'.
            measure: The measure name.
            margin: The margin, or a key of BANDS for the band test (main model only).

        Returns:
            (level outcome, rate outcome, 'replicated' / 'not replicated' / 'inconclusive' / 'no age effect'; see
            Difference.replicated, with the direction of the main model); '' for a comparison that was not run.
            When the direction decides, the rate's label says so: 'different (opposite directions)' when both
            lines clearly change, in opposite directions, 'no age effect' when neither does.
            The rate test's own outcome stays in the differences (sheet Differences). For a key of BANDS: (the
            outcome of the gap at the start, of the gap at the end, band_verdict()); both gaps say NO_GROWTH when the
            measure does not grow.
        """
        if margin in self.BANDS:
            return self._band_cells(differences, pair, measure, margin)
        level = self.find(differences, pair, measure, "level")
        rate = self.find(differences, pair, measure, "rate")
        if level is None or rate is None:
            return "", "", ""
        pm = next(pm for pm in self.comparisons if (pm.pair.name, pm.measure) == (pair, measure))
        lo, ra = level.outcome(margin), rate.outcome(margin)
        direction = self.direction(pm)
        verdict = Difference.replicated(lo, ra, direction)
        if direction == "opposite":
            ra = self.OPPOSITE_RATE
        elif direction == "neither":
            ra = Difference.NO_AGE_EFFECT
        return lo, ra, verdict

    def _band_cells(self, differences: list[Difference], pair: str, measure: str, key: str = BAND
                    ) -> tuple[str, str, str]:
        """The band test's cells of one pair and measure (see replication()).

        Args:
            differences: The differences of one method; the band test exists for main only.
            pair: 'A', 'B' or 'C'.
            measure: The measure name.
            key: Which band test: a key of BANDS (BAND, one band, or HALF_BAND, half a band).

        Returns:
            (outcome of the gap at the start, outcome of the gap at the end, band_verdict()), or '' each.
        """
        level = self.find(differences, pair, measure, "level")
        if differences is not self.main or level is None or self.find(self.main, pair, measure, "rate") is None:
            return "", "", ""
        start = self.find(self.starts, pair, measure, "level_start")
        end = self.find(self.ends, pair, measure, "level_end")
        if start is not None and end is not None and key in start.tost_bh:
            start_cell, end_cell = start.outcome(key), end.outcome(key)
        else:
            pm = next(pm for pm in self.comparisons if (pm.pair.name, pm.measure) == (pair, measure))
            growth = self.growth(pm)
            start_cell = end_cell = self.NO_GROWTH if growth is not None and growth <= 0 else "not estimated"
        return start_cell, end_cell, self.band_verdict(pair, measure, key)

    def band_verdict(self, pair: str, measure: str, key: str = BAND) -> str:
        """Whether a measure replicates by the band test (main model).

        Args:
            pair: 'A', 'B' or 'C'.
            measure: The measure name.
            key: Which band test: a key of BANDS (BAND, one band, or HALF_BAND, half a band).

        Returns:
            'no age effect' or 'not replicated' when the direction decides (as in Difference.replicated); 'not
            replicated' when the level (at the middle of the shared ages) or the rate is clearly different (p(BH)
            below 0.05); 'replicated' when the gaps at the start and at the end of the shared ages are both within the
            band (TOST p(BH) below 0.05);
            otherwise 'inconclusive' (also when the measure does not grow, so a band has no size); '' if the main
            differences are missing.
        """
        level = self.find(self.main, pair, measure, "level")
        rate = self.find(self.main, pair, measure, "rate")
        if level is None or rate is None:
            return ""
        pm = next(pm for pm in self.comparisons if (pm.pair.name, pm.measure) == (pair, measure))
        direction = self.direction(pm)
        if direction == "neither":
            return Difference.NO_AGE_EFFECT
        if direction == "opposite":
            return "not replicated"
        if any(d.p_bh is not None and d.p_bh < 0.05 for d in (level, rate)):
            return "not replicated"
        start = self.find(self.starts, pair, measure, "level_start")
        end = self.find(self.ends, pair, measure, "level_end")
        if start is not None and end is not None and all(d.tost_bh.get(key, 1.0) < 0.05 for d in (start, end)):
            return "replicated"
        return "inconclusive"

    def band_rows(self, key: str = BAND) -> list[tuple]:
        """The band test of every pair and measure (sheet Band test, and Band test 3 months for HALF_BAND).

        Args:
            key: Which band test: a key of BANDS (BAND, one band, or HALF_BAND, half a band).

        Returns:
            Rows: pair, measure, growth per month (units), the band in the measure's units (BANDS[key] x growth)
            and in SD of the measure; then for the gap at the start and for the gap at the end of the shared ages: in
            months of growth (second corpus minus first; + = the second corpus ahead), its 90% CI in months, the TOST
            p(BH) and the outcome; then the main level's and rate's p(BH) (a clear difference stops replication), the
            direction (DIRECTIONS) and the verdict (band_verdict()). The months are None when the measure does not
            grow (the outcomes then say so).
        """
        rows = []
        for pm in self.comparisons:
            pair, measure = pm.pair.name, pm.measure
            level = self.find(self.main, pair, measure, "level")
            rate = self.find(self.main, pair, measure, "rate")
            if level is None or rate is None:            # could not be tested (see not_run)
                continue
            growth = self.growth(pm)
            start = self.find(self.starts, pair, measure, "level_start")
            end = self.find(self.ends, pair, measure, "level_end")
            start_cell, end_cell, verdict = self._band_cells(self.main, pair, measure, key)
            cells = []
            for d, outcome in ((start, start_cell), (end, end_cell)):
                if d is None or key not in d.tost_bh:
                    cells += [None, None, None, None, outcome]
                    continue
                k = pm.value_sd / growth                 # z scale -> months of growth
                lo, hi = d.ci(0.90)
                cells += [round(d.estimate * k, 1), round(lo * k, 1), round(hi * k, 1), d.tost_bh[key], outcome]
            band = self.band_margins.get((pair, measure))
            months = self.BANDS[key]
            rows.append((pair, measure, None if growth is None else round(growth, 5),
                         None if band is None else round(months * growth, 4),
                         None if band is None else round(band * months / self.BAND_MONTHS, 4), *cells, level.p_bh,
                         rate.p_bh,
                         self.DIRECTIONS[self.direction(pm)], verdict))
        return rows

    def replication_rows(self, differences: list[Difference]) -> list[tuple]:
        """The comparison table: for every pair and measure, the outcomes and the verdict at every margin, and for
        the main model also the band tests (half a band, then one band).

        Args:
            differences: The differences of one method (main or per_child).

        Returns:
            Rows: pair, corpora, measure, the main model's form (model_label()), the direction of each corpus's age
            effect (DIRECTIONS), then (level, rate, replicated) for each margin, then for main (start gap, end gap,
            replicated) of each band test (BANDS: half a band, then one band).
        """
        rows = []
        for pm in self.comparisons:
            cells = []
            for margin in self.margins + (tuple(self.BANDS) if differences is self.main else ()):
                cells += list(self.replication(differences, pm.pair.name, pm.measure, margin))
            fit = self.fits.get((pm.key("main"), "level"))
            rows.append((pm.pair.name, " vs ".join(pm.pair.corpora), pm.measure,
                         self.model_label(fit.form if fit else ""), self.DIRECTIONS[self.direction(pm)], *cells))
        return rows

    @classmethod
    def model_label(cls, form: str) -> str:
        """The model form in words, with its number (1 = the full model, then the fallbacks of RQ2Models.R).

        Args:
            form: The form as RQ2Models.R names it, e.g. 'random slope' or 'random level only (singular)'.

        Returns:
            E.g. 'model 1: own level and rate (full)'; a form that is singular or did not converge keeps that note
            in brackets; any other text (e.g. 'failed: ...') is returned as it is.
        """
        base, _, note = form.partition(" (")
        label = cls.MODEL_FORMS.get(base)
        if label is None:
            return form
        return f"{label} ({note}" if note else label

    def summary_rows(self, differences: list[Difference]) -> list[tuple]:
        """How many measures replicate, per pair and margin.

        Args:
            differences: The differences of one method (main or per_child).

        Returns:
            Rows: pair, margin (BAND_LABELS for the band tests, main only), the margin's reading (MARGIN_READINGS,
            BAND_READINGS), replicated, not replicated, inconclusive, no age effect, and the measures that replicate.
        """
        rows = []
        for pair in self.pairs:
            measures = [pm.measure for pm in self.comparisons if pm.pair.name == pair.name]
            for margin in self.margins + (tuple(self.BANDS) if differences is self.main else ()):
                verdicts = {m: self.replication(differences, pair.name, m, margin)[2] for m in measures}
                counts = [sum(v == k for v in verdicts.values())
                          for k in ("replicated", "not replicated", "inconclusive", Difference.NO_AGE_EFFECT)]
                band = margin in self.BANDS
                rows.append((pair.name, self.BAND_LABELS[margin] if band else margin,
                             self.BAND_READINGS[margin] if band else self.MARGIN_READINGS.get(margin, ""), *counts,
                             ", ".join(m for m, v in verdicts.items() if v == "replicated")))
        return rows

    def unit_rows(self) -> list[tuple]:
        """What each margin means in the measure's own units, and the level margin in months of growth.

        Returns:
            Rows: pair, measure, SD of the measure, SD of age (months), the pair's growth per month (growth(); None
            if the model is missing), then per margin the level difference in the measure's units, the same in
            months of growth (None when the measure does not grow: growth 0 or less), the reading of those months
            (month_reading()) and the rate difference in the measure's units per month.
        """
        rows = []
        for pm in self.comparisons:
            growth = self.growth(pm)
            cells = []
            for margin in self.margins:
                level, rate = pm.in_units(margin)
                months = None if growth is None or growth <= 0 else round(level / growth, 1)
                reading = self.month_reading(months) if months is not None else (
                    self.NO_GROWTH if growth is not None else "")
                cells += [round(level, 4), months, reading, round(rate, 5)]
            rows.append((pm.pair.name, pm.measure, round(pm.value_sd, 4), round(pm.age_sd, 3),
                         None if growth is None else round(growth, 5), *cells))
        return rows

    def month_rows(self) -> list[tuple]:
        """Each level difference of the main test in months of growth: how many months of the pair's own growth
        the second corpus is ahead (+) or behind (-) at the middle of the shared ages, with the 95% CI in months.

        Returns:
            Rows: pair, measure, growth per month (units), the level difference in units, the same in months of
            growth, the 95% CI low and high in months, the reading of the months (month_reading(), by size), and the
            outcome at the main margin. The months and the CI are None (and the reading says why) when the measure
            does not grow.
        """
        rows = []
        for pm in self.comparisons:
            d = self.find(self.main, pm.pair.name, pm.measure, "level")
            if d is None:                                # the difference could not be tested (see not_run)
                continue
            growth = self.growth(pm)
            units = d.estimate * pm.value_sd
            if growth is None or growth <= 0:
                months, low, high = None, None, None
                reading = self.NO_GROWTH if growth is not None else ""
            else:
                lo, hi = d.ci(0.95)
                months = round(units / growth, 1)
                low, high = round(lo * pm.value_sd / growth, 1), round(hi * pm.value_sd / growth, 1)
                reading = self.month_reading(abs(months))
            rows.append((pm.pair.name, pm.measure, None if growth is None else round(growth, 5), round(units, 4),
                         months, low, high, reading, d.outcome(self.MAIN_MARGIN)))
        return rows

    def level_check_rows(self) -> list[tuple[Difference, float | None, Difference | None]]:
        """The levels of the level checks (sheet Level checks), each with its age 0 and the main level.

        Returns:
            (level difference of a check, its age 0 in months, the main level difference or None), for each check
            (LEVEL_CHECKS) in turn.
        """
        out = []
        for centre in self.LEVEL_CHECKS:
            for d in self.level_checks.get(centre, []):
                if d.term != "level":
                    continue
                pm = next(pm for pm in self.comparisons if (pm.pair.name, pm.measure) == (d.pair, d.measure))
                out.append((d, pm.centres[centre], self.find(self.main, d.pair, d.measure, "level")))
        return out

    def level_check_summary(self) -> list[tuple]:
        """The level checks next to the main test (sheet Level checks summary): for each check and margin, how far
        age 0 is from the middle of the shared ages, how much the level differences move, how many measures
        replicate, and how many verdicts are the same as the main test's.

        Returns:
            Rows: the check (the main test first), the margin, the largest distance of age 0 from the middle
            (months), the largest change of a level difference from the main one (SD of the measure), replicated,
            not replicated, inconclusive, no age effect, the verdicts that are the same as the main test's ('n of
            N'), and the verdicts that differ ('pair measure: verdict (main: verdict)').
        """
        middle = PairMeasure.MAIN_CENTRE
        checks = [(self.MAIN_LABEL, self.main, middle)] + [(self.CHECK_METHODS[c], self.level_checks.get(c, []), c)
                                                           for c in self.LEVEL_CHECKS]
        rows = []
        for name, family, centre in checks:
            distances = [abs(pm.centres[centre] - pm.centres[middle]) for pm in self.comparisons
                         if pm.centres[centre] is not None]
            changes = []
            for d in family:
                main = self.find(self.main, d.pair, d.measure, "level") if d.term == "level" else None
                if main is not None:
                    changes.append(abs(d.estimate - main.estimate))
            for margin in self.margins:
                counts = dict.fromkeys(("replicated", "not replicated", "inconclusive", Difference.NO_AGE_EFFECT), 0)
                same, differ = 0, []
                for pm in self.comparisons:
                    verdict = self.replication(family, pm.pair.name, pm.measure, margin)[2]
                    main = self.replication(self.main, pm.pair.name, pm.measure, margin)[2]
                    if not verdict or not main:          # not run, or a difference that could not be tested
                        continue
                    counts[verdict] += 1
                    if verdict == main:
                        same += 1
                    else:
                        differ.append(f"{pm.pair.name} {pm.measure}: {verdict} (main: {main})")
                rows.append((name, margin, round(max(distances), 1) if distances else None,
                             round(max(changes), 3) if changes else None, *counts.values(),
                             f"{same} of {same + len(differ)}", "; ".join(differ)))
        return rows

    @classmethod
    def month_reading(cls, months: float | None) -> str:
        """The reading of a number of months of growth (MONTH_READINGS; the age bands are 6 months wide).

        Args:
            months: Months of growth (0 or more), or None.

        Returns:
            The reading, e.g. 'close to one band'; '' for None.
        """
        if months is None:
            return ""
        return next(text for limit, text in cls.MONTH_READINGS if months < limit)

    def corpus_rates(self, pm: PairMeasure) -> list[tuple[float, float, float, float]] | None:
        """Each corpus's own rate in the main model (the first corpus: the term 'age'; the second: 'age_second' =
        age + rate, with its own standard error), on the z scale.

        Args:
            pm: The pair and measure.

        Returns:
            [(estimate, 95% CI low, 95% CI high, p) for the first corpus, the same for the second], or None if the
            model is missing or gave no usable rate.
        """
        out = []
        for term in ("age", "age_second"):
            f = self.fits.get((pm.key("main"), term))
            if f is None or not all(math.isfinite(x) for x in (f.estimate, f.se, f.df)) or f.se <= 0 or f.df <= 0:
                return None
            half = float(stats.t.ppf(0.975, f.df)) * f.se
            out.append((f.estimate, f.estimate - half, f.estimate + half, f.p))
        return out

    def direction(self, pm: PairMeasure) -> str:
        """How the two corpora's own lines go with age (95% CIs of their rates in the main model).

        Args:
            pm: The pair and measure.

        Returns:
            'neither' (neither line clearly rises or falls: both CIs hold 0), 'opposite' (both CIs leave out 0, with
            opposite signs), 'same' (both CIs leave out 0, same sign), 'first' or 'second' (only that corpus's CI
            leaves out 0; the other line's direction is not known, whatever the sign of its estimate), or '' if a
            rate is missing.
        """
        rates = self.corpus_rates(pm)
        if rates is None:
            return ""
        clear = [low > 0 or high < 0 for _, low, high, _ in rates]
        if not any(clear):
            return "neither"
        if all(clear):
            return "same" if (rates[0][0] > 0) == (rates[1][0] > 0) else "opposite"
        return "first" if clear[0] else "second"

    def direction_rows(self) -> list[tuple]:
        """Each corpus's own age effect in the main model, in the measure's units per month, with the direction.

        Returns:
            Rows: pair, measure, then for each corpus its name, rate per month, 95% CI low and high and p, then the
            direction (DIRECTIONS).
        """
        rows = []
        for pm in self.comparisons:
            rates = self.corpus_rates(pm)
            cells = []
            for i, corpus in enumerate(pm.pair.corpora):
                if rates is None:
                    cells += [corpus, None, None, None, None]
                    continue
                est, low, high, p = rates[i]
                k = pm.value_sd / pm.age_sd                  # z scale -> the measure's units per month
                cells += [corpus, round(est * k, 5), round(low * k, 5), round(high * k, 5), p]
            rows.append((pm.pair.name, pm.measure, *cells, self.DIRECTIONS[self.direction(pm)]))
        return rows

    def growth(self, pm: PairMeasure) -> float | None:
        """The pair's growth per month in the measure's own units: the mean of the two corpora's rates in the main
        model (the two straight lines of line()). A level difference divided by it is the number of months the
        pair needs to grow by that much.

        Args:
            pm: The pair and measure.

        Returns:
            The growth per month in the measure's units (it can be 0 or less: the measure does not grow), or None
            if the main model is missing or gave no rates.
        """
        first, second = self.line(pm, 0), self.line(pm, 1)
        if first is None or second is None or not (math.isfinite(first[1]) and math.isfinite(second[1])):
            return None
        return (first[1] + second[1]) / 2 * pm.value_sd / pm.age_sd

    def line(self, pm: PairMeasure, second: int) -> tuple[float, float] | None:
        """One corpus's fitted line from the main model, on the z scale (age counted from the middle).

        Args:
            pm: The pair and measure.
            second: 0 for the first corpus, 1 for the second.

        Returns:
            (value at age 0, rate), or None if the model is missing.
        """
        key = pm.key("main")
        if (key, "intercept") not in self.fits:
            return None
        value, age = self.fits[(key, "intercept")].estimate, self.fits[(key, "age")].estimate
        if second:
            value += self.fits[(key, "level")].estimate
            age += self.fits[(key, "rate")].estimate
        return value, age

    def model_notes(self) -> list[tuple]:
        """The model form used for every main model and level-check model, and the forms that were dropped.

        Returns:
            Rows: key, form, notes, children, samples.
        """
        return [(f.key, f.form, f.notes, f.children, f.samples) for (key, term), f in self.fits.items()
                if term == "level" and not key.split("|")[2].startswith("without")]

    def console_lines(self) -> list[str]:
        """One line per pair, measure and term, for the console.

        Returns:
            The lines.
        """
        out = []
        for d in self.main:
            lo, hi = d.ci(0.90)
            outcomes = ", ".join(f"{m}: {d.outcome(m)}" for m in self.margins)
            out.append(f"{d.pair} {d.measure:<13} {d.term:<5} {d.estimate:+.2f} [90% CI {lo:+.2f}, {hi:+.2f}]  "
                       f"p(BH) {d.p_bh:.3g}  {outcomes}" if d.p_bh is not None and math.isfinite(d.p_bh)
                       else f"{d.pair} {d.measure:<13} {d.term:<5} not estimated")
        return out
