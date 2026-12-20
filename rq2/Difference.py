# Difference.py
"""One RQ2 difference between two corpora (in level or in rate), with its tests and its outcome."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from scipy import stats


@dataclass
class Difference:
    """The second corpus minus the first, on the pair's z scale (SD of the measure; for the rate, SD of the measure
    per SD of age), with a t distribution (the Satterthwaite degrees of freedom of the mixed model; for the per-child
    check, Welch's in pairs A and C and the regression's residual degrees of freedom (HC3) in pair B).

    Two tests for each margin (Lakens 2017): 'different' = the usual two-sided test that the difference is 0;
    'equivalent' = two one-sided tests (TOST) that it is above -margin and below +margin. Both use p-values adjusted
    with Benjamini-Hochberg over all the differences of one method (adjust()), so the outcome comes from p_bh and
    tost_bh. The CIs are not corrected for the number of tests. The band tests (RQ2Analysis) are TOSTs too, with a
    margin of their own for each pair and measure (one age band of growth, and half a band); their adjusted p is
    tost_bh['band'] and tost_bh['band3'].

    A difference can only be tested when its estimate, standard error and degrees of freedom are real numbers and
    the standard error and degrees of freedom are above 0 (why_unusable()). R gives NA, read as nan, when a model
    cannot estimate something; such a difference is left out of the tests and RQ2Analysis lists it in Not done.
    """

    pair: str                   # 'A', 'B' or 'C'
    measure: str                # e.g. 'MLU'
    term: str                   # 'level' (the difference in level at age 0), 'rate' (the difference in rate),
    #                             'level_start' or 'level_end' (the difference at the start or the end of the shared
    #                             ages, for the band test)
    method: str                 # e.g. 'mixed model' or 'per child'
    estimate: float
    se: float                   # standard error
    df: float                   # degrees of freedom of the t distribution
    children: tuple[int, int]   # children in the first and the second corpus
    samples: tuple[int, int]    # samples (or, for the per-child check, children with a line) in each corpus
    form: str = ""              # the mixed-model form used ('' for the per-child check)
    p_bh: float | None = None   # the two-sided p, adjusted (set by adjust())
    tost_bh: dict = field(default_factory=dict)   # margin (or 'band') -> the TOST p, adjusted

    OUTCOMES = ("equivalent", "different", "different but within the margin", "inconclusive")

    def why_unusable(self) -> str:
        """Why this difference cannot be tested ('' if it can).

        Returns:
            The reason, or '' if the estimate, standard error and degrees of freedom are real numbers and the
            standard error and degrees of freedom are above 0.
        """
        for name, x in (("estimate", self.estimate), ("standard error", self.se), ("degrees of freedom", self.df)):
            if x is None or not math.isfinite(x):
                return f"no usable {name} (the model gave {x})"
        if self.se <= 0:
            return f"standard error {self.se:g}: it must be above 0"
        if self.df <= 0:
            return f"degrees of freedom {self.df:g}: they must be above 0"
        return ""

    @property
    def p(self) -> float:
        """The two-sided p of 'the difference is 0'.

        Returns:
            The p-value from the t distribution with df degrees of freedom.
        """
        return float(2 * stats.t.sf(abs(self.estimate / self.se), self.df))

    def p_tost(self, margin: float) -> float:
        """The TOST p: the larger of the two one-sided p-values, against -margin and against +margin.

        Args:
            margin: The equivalence margin, e.g. 0.2.

        Returns:
            The TOST p (below 0.05 = the 90% CI lies inside -margin to +margin).
        """
        t = stats.t(self.df)
        above_low = t.sf((self.estimate + margin) / self.se)      # H0: difference <= -margin
        below_high = t.cdf((self.estimate - margin) / self.se)    # H0: difference >= +margin
        return float(max(above_low, below_high))

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        """The confidence interval of the difference (not corrected for the number of tests).

        Args:
            level: 0.95 for the difference test, 0.90 for the equivalence test.

        Returns:
            (low, high).
        """
        half = stats.t.ppf(0.5 + level / 2, self.df) * self.se
        return self.estimate - half, self.estimate + half

    def outcome(self, margin: float) -> str:
        """The outcome at one margin, from the adjusted p-values (adjust() must have run).

        Args:
            margin: The equivalence margin, e.g. 0.2, or 'band' or 'band3' for the band tests.

        Returns:
            'equivalent', 'different', 'different but within the margin' (both tests significant: a real difference
            smaller than the margin) or 'inconclusive' (neither). A difference with no two-sided test (the gaps at
            the start and at the end of the shared ages, in the band test) is never 'different'.
        """
        different = self.p_bh is not None and self.p_bh < 0.05
        equivalent = self.tost_bh.get(margin) is not None and self.tost_bh[margin] < 0.05
        if equivalent and different:
            return "different but within the margin"
        if equivalent:
            return "equivalent"
        if different:
            return "different"
        return "inconclusive"

    @staticmethod
    def adjust(differences: list[Difference], margins: tuple[float, ...]) -> None:
        """Benjamini-Hochberg over all the given differences: once over the two-sided p-values (sets p_bh), and once
        per margin over the TOST p-values (sets tost_bh[margin]). A difference that cannot be tested
        (why_unusable()) is left out and keeps p_bh None.

        Args:
            differences: All the differences of one method (e.g. the 60 of the mixed model).
            margins: The margins, e.g. (0.2, 0.5, 0.7).

        Raises:
            ValueError: If a p-value is not between 0 and 1.
        """
        usable = [d for d in differences if not d.why_unusable()]
        if not usable:
            return
        for d, bh in zip(usable, stats.false_discovery_control(Difference._valid([d.p for d in usable], usable),
                                                               method="bh")):
            d.p_bh = float(bh)
        for margin in margins:
            ps = Difference._valid([d.p_tost(margin) for d in usable], usable)
            for d, bh in zip(usable, stats.false_discovery_control(ps, method="bh")):
                d.tost_bh[margin] = float(bh)

    @staticmethod
    def _valid(ps: list[float], differences: list[Difference]) -> list[float]:
        """Make sure every p-value is a number between 0 and 1 before Benjamini-Hochberg.

        Args:
            ps: The p-values.
            differences: The differences they belong to (to name the wrong one).

        Returns:
            The same p-values.

        Raises:
            ValueError: If a p-value is not a number between 0 and 1.
        """
        for p, d in zip(ps, differences):
            if not (math.isfinite(p) and 0.0 <= p <= 1.0):
                raise ValueError(f"p-value {p} for {d.pair} {d.measure} {d.term} ({d.method}) is not between 0 and 1")
        return ps

    NO_AGE_EFFECT = "no age effect"

    @staticmethod
    def replicated(level: str, rate: str, direction: str = "") -> str:
        """Whether a measure replicates in a pair at one margin, from its level and rate outcomes and the direction
        of each corpus's own age effect (RQ2Analysis.direction()).

        Args:
            level: The outcome of the level difference at that margin.
            rate: The outcome of the rate difference at that margin.
            direction: 'neither' (neither corpus's line clearly rises or falls), 'opposite' (both lines clearly
                change, in opposite directions), or anything else (the outcomes decide).

        Returns:
            'no age effect' (direction 'neither': there is no age effect to replicate), 'not replicated' (direction
            'opposite', or either difference clearly there: 'different', or 'different but within the margin'),
            'replicated' (both equivalent) or 'inconclusive' (anything else). A clear difference in level or rate
            is never counted as replicated, even when it is smaller than the margin.
        """
        if direction == "neither":
            return Difference.NO_AGE_EFFECT
        if direction == "opposite":
            return "not replicated"
        if {level, rate} & {"different", "different but within the margin"}:
            return "not replicated"
        if level == rate == "equivalent":
            return "replicated"
        return "inconclusive"
