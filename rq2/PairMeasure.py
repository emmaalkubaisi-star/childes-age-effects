# PairMeasure.py
"""One RQ2 comparison of one measure: two corpora at their shared ages, on the pair's own z scale."""
from __future__ import annotations

import numpy as np

from common.CorpusPair import CorpusPair


class PairMeasure:
    """One measure in one pair of corpora (RQ2), at the pair's shared ages (CorpusPair).

    The scale (RQ2_methods_and_plots.docx, 1.2): the measure and age are put on a z scale with the mean and SD of
    all samples of both corpora together. A difference of 0.2 then means 0.2 SD in every measure. Age is counted
    from the middle of the shared ages (age 0 = halfway between the youngest and the oldest shared age), so the
    level compared is the level at the middle. For the level checks, age 0 is at another age (CENTRES).
    """

    MIN_AGES = 3                 # the per-child check: a child needs at least 3 different ages to get a line
    MAIN_CENTRE = "middle"
    # where age 0 is: the main test (the middle of the shared ages), then the level checks: the start of the shared
    # ages, the mean age of the samples, and the balanced mean age (the mean of the two corpora's own mean ages)
    CENTRES = ("middle", "start", "mean age", "balanced mean age")

    def __init__(self, pair: CorpusPair, measure: str, longitudinal: bool):
        """Collect the samples of both corpora at the shared ages that have a value for the measure.

        Args:
            pair: The pair of corpora, with its shared ages.
            measure: The measure name, e.g. 'MLU'.
            longitudinal: True if the children have several ages (pairs A and C), False if about one (pair B).
        """
        self.pair = pair
        self.measure = measure
        self.longitudinal = longitudinal
        # (0 or 1 for the first or the second corpus, child, age in months, value): every sample with a value
        self.points = [(i, s.child_id, s.age, s.measures[measure])
                       for i, corpus in enumerate(pair.corpora) for s in pair.used(corpus)
                       if s.measures.get(measure) is not None]
        values = np.array([p[3] for p in self.points], dtype=float)
        ages = np.array([p[2] for p in self.points], dtype=float)
        enough = len(values) >= 2
        self.value_mean = float(values.mean()) if enough else float("nan")
        self.value_sd = float(values.std(ddof=1)) if enough else float("nan")
        self.age_sd = float(ages.std(ddof=1)) if enough else float("nan")
        own = [[p[2] for p in self.points if p[0] == i] for i in (0, 1)]     # each corpus's ages
        # CENTRES -> age 0 in months (None if it cannot be worked out)
        self.centres = {"middle": None if pair.low is None else (pair.low + pair.high) / 2,
                        "start": pair.low,
                        "mean age": float(ages.mean()) if enough else None,
                        "balanced mean age": float(np.mean([np.mean(a) for a in own])) if all(own) else None}

    @property
    def why_not(self) -> str:
        """Why this comparison cannot be run ('' if it can).

        Returns:
            The reason, or '' if both corpora have at least 2 children with a value and both SDs are above 0.
        """
        if self.pair.low is None:
            return "the two corpora share no ages"
        for i, corpus in enumerate(self.pair.corpora):
            if len(self.children(i)) < 2:
                return f"{corpus} has fewer than 2 children with a value at the shared ages"
        if not (self.value_sd > 0 and self.age_sd > 0):
            return "the values or the ages do not vary"
        return ""

    def children(self, second: int) -> list[str]:
        """The children of one corpus that have a value.

        Args:
            second: 0 for the pair's first corpus, 1 for its second.

        Returns:
            The child ids (corpus:child), sorted.
        """
        return sorted({p[1] for p in self.points if p[0] == second})

    def counts(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """The children and samples of each corpus.

        Returns:
            ((children first, children second), (samples first, samples second)).
        """
        return ((len(self.children(0)), len(self.children(1))),
                (sum(p[0] == 0 for p in self.points), sum(p[0] == 1 for p in self.points)))

    # ---- the z scale ----
    def z_value(self, value: float) -> float:
        """A value on the pair's z scale.

        Args:
            value: The measure in its own units.

        Returns:
            (value - mean) / SD, with the mean and SD of all samples of both corpora.
        """
        return (value - self.value_mean) / self.value_sd

    def z_age(self, age: float, centre: str = MAIN_CENTRE) -> float:
        """An age on the pair's z scale.

        Args:
            age: Age in months.
            centre: Where age 0 is (CENTRES); the middle of the shared ages for the main test.

        Returns:
            (age - age 0) / SD of age.
        """
        return (age - self.centres[centre]) / self.age_sd

    def key(self, variant: str) -> str:
        """The name of one model of this comparison, as RQ2Models.R gets it.

        Args:
            variant: 'main', a level check (e.g. 'start'), or 'without <child>' (pair B, one child left out).

        Returns:
            For example 'A|MLU|main'.
        """
        return f"{self.pair.name}|{self.measure}|{variant}"

    def rows(self, variant: str = "main", centre: str = MAIN_CENTRE, leave_out: str | None = None) -> list[dict]:
        """The rows of one model for RQ2Models.R: one per sample, on the z scale.

        Args:
            variant: The model's name inside this comparison (see key()).
            centre: Where age 0 is (CENTRES).
            leave_out: A child id to leave out (pair B, leave-one-child-out), or None.

        Returns:
            Dicts with key, second, child, age, value, random ('slope' for pairs with several ages per child,
            'level' otherwise), and begin and end (the start and the end of the shared ages on the same age scale,
            for the band test).
        """
        random = "slope" if self.longitudinal else "level"
        begin, end = self.z_age(self.pair.low, centre), self.z_age(self.pair.high, centre)
        return [{"key": self.key(variant), "second": second, "child": child, "age": self.z_age(age, centre),
                 "value": self.z_value(value), "random": random, "begin": begin, "end": end}
                for second, child, age, value in self.points if child != leave_out]

    # ---- for the per-child check ----
    def child_lines(self) -> list[tuple[int, str, float, float]]:
        """Each child's own straight line on the z scale (age counted from the middle): children with at least
        MIN_AGES different ages.

        Returns:
            (second, child, level at age 0, rate) per child.
        """
        out = []
        for second in (0, 1):
            for child in self.children(second):
                pts = [(self.z_age(a), self.z_value(v)) for s, c, a, v in self.points if c == child]
                if len({round(a, 9) for a, _ in pts}) >= self.MIN_AGES:
                    rate, level = np.polyfit([a for a, _ in pts], [v for _, v in pts], 1)
                    out.append((second, child, float(level), float(rate)))
        return out

    def child_means(self) -> list[tuple[int, str, float, float]]:
        """One row per child on the z scale (age counted from the middle): the child's mean age and mean value.

        Returns:
            (second, child, mean age, mean value) per child.
        """
        out = []
        for second in (0, 1):
            for child in self.children(second):
                pts = [(self.z_age(a), self.z_value(v)) for s, c, a, v in self.points if c == child]
                out.append((second, child, float(np.mean([a for a, _ in pts])), float(np.mean([v for _, v in pts]))))
        return out

    # ---- the margin in the measure's own units ----
    def in_units(self, margin: float) -> tuple[float, float]:
        """What a margin means in the measure's own units.

        Args:
            margin: The margin on the z scale, e.g. 0.2.

        Returns:
            (level in the measure's units, rate in the measure's units per month).
        """
        return margin * self.value_sd, margin * self.value_sd / self.age_sd
