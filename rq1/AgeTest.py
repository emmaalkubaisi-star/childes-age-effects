# AgeTest.py
"""What both RQ1 tests have in common: one measure against age in one corpus, and the rule for outliers."""
from __future__ import annotations

import math
import statistics

from common.Sample import Sample
from rq1.ChildRow import ChildRow
from rq1.CorrelationResult import CorrelationResult


class AgeTest:
    """Parent class of the two RQ1 tests:
    - Spearman (cross-sectional corpora: Gleason, Garvey), one row per child
    - Rmcorr (longitudinal corpora: Champaign, Manchester, Wells), every sample
    RQ1Analysis picks one per corpus and then uses them the same way: test_corpus() gives the result (from the
    corpus's used samples), outliers() the outlier list, child_rows() the one-row-per-child table if the test
    uses one, why_not the reason when test_corpus() gave no result. run() is each test's own calculation on its own
    input (Spearman: one row per child; Rmcorr: every sample).

    Outliers: samples far from what is expected AT THEIR AGE, listed so they can be looked at by hand. Each test says
    what 'expected' means for its corpora:
    - Rmcorr: the child's OWN fitted line at that age, so a sample is flagged when it does not fit the same
      child's other recordings (e.g. a wrong age in the file)
    - Spearman: the corpus's age trend (LOWESS through all used samples)
    The rule is the same for both, and lives here (flag_outliers):
    robust z = (difference - median difference) / (1.4826 * MAD of the differences). |robust z| above OUTLIER_LIMIT is
    listed. Outliers are only listed, never removed.
    """

    Z95 = 1.959964               # 95% of a normal distribution lies within this many SD of the mean
    OUTLIER_LIMIT = 3.5
    OUTLIER_MIN_SAMPLES = 20     # fewer samples than this: no trend can be trusted, nothing is flagged
    WHY_NOT = ""                 # the usual reason why test_corpus() gives no result (each test fills this in)
    # r of exactly +1 or -1: test_corpus() gives no result (no p-value or CI can be given)
    PERFECT = ("{method} r = {r:+.0f}: a perfect correlation, so no p-value or confidence interval can be given; "
               "check the data")
    # rounding can give a perfect r as 0.9999999999999999 (Spearman with 5, 10, 24 or 49-54 children, for example),
    # so an r this close to +1 or -1 is set to exactly +1 or -1 (perfect())
    PERFECT_TOLERANCE = 1e-12

    def __init__(self):
        """Start the test with the usual reason for no result (test_corpus() may replace it)."""
        self.why_not = self.WHY_NOT  # why the last test_corpus() gave no result (a test can give a more exact reason)

    @classmethod
    def perfect(cls, r: float) -> float:
        """r, set to exactly +1 or -1 when rounding left it a hair inside (see PERFECT_TOLERANCE).

        Args:
            r: A correlation.

        Returns:
            +1.0 or -1.0 if |r| is within PERFECT_TOLERANCE of 1; otherwise r unchanged.
        """
        return math.copysign(1.0, r) if abs(r) >= 1 - cls.PERFECT_TOLERANCE else r

    def test_corpus(self, corpus: str, measure: str, samples: list[Sample]) -> CorrelationResult | None:
        """The RQ1 test for one measure in one corpus, from the corpus's used samples (None if not possible).

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.
            samples: The corpus's used samples.

        Returns:
            The CorrelationResult, or None if the test cannot be run (why_not then says why).
        """
        raise NotImplementedError

    def outliers(self, samples: list[Sample], measure: str,
                 result: CorrelationResult | None) -> list[tuple] | None:
        """Outlier rows for one measure in one corpus (see flag_outliers).

        Args:
            samples: The corpus's used samples.
            measure: The measure name, e.g. MLU.
            result: This corpus's test result for the measure, or None.

        Returns:
            The outlier rows, largest |z| first ([] if none); None if they cannot be searched.
        """
        raise NotImplementedError

    def child_rows(self, samples: list[Sample], measure: str) -> list[ChildRow]:
        """The one-row-per-child table the test works on (for the Excel file).

        Args:
            samples: The corpus's used samples.
            measure: The measure name, e.g. MLU.

        Returns:
            One ChildRow per child; empty here (only Spearman overrides it).
        """
        return []

    @classmethod
    def enough_for_outliers(cls, samples: list[Sample]) -> bool:
        """Are there enough samples to search for outliers (at least OUTLIER_MIN_SAMPLES samples, at 4 or more different
        ages)?

        Args:
            samples: The samples that have an age and a value for the measure.

        Returns:
            True if there are enough; False otherwise.
        """
        return len(samples) >= cls.OUTLIER_MIN_SAMPLES and len({s.age for s in samples}) >= 4

    @classmethod
    def flag_outliers(cls, points: list[tuple], measure: str) -> list[tuple]:
        """points = (sample, value, expected, difference). Rows: (corpus, child, file, age, measure, value,
        expected value, robust z), largest |z| first.

        Args:
            points: One tuple per sample: (sample, value, expected value, difference).
            measure: The measure name, written in each row.

        Returns:
            The rows with |robust z| above OUTLIER_LIMIT, largest |z| first; an empty list if the differences have
            (almost) no spread.
        """
        diffs = [d for *_, d in points]
        med = statistics.median(diffs)
        mad = statistics.median(abs(d - med) for d in diffs) * 1.4826
        # (almost) no spread: z would only measure rounding noise. The limit is relative to the size of the values,
        # so the same samples are flagged whatever the units of the measure
        scale = max(max(abs(value), abs(expected)) for _, value, expected, _ in points)
        if mad <= 1e-9 * scale:
            return []
        rows = []
        for s, value, expected, d in points:
            z = (d - med) / mad
            if abs(z) > cls.OUTLIER_LIMIT:
                rows.append((s.corpus, s.child, s.file, round(s.age, 2), measure, round(value, 3),
                             round(expected, 3), round(z, 2)))
        return sorted(rows, key=lambda row: -abs(row[-1]))
