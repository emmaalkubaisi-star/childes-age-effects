# Spearman.py
"""Spearman correlation between a measure and age, one value per child (cross-sectional corpora: Gleason, Garvey)."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
from scipy import stats
from statsmodels.nonparametric.smoothers_lowess import lowess

from common.GrammaticalMeasures import GrammaticalForm
from common.Sample import Sample
from rq1.AgeTest import AgeTest
from rq1.ChildRow import ChildRow
from rq1.CorrelationResult import CorrelationResult


class Spearman(AgeTest):
    """Spearman's rho: do older children score higher? One row per child.

    This one class holds everything about the Spearman test: the test itself, one row per child, the mother/father
    check for Gleason, the partner check for Garvey and the cross-sectional outliers.

    One row per child (merge): the mean of the measure and the mean age over the child's samples, so Spearman
    sees each child once. For the grammatical forms (uses per 100 words) the child's value is the rate over all the
    child's words instead (all uses ÷ all words × 100), so a longer sample counts more.
    Gleason: the mother and father sessions are averaged; a child with one session uses that one. Garvey: children
    who appear in more than one file are averaged. The youngest and oldest age of each child are kept (Excel, sheet
    Child means).

    p-value: a permutation test. The ages are kept and the children's values are shuffled among them many times;
    p = how often a shuffle gives a |rho| at least as large as the real one. Ties (Garvey has many children with the
    same age in months) stay exactly as they are. With few
    children every possible order is tried (exact p); otherwise N_SHUFFLES random orders with a fixed seed, so every
    run gives the same p.

    95% confidence interval: Fisher z with the Bonett & Wright (2000) standard error for Spearman,
    sqrt((1 + rho^2 / 2) / (n - 3)).
    """

    N_SHUFFLES = 100_000        # random shuffles when there are more possible orders than this
    SEED = 20261011             # fixed, so the p-value is the same every run
    WHY_NOT = "Spearman not possible: fewer than 4 children, or all values the same"

    # ------------------------------------------------------------------------------------------------------
    # The test
    # ------------------------------------------------------------------------------------------------------
    def test_corpus(self, corpus: str, measure: str, samples: list[Sample]) -> CorrelationResult | None:
        """Spearman on one row per child, made from the corpus's used samples.
        When there is no result, why_not says why (also for rho = +1 or -1, see AgeTest.PERFECT).

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.
            samples: The corpus's used samples.

        Returns:
            The CorrelationResult, or None if there is no result (why_not then says why).
        """
        self.why_not = self.WHY_NOT
        result = self.run(corpus, measure, self.child_rows(samples, measure))
        if result is not None and abs(result.r) >= 1:
            self.why_not = self.PERFECT.format(method="Spearman", r=result.r)
            return None
        return result

    def child_rows(self, samples: list[Sample], measure: str) -> list[ChildRow]:
        """The one row per child that the test uses (see merge).

        Args:
            samples: The corpus's used samples.
            measure: The measure name, e.g. MLU.

        Returns:
            A list with one ChildRow per child that has a value, sorted by child.
        """
        return self.merge(samples, measure)

    def run(self, corpus: str, measure: str, rows: list[ChildRow]) -> CorrelationResult | None:
        """Spearman itself, on one row per child: rho, the permutation p and the 95% CI.

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.
            rows: One ChildRow per child (see merge).

        Returns:
            The CorrelationResult, or None with fewer than 4 children or when all ages or all values are the same.
        """
        n = len(rows)
        if n < 4:
            return None                                   # too few children for a correlation with a CI
        ages, values = [r.age for r in rows], [r.value for r in rows]
        if not all(math.isfinite(x) for x in ages + values):
            raise ValueError(f"{corpus} {measure}: a child mean is not a finite number")
        if len(set(ages)) < 2 or len(set(values)) < 2:
            return None                                   # all the same: no correlation can be computed
        rho = self.perfect(float(stats.spearmanr(ages, values).statistic))
        p, how = self.p_value(ages, values)
        low, high = self.ci(rho, n)
        return CorrelationResult(corpus, measure, "Spearman", n, n, rho, low, high, p, p_method=how)

    def p_value(self, ages: list[float], values: list[float]) -> tuple[float, str]:
        """(two-sided permutation p, how it was found). Spearman = Pearson correlation of the ranks
        (tied values share the average rank), so the ranks are made once and only their pairing is shuffled.

        Args:
            ages: The children's mean ages.
            values: The children's values, in the same order.

        Returns:
            (p, how it was found: 'exact permutation' or 'permutation, N shuffles').
        """
        rank_age = stats.rankdata(ages)
        rank_age = rank_age - rank_age.mean()

        def abs_rank_r(rank_value, axis=-1):
            """|Pearson r| of the age ranks with (shuffled) value ranks, along axis (vectorized).

            Args:
                rank_value: The value ranks: one row, or many shuffled rows.
                axis: The axis along which the ranks run.

            Returns:
                |r| (one number, or one per shuffled row).
            """
            y = rank_value - rank_value.mean(axis=axis, keepdims=True)
            return np.abs((rank_age * y).sum(axis=axis) / np.sqrt((rank_age ** 2).sum() * (y * y).sum(axis=axis)))

        # only the value ranks are shuffled (one sample), so SciPy tries all n! orders when that is few enough
        exact = math.factorial(len(ages)) <= self.N_SHUFFLES
        res = stats.permutation_test((stats.rankdata(values),), abs_rank_r, permutation_type="pairings",
                                     vectorized=True, n_resamples=self.N_SHUFFLES, alternative="greater",
                                     batch=10_000, rng=np.random.default_rng(self.SEED))
        how = "exact permutation" if exact else f"permutation, {self.N_SHUFFLES} shuffles"
        return float(res.pvalue), how

    def ci(self, rho: float, n: int) -> tuple[float, float]:
        """95% confidence interval of rho: Fisher z with the Bonett & Wright (2000) standard error (see the class
        comment).

        Args:
            rho: Spearman's rho.
            n: The number of children.

        Returns:
            (low, high); (rho, rho) when rho is +1 or -1.
        """
        if abs(rho) >= 1:            # no interval can be computed; test_corpus() gives no result for such a test
            return rho, rho
        se = math.sqrt((1 + rho ** 2 / 2) / (n - 3))
        z = math.atanh(rho)
        return math.tanh(z - self.Z95 * se), math.tanh(z + self.Z95 * se)

    # ------------------------------------------------------------------------------------------------------
    # One row per child
    # ------------------------------------------------------------------------------------------------------
    @staticmethod
    def merge(samples: list[Sample], measure: str, folder: str | None = None) -> list[ChildRow]:
        """Make one row per child: the child's mean age and the child's value.

        The value is the mean of the child's sample values. For a grammatical form it is the rate over all the
        child's words: the sum of (sample rate × sample words) ÷ all the child's words, which is all uses ÷ all
        words × 100.

        Args:
            samples: The USED samples of one corpus.
            measure: The measure name, e.g. MLU or Plural.
            folder: Only the samples in this folder (e.g. 'Mother'), or None for all.

        Returns:
            A list with one ChildRow per child that has a value, sorted by child.
        """
        by_words = measure in GrammaticalForm.rate_names()
        groups = defaultdict(list)
        for s in samples:
            if s.age is not None and s.measures.get(measure) is not None and (folder is None or s.folder == folder):
                groups[s.child].append(s)
        rows = []
        for child, group in sorted(groups.items()):
            ages = [s.age for s in group if s.age is not None]          # all of them (filtered above)
            values = [s.measures[measure] for s in group]
            if by_words:
                value = sum(v * s.words for v, s in zip(values, group)) / sum(s.words for s in group)
            else:
                value = sum(values) / len(values)
            rows.append(ChildRow(group[0].corpus, child, len(group), sum(ages) / len(ages), value,
                                 min(ages), max(ages)))
        return rows

    # ------------------------------------------------------------------------------------------------------
    # The Gleason check
    # ------------------------------------------------------------------------------------------------------
    # Spearman on the mother sessions only and on the father sessions only.
    # Only the DIRECTION of rho is compared with the main result, not the p-value:
    # - main result significant, both checks point the same way -> 'holds'
    # - main result significant, a check points the other way   -> 'unclear: report both'
    # - main result not significant                              -> 'not significant: no age effect to check'
    # - fewer than 4 children in the mother or father set        -> 'check not possible'
    # Not part of the Benjamini-Hochberg tests.

    PARENT_FOLDERS = ("Mother", "Father")

    def parent_check(self, main: CorrelationResult, samples: list[Sample]) -> tuple:
        """One row: measure, main rho, mother rho (n), father rho (n), verdict.

        Args:
            main: The main Gleason result of one measure, after Benjamini-Hochberg.
            samples: Gleason's used samples.

        Returns:
            The row described above.
        """
        checks = {}
        for folder in self.PARENT_FOLDERS:
            rows = self.merge(samples, main.measure, folder)
            checks[folder] = self.run(main.corpus, main.measure, rows)
        if not main.significant:
            verdict = "not significant: no age effect to check"
        elif any(c is None for c in checks.values()):
            verdict = "check not possible: too few children in a mother-only or father-only set"
        elif all((c.r > 0) == (main.r > 0) for c in checks.values() if c is not None):
            verdict = "holds"
        else:
            verdict = "unclear: report both"
        mother, father = checks["Mother"], checks["Father"]
        return (main.measure, round(main.r, 3),
                round(mother.r, 3) if mother else None, mother.children if mother else 0,
                round(father.r, 3) if father else None, father.children if father else 0, verdict)

    # ------------------------------------------------------------------------------------------------------
    # The Garvey check
    # ------------------------------------------------------------------------------------------------------
    # Each Garvey file is two children playing together. The children came in groups of three, and each child
    # played with the other two (corpus page), so most children are in two files with two different partners; the
    # main result uses both files (one row per child). The check runs Spearman again on three smaller sets:
    # - children with two samples: only the children whose value rests on two files (a child in one file only,
    #   or whose second sample has too few utterances, is left out)
    # - other-sex partner: only the files where the other child is of the other sex
    # - same-sex partner: only the files where the other child is of the same sex
    # The kind of partner comes from the sex in the @ID lines of the file's two children (partner_kinds()); a file
    # where a child has no sex in @ID is in neither partner set. RQ1Analysis._garvey_check() adds the BH p and
    # compares the conclusion with the main result. Not part of the Benjamini-Hochberg tests.

    GARVEY_CHECKS = ("children with two samples", "other-sex partner", "same-sex partner")

    @staticmethod
    def partner_kinds(samples: list[Sample]) -> dict[tuple[str, str], str]:
        """For each sample, whether the other target child of the same file is of the same sex or the other sex.

        Args:
            samples: All the samples of the corpus, used and excluded (a partner whose own sample is too short
                still has a sex).

        Returns:
            A dict (file, child) -> 'same' or 'other'. A file without exactly two target children, or where a child
            has no sex in @ID, gives no entry.
        """
        by_file = defaultdict(list)
        for s in samples:
            by_file[s.file].append(s)
        kinds = {}
        for group in by_file.values():
            if len(group) != 2 or not all(s.sex for s in group):
                continue
            kind = "same" if group[0].sex == group[1].sex else "other"
            for s in group:
                kinds[(s.file, s.child)] = kind
        return kinds

    def garvey_check(self, main: CorrelationResult, used: list[Sample],
                     kinds: dict[tuple[str, str], str]) -> dict[str, CorrelationResult | None]:
        """Spearman on the three smaller sets of the Garvey check (see above), for one measure.

        Args:
            main: The main Garvey result of one measure.
            used: Garvey's used samples.
            kinds: The kind of partner of each sample (see partner_kinds()).

        Returns:
            A dict: check name (GARVEY_CHECKS) -> its result, or None when the set has fewer than 4 children, all
            ages or all values are the same, or rho is +1 or -1.
        """
        out = {}
        for check in self.GARVEY_CHECKS:
            if check == "children with two samples":
                rows = [r for r in self.merge(used, main.measure) if r.samples >= 2]
            else:
                want = "other" if check == "other-sex partner" else "same"
                rows = self.merge([s for s in used if kinds.get((s.file, s.child)) == want], main.measure)
            result = self.run(main.corpus, main.measure, rows)
            out[check] = result if result is not None and abs(result.r) < 1 else None
        return out

    # ------------------------------------------------------------------------------------------------------
    # Outliers: distance from the corpus age trend (the rule itself is in AgeTest)
    # ------------------------------------------------------------------------------------------------------
    def outliers(self, samples: list[Sample], measure: str,
                 result: CorrelationResult | None) -> list[tuple]:
        """Cross-sectional corpora: distance from the corpus LOWESS age trend through all used samples
        (the test result is not needed).

        Args:
            samples: The corpus's used samples.
            measure: The measure name, e.g. MLU.
            result: The test result (not needed here: the trend is fitted to the samples).

        Returns:
            The outlier rows (see AgeTest.flag_outliers), largest |z| first; an empty list if there are too few samples.
        """
        samples = [s for s in samples if s.age is not None and s.measures.get(measure) is not None]
        if not self.enough_for_outliers(samples):
            return []
        ages = [s.age for s in samples]
        values = [s.measures[measure] for s in samples]
        trend = lowess(values, ages, frac=0.7, return_sorted=False)
        return self.flag_outliers([(s, v, float(t), v - float(t)) for s, v, t in zip(samples, values, trend)],
                                  measure)
