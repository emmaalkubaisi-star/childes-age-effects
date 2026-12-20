# Rmcorr.py
"""Repeated-measures correlation (rmcorr, Bakdash & Marusich 2017) for corpora where children are recorded many times."""
from __future__ import annotations

import dataclasses
import itertools
import math
import statistics
from collections import Counter, defaultdict

import numpy as np
from scipy import stats

from common.Sample import Sample
from rq1.AgeTest import AgeTest
from rq1.CorrelationResult import CorrelationResult
from rq1.FitPoint import FitPoint


class Rmcorr(AgeTest):
    """rmcorr: does a child score higher as the same child grows older?

    This one class holds everything about rmcorr: the test, the log-age check, the square-root check, the checks of
    its assumptions, the bootstrap (the p-value and the slope CI of the test), the linked-recordings test and the
    longitudinal outliers. The sections below follow that order.

    How it works: each child's own mean age and mean measure are taken away (so differences BETWEEN
    children are removed), then one common slope is fitted through all children (parallel lines).
      r   = sum(age_c * value_c) / sqrt(sum(age_c^2) * sum(value_c^2))   (_c = minus the child's own mean)
    r is the effect size, as in the proposal. The same r as the rmcorr R package and pingouin.rm_corr.
    Children with only one sample add nothing to the test and are left out.

    The p-value: the restricted WILD CLUSTER BOOTSTRAP, with the children as the units (Cameron, Gelbach & Miller
    2008; MacKinnon & Webb 2017; Roodman et al. 2019; see the section 'The p-value and the slope CI' below).
    rmcorr's own p (t-test of r with df = samples - children - 1) is kept as p_rmcorr, to compare, not to decide.
    Effective children = (sum of w)^2 / sum of w^2, w = a child's sum of (age - its mean age)^2. test_corpus() runs
    the test only with at least MIN_EFFECTIVE_CHILDREN = 10, otherwise it is listed under Not done. The same rule
    is applied to the log-age check (log_age_row()).
    Why 10: the limit was first set by a simulation of the child-clustered t-test, which with fewer than 10
    effective children said 'p < 0.05' too often when there was no age effect (9-40%). The bootstrap replaced
    that t-test and the limit was kept. A simulation of the bootstrap itself (HANDOVER item 195: made-up corpora
    with linked recordings and no age effect, 2,000 per design) found no such problem below 10: 'p < 0.05' in
    0-5.1% with 3 to 8 effective children, where the t-test gave up to 19%. With very few children the bootstrap
    has the opposite problem: it can hardly give a small p (4 children: 16 sign patterns, smallest p 0.125). So
    the limit is a minimum number of children for the slope to rest on, not a guard against false results. In
    our data every rmcorr test has at least 10 effective children, so the rule removes no test.

    95% CI: for the SLOPE (the measure's change per month inside a child), from the same bootstrap by test
    inversion (Roodman et al. 2019; see the same section below). It leaves out 0 exactly when p < 0.05. r is given
    without a CI. The CI is not corrected for the number of tests.

    diagnostics() checks two assumptions of rmcorr's own p-value (one common slope; independent recordings).

    log_age=True uses the logarithm of age instead of age (see log_age_row()).
    """

    WHY_NOT = ("rmcorr not possible: fewer than 2 children with 2 or more samples, no spread, or a "
               "p-value that cannot be computed (slope and its child-clustered standard error both 0)")
    MIN_EFFECTIVE_CHILDREN = 10       # below this the test is not run (see above)

    def __init__(self, log_age: bool = False):
        """Set up the test.

        Args:
            log_age: True to use log(age in months) instead of age in months (the log-age check).
        """
        super().__init__()
        self.log_age = log_age

    # ------------------------------------------------------------------------------------------------------
    # The test
    # ------------------------------------------------------------------------------------------------------
    def test_corpus(self, corpus: str, measure: str, samples: list[Sample]) -> CorrelationResult | None:
        """rmcorr on every used sample of the corpus, only with enough effective children (see above).
        When there is no result, why_not says why (also for r = +1 or -1, see AgeTest.PERFECT).

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.
            samples: The corpus's used samples.

        Returns:
            The CorrelationResult, or None if there is no result (why_not then says why).
        """
        self.why_not = self.WHY_NOT
        result = self.run(corpus, measure, samples)
        if result is not None and abs(result.r) >= 1:
            self.why_not = self.PERFECT.format(method="rmcorr", r=result.r)
            return None
        if result is not None and result.fit["effective_children"] < self.MIN_EFFECTIVE_CHILDREN:
            effective = self.shown(result.fit["effective_children"])
            self.why_not = (f"rmcorr not run: only {effective:.1f} effective children ({result.children} children; "
                            f"at least {self.MIN_EFFECTIVE_CHILDREN} are needed, so that the slope rests on enough "
                            "children)")
            return None
        return result

    def x(self, s: Sample) -> float:
        """The age used in the test: months, or log(months) when log_age is on.

        Args:
            s: The sample.

        Returns:
            The age in months, or log(age in months) when log_age is on.
        """
        if s.age is None:                    # never happens: run() leaves samples without an age out
            raise ValueError(f"{s.corpus} {s.file}: sample has no age")
        return math.log(s.age) if self.log_age else s.age

    def groups(self, measure: str, samples: list[Sample]) -> dict[str, list[Sample]]:
        """The samples per child, only children with 2 or more samples that have an age and a value.
        A value or age that is not a finite number stops the program with the file named.

        Args:
            measure: The measure name, e.g. MLU.
            samples: The samples.

        Returns:
            A dict child -> the child's samples, only for children with 2 or more such samples.
        """
        groups: defaultdict[str, list[Sample]] = defaultdict(list)
        for s in samples:
            value = s.measures.get(measure)
            if s.age is None or value is None:
                continue
            if not (math.isfinite(s.age) and math.isfinite(value)):
                raise ValueError(f"{s.corpus} {s.file} (child {s.child}): age {s.age}, {measure} {value}: "
                                 f"not a finite number")
            if s.age > 0:                    # log(age) needs age > 0; an age of 0 months is never real
                groups[s.child].append(s)
        return {c: g for c, g in groups.items() if len(g) >= 2}

    def run(self, corpus: str, measure: str, samples: list[Sample], bootstrap: bool = True) -> CorrelationResult | None:
        """rmcorr itself: one common slope through the children's centred samples, with the bootstrap p and slope CI
        (see bootstrap()). test_corpus() adds its rules on top (r = +1 or -1, too few effective children).

        Args:
            corpus: The corpus name, e.g. Gleason.
            measure: The measure name, e.g. MLU.
            samples: The samples (children with fewer than 2 samples are left out, see groups()).
            bootstrap: False to leave out the bootstrap (p is then nan and there is no slope CI); for parts that need
                only r and the fit, such as leave_one_child_out().

        Returns:
            The CorrelationResult with its fit, or None with fewer than 2 children, too few samples, no spread in age or
            in the values, or a p-value that cannot be computed.
        """
        by_child = self.groups(measure, samples)
        n = sum(len(g) for g in by_child.values())
        k = len(by_child)
        df = n - k - 1
        if k < 2 or df < 3:
            return None

        # take away each child's own mean (two passes: means first, then the differences, which is accurate);
        # the sums are added with math.fsum (exact adding), so a near-zero sum is not hurt by rounding
        cross, xx, yy = [], [], []
        means = {}
        for child, group in by_child.items():
            mx = math.fsum(self.x(s) for s in group) / len(group)
            my = math.fsum(s.measures[measure] for s in group) / len(group)
            means[child] = (mx, my)
            for s in group:
                dx, dy = self.x(s) - mx, s.measures[measure] - my
                cross.append(dx * dy)
                xx.append(dx * dx)
                yy.append(dy * dy)
        sxy, sxx, syy = math.fsum(cross), math.fsum(xx), math.fsum(yy)
        if sxx == 0 or syy == 0:
            return None
        # sqrt of each sum separately: sxx * syy could overflow for huge numbers;
        # min/max keep r inside [-1, 1] when rounding puts it a hair outside
        r = self.perfect(max(-1.0, min(1.0, sxy / (math.sqrt(sxx) * math.sqrt(syy)))))
        # r is worked out here, not with pingouin's rm_corr (the same r): pingouin needs at least 3 children,
        # and run() must also work with 2 (and when leave_one_child_out() leaves 2)

        slope = sxy / sxx
        fit = self.fit(by_child, means, measure, slope=slope, sxx=sxx)
        se_child = self.child_se(fit["points"], means, sxx, n, k)
        if se_child == 0 and slope == 0:
            return None                                       # 0 / 0: no p-value can be computed
        result = CorrelationResult(corpus, measure, "rmcorr", k, n, r, None, None, math.nan,
                                   p_rmcorr=self.p_value(r, df), slope=slope)
        result.fit = fit
        result.fit["se_child"] = se_child
        result.fit["effective_children"] = self.effective_children(fit["points"], means)
        if bootstrap:
            boot = self.bootstrap(result)
            result.p, result.slope_low, result.slope_high = boot["p"], boot["slope_low"], boot["slope_high"]
            result.p_method = (f"wild cluster bootstrap, {'all' if boot['exact'] else 'random'} {boot['patterns']:,} "
                               f"sign patterns")
        return result

    @staticmethod
    def effective_children(points: list, means: dict) -> float:
        """(sum of w)^2 / sum of w^2, w = each child's sum of (age - its mean age)^2: how many children of equal weight
        the slope rests on (12 equal children give 12; one child with almost all the age spread gives about 1).

        Args:
            points: The FitPoints of the fit (one per sample).
            means: Child -> (the child's mean age, the child's mean value).

        Returns:
            The number of effective children (0.0 if there is no spread in age).
        """
        w: defaultdict[str, float] = defaultdict(float)
        for pt in points:
            w[pt.child] += (pt.x - means[pt.child][0]) ** 2
        total = math.fsum(w.values())
        return total * total / math.fsum(v * v for v in w.values()) if total > 0 else 0.0

    @staticmethod
    def child_se(points: list, means: dict, sxx: float, n: int, k: int) -> float:
        """Child-clustered (CR1) standard error of the common slope: each child's sum of (age_c * residual) is one
        unit. Same as statsmodels OLS(value ~ child + age).fit(cov_type='cluster'). The bootstrap divides the slope by
        it (the t of the slope).

        Args:
            points: The FitPoints of the fit (one per sample).
            means: Child -> (the child's mean age, the child's mean value).
            sxx: The sum of (age - the child's mean age)^2 over all samples.
            n: The number of samples.
            k: The number of children.

        Returns:
            The child-clustered standard error of the slope.
        """
        terms: defaultdict[str, list] = defaultdict(list)
        for pt in points:
            terms[pt.child].append((pt.x - means[pt.child][0]) * pt.residual)
        score = [math.fsum(v) for v in terms.values()]         # exact adding, as in run()
        params = k + 1                                         # one mean per child + the slope
        factor = (k / (k - 1)) * ((n - 1) / (n - params))
        return math.sqrt(factor * math.fsum(v * v for v in score)) / sxx

    @staticmethod
    def p_value(r: float, df: int) -> float:
        """rmcorr's own p: two-sided t-test of r with df = samples - children - 1 (kept to compare).

        Args:
            r: rmcorr's r.
            df: Samples - children - 1.

        Returns:
            rmcorr's own two-sided p-value (0.0 when r is +1 or -1).
        """
        if abs(r) >= 1:
            return 0.0
        t = r * math.sqrt(df / (1 - r * r))
        return float(2 * stats.t.sf(abs(t), df))

    def fit(self, by_child: dict, means: dict, measure: str, slope: float, sxx: float) -> dict:
        """The parallel lines: fitted value = child's mean + slope * (age - child's mean age).
        Leverage of a point = 1 / (child's samples) + (age - child's mean age)^2 / sxx: how much the point pulls
        its own fitted value. Used to scale the residuals for the outlier list (FitPoint.scaled_residual).

        Args:
            by_child: Child -> the child's samples (see groups()).
            means: Child -> (the child's mean age, the child's mean value).
            measure: The measure name, e.g. MLU.
            slope: The common slope.
            sxx: The sum of (age - the child's mean age)^2 over all samples.

        Returns:
            A dict with 'slope', 'child_means' and 'points' (one FitPoint per sample).
        """
        points = []
        for child, group in by_child.items():
            mx, my = means[child]
            for s in group:
                x = self.x(s)
                points.append(FitPoint(s, x, s.measures[measure], my + slope * (x - mx),
                                       1 / len(group) + (x - mx) ** 2 / sxx))
        return {"slope": slope, "child_means": means, "points": points}

    # ------------------------------------------------------------------------------------------------------
    # The log-age check
    # ------------------------------------------------------------------------------------------------------
    # rmcorr again with log(age) instead of age; the larger |r| fits the data better. Not part of the
    # Benjamini-Hochberg tests. The 10-effective-children rule applies here too, counted on the log scale: below it
    # the log-age p is not given (None, listed under Not done), but the two r are still compared. The p is the
    # bootstrap p, as in the main test; r has no CI.

    def log_age_row(self, main: CorrelationResult, samples: list[Sample]) -> tuple | None:
        """(corpus, measure, r with age, r with log age, p, which fits better, effective children on the log-age
        scale). p is None, and why_not says why, with fewer than MIN_EFFECTIVE_CHILDREN effective children, or when
        r with log age is +1 or -1.

        Args:
            main: The rmcorr result with age in months.
            samples: The corpus's used samples.

        Returns:
            The row described above, or None if rmcorr with log age gives no result.
        """
        log = Rmcorr(log_age=True).run(main.corpus, main.measure, samples)
        if log is None:
            return None
        better = "log age" if abs(log.r) > abs(main.r) else "age"
        effective = log.fit["effective_children"]
        enough = False
        if abs(log.r) >= 1:
            self.why_not = self.PERFECT.format(method="rmcorr with log age", r=log.r)
        elif effective < self.MIN_EFFECTIVE_CHILDREN:
            self.why_not = (f"only {self.shown(effective):.1f} effective children on the log-age scale (at least "
                            f"{self.MIN_EFFECTIVE_CHILDREN} are needed); the two r are still compared")
        else:
            enough = True
        return (main.corpus, main.measure, round(main.r, 3), round(log.r, 3), log.p if enough else None, better,
                self.shown(effective))

    @classmethod
    def shown(cls, effective: float) -> float:
        """Effective children to one decimal, rounded down below MIN_EFFECTIVE_CHILDREN (9.96 shows as 9.9).

        Args:
            effective: The number of effective children.

        Returns:
            The number to one decimal.
        """
        if effective < cls.MIN_EFFECTIVE_CHILDREN:
            return math.floor(effective * 10) / 10
        return round(effective, 1)

    # ------------------------------------------------------------------------------------------------------
    # The square-root check
    # ------------------------------------------------------------------------------------------------------
    # rmcorr again on the square root of each rate (0, 1, 4, 25, 100 become 0, 1, 2, 5, 10); the order of the
    # values stays the same. Age stays in months. Same rules as the main test (at least 10 effective children, no
    # result for r = +1 or -1). Not part of the main results; RQ1Analysis builds the rows (only for the grammatical
    # forms, which are rates).

    def square_root_test(self, main: CorrelationResult, samples: list[Sample]) -> CorrelationResult | None:
        """rmcorr on the square root of the measure, with age in months: the square-root check (see above).

        The samples are copied with the measure's value replaced by its square root; the samples themselves are
        not changed. why_not says why when there is no result.

        Args:
            main: The rmcorr result on the measure itself (its corpus and measure are used).
            samples: The corpus's used samples.

        Returns:
            The CorrelationResult on the square-root scale, or None if there is none.
        """
        rooted = []
        for s in samples:
            value = s.measures.get(main.measure)
            if value is None:
                continue
            if value < 0:                    # a rate never is; stop with the file named
                raise ValueError(f"{s.corpus} {s.file}: {main.measure} = {value} is below 0, so it has no square "
                                 f"root")
            rooted.append(dataclasses.replace(s, measures={main.measure: math.sqrt(value)}))
        test = Rmcorr()                      # age in months, also when called on a log-age test
        result = test.test_corpus(main.corpus, main.measure, rooted)
        self.why_not = test.why_not
        return result

    # ------------------------------------------------------------------------------------------------------
    # The checks of the assumptions, one row per rmcorr test
    # ------------------------------------------------------------------------------------------------------
    # 1. Do the children's slopes differ? Each child gets its own line, and an F-test compares that with one
    #    common slope (the usual 'equal slopes' test of ANCOVA). Children whose samples all have the same age
    #    have no slope of their own and are not part of this test. The residuals of each child's own line are
    #    added up one by one (math.fsum), not with the shortcut syy - sxy^2/sxx, which can round to 0.
    #    When check 3 finds linked recordings, its answer is not used ('cannot be trusted here').
    # 2. The bootstrap p (the p of the test itself, see run()), shown next to rmcorr's own p.
    # 3. Are a child's recordings linked over time? The lag-1 correlation of the residuals around each child's own
    #    line, compared with made-up data with no link (see lag_one()). p < 0.05 = linked.
    # 4. Does one child decide the result? rmcorr again without each child in turn: the smallest and largest r.
    # 5. Most influential sample: the largest Cook's distance (how much all fitted values move without it).

    ALPHA = 0.05                    # p below this = linked recordings, or slopes that differ

    def diagnostics(self, main: CorrelationResult, samples: list[Sample]) -> tuple | None:
        """(corpus, measure, r, rmcorr's own p, p (bootstrap), slopes-differ p, child slopes min / median / max,
        lag-1 residual r, lag-1 r expected with no link, lag-1 p, r without one child min (child) / max,
        max Cook's D (file), effective children, what it means). Always on the age scale (months), also when called
        on a log-age test: the slopes are per month, as the report says.

        Args:
            main: The rmcorr result of one corpus and measure.
            samples: The corpus's used samples.

        Returns:
            The row described above, or None if the result has no fit or fewer than 3 children have 2 or more samples.
        """
        test = Rmcorr() if self.log_age else self              # age in months, also from a log-age test
        by_child = test.groups(main.measure, samples)
        points = main.fit.get("points")
        if not points or len(by_child) < 3:
            return None
        df = main.points - main.children - 1
        rss = sum(p.residual ** 2 for p in points)

        slopes, f_p = test.slopes(by_child, main.measure, rss, main.points)
        p_boot = main.p                                        # the test's own p is the bootstrap p (run())
        lag = test.lag_one(points)                             # (r, expected with no link, p) or None
        low, low_child, high = test.leave_one_child_out(main, samples, by_child)
        cook, cook_file = test.max_cook(points, rss / df, main.children + 1)

        notes = []
        linked = lag is not None and lag[2] < self.ALPHA
        if linked:
            notes.append("a child's recordings look linked (model-based lag-1 check)")
        if f_p is not None and f_p < self.ALPHA:
            notes.append("the slopes-differ test cannot be trusted here (linked recordings make it say 'differ')"
                         if linked else "children grow at different rates")
        if notes:
            boot = "the bootstrap p is still < 0.05" if p_boot < 0.05 else "the bootstrap p is NOT < 0.05"
            notes.append("so rmcorr's own p would be too small and its CI too narrow (that is why the bootstrap p "
                         "and its slope CI are used); " + boot)
        if low * high <= 0:
            notes.append("r changes sign without one child")
        what = "; ".join(notes) or "no problem detected (this does not prove there is none)"
        return (main.corpus, main.measure, round(main.r, 3), main.p_rmcorr, p_boot,
                f_p, round(min(slopes), 3), round(statistics.median(slopes), 3), round(max(slopes), 3),
                *((round(lag[0], 2), round(lag[1], 2), lag[2]) if lag is not None else (None, None, None)),
                round(low, 3), low_child, round(high, 3), round(cook, 3), cook_file,
                round(main.fit["effective_children"], 1), what)

    def slopes(self, by_child: dict, measure: str, rss_common: float, n: int) -> tuple[list[float], float | None]:
        """(each child's own slope, p of the F-test 'all slopes equal').

        Args:
            by_child: Child -> the child's samples (see groups()).
            measure: The measure name, e.g. MLU.
            rss_common: The sum of squared residuals around the common rmcorr lines.
            n: The number of samples.

        Returns:
            (each child's own slope, p of the F-test). The p is None when it cannot be computed: fewer than 2 children
            with a slope of their own, too few samples, or no spread around any line. With no child slope at all, the
            list holds one nan (not a number).
        """
        slopes, rss_own, k_with_slope = [], 0.0, 0
        for group in by_child.values():
            xs = [self.x(s) for s in group]
            ys = [s.measures[measure] for s in group]
            mx, my = math.fsum(xs) / len(xs), math.fsum(ys) / len(ys)
            sxx = math.fsum((x - mx) ** 2 for x in xs)
            sxy = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys))
            b = sxy / sxx if sxx > 0 else 0.0                  # no spread in age: no slope of its own
            if sxx > 0:
                slopes.append(b)
                k_with_slope += 1
            # residuals of the child's own line, one by one (no syy - sxy^2/sxx shortcut, see check 1 above)
            rss_own += math.fsum((y - my - b * (x - mx)) ** 2 for x, y in zip(xs, ys))
        df_own = n - len(by_child) - k_with_slope
        if k_with_slope < 2 or df_own < 1:
            return slopes or [float("nan")], None
        extra = max(0.0, rss_common - rss_own)                 # never below 0 because of rounding
        if rss_own == 0:                                       # every child exactly on its own line
            return slopes, (0.0 if extra > 0 else None)
        f = (extra / (k_with_slope - 1)) / (rss_own / df_own)
        return slopes, float(stats.f.sf(f, k_with_slope - 1, df_own))

    def leave_one_child_out(self, main: CorrelationResult, samples: list[Sample],
                            by_child: dict) -> tuple[float, str, float]:
        """(smallest r, the child left out for it, largest r) when each child is left out in turn.

        Args:
            main: The rmcorr result with all children.
            samples: The corpus's used samples.
            by_child: Child -> the child's samples (the children to leave out in turn).

        Returns:
            (smallest r, the child left out for it, largest r); main's r twice and '' if no run gives a result.
        """
        results = []
        for child in by_child:
            r = self.run(main.corpus, main.measure, [s for s in samples if s.child != child], bootstrap=False)
            if r is not None:
                results.append((r.r, child))
        if not results:
            return main.r, "", main.r
        low = min(results)
        return low[0], low[1], max(results)[0]

    @staticmethod
    def max_cook(points: list, mse: float, params: int) -> tuple[float, str]:
        """(largest Cook's distance, its file). Cook's D = residual^2 / (params * mse) * h / (1 - h)^2.

        Args:
            points: The FitPoints of the fit (one per sample).
            mse: The mean squared residual (residual sum of squares / df).
            params: How many numbers the model fits: one mean per child plus the slope (children + 1).

        Returns:
            (largest Cook's distance, the file of that sample); (0.0, '') if no point can be used.
        """
        best, where = 0.0, ""
        for p in points:
            if p.leverage >= 1 - 1e-12 or mse <= 0:
                continue
            d = p.residual ** 2 / (params * mse) * p.leverage / (1 - p.leverage) ** 2
            if d > best:
                best, where = d, p.sample.file
        return best, where

    # ------------------------------------------------------------------------------------------------------
    # The p-value and the slope CI: the restricted wild cluster bootstrap, with the children as the units
    # ------------------------------------------------------------------------------------------------------
    # Made-up data sets are made from the corpus's own samples by flipping the sign of whole children (all of a
    # child's samples together, weight +1 or -1, 'Rademacher weights'), so every child keeps its ages, its number of
    # recordings and the way its recordings go up and down together.
    # p (Cameron, Gelbach & Miller 2008; MacKinnon & Webb 2017): 'restricted' = the made-up data have no age effect,
    # because they are each child's values around its own mean, flipped. For every flip the t of the slope is worked
    # out (slope / child-clustered standard error, see child_se()); p = the share of flips whose |t| is at least the
    # real |t|. When every pattern is tried the smallest possible p is 2 / 2^children (Manchester, 12 children:
    # 2 / 4,096 = 0.0005); with random patterns it is 1 / (N_FLIPS + 1).
    # Slope CI (Roodman et al. 2019, 'test inversion'): the same test for any slope b0 instead of 0, with the made-up
    # data built around b0 (each child's values around its own mean, minus b0 x (age - its mean age), flipped, plus
    # b0 x (age - its mean age) again). The CI = all slopes b0 whose p is at least 0.05; at b0 = 0 this p is the p
    # above, so the CI leaves out 0 exactly when p < 0.05. Each end is found by stepping out from the slope (1, 2, 4,
    # ... standard errors) until p < 0.05, then halving the gap until it is below 1 millionth of a standard error
    # (or no number is left between the two ends of the gap). Every b0 uses the same sign patterns.
    # Sign patterns: all 2^children of them when that is at most N_FLIPS (the numbers are then exact), otherwise
    # N_FLIPS random ones with a fixed seed, so every run gives the same numbers. The t of each flip is worked out
    # from five sums per pattern (flip_sums()).

    N_FLIPS = 99_999             # random sign patterns when there are more than this many
    FLIP_SEED = 20261027         # fixed, so every run gives the same numbers
    FLIP_BATCH = 10_000          # sign patterns worked out at a time, to keep the memory small
    LEVEL = 0.05                 # p below this = significant before BH; the CI is the 95% CI
    CI_PRECISION = 1e-6          # the ends of the CI are found to this many standard errors

    def bootstrap(self, main: CorrelationResult) -> dict:
        """The p-value and the 95% CI of the slope from the restricted wild cluster bootstrap (see above).

        Args:
            main: An rmcorr result from run() (its fit holds the samples, the child means, the slope and its
                child-clustered standard error).

        Returns:
            A dict: 'p', 'slope_low', 'slope_high', 'patterns' (how many sign patterns) and 'exact' (True if every
            pattern was tried).
        """
        sums = self.child_sums(main)
        k, n = sums["children"], sums["samples"]
        factor = (k / (k - 1)) * ((n - 1) / (n - k - 1))          # the same small-sample factor as child_se()
        exact = 2 ** k <= self.N_FLIPS
        flips = self.flip_sums(sums, self.sign_patterns(k, exact))
        real = self.flip_sums(sums, [np.ones((1, k))])               # no flip: the real data

        def p_at(b0: float) -> float:
            return self.p_at(b0, flips, real, exact, factor, sums["sxx"])

        se = main.fit["se_child"]
        if se == 0:                                                  # every child has exactly the slope
            low = high = main.slope
        else:
            low, high = self.ci_end(p_at, main.slope, -se), self.ci_end(p_at, main.slope, se)
        p = p_at(0.0)
        # 0 is in the CI when its p is at least LEVEL; ci_end() can stop a hair past 0 when the p jumps right at 0,
        # so 0 is put back in
        if p >= self.LEVEL:
            low, high = min(low, 0.0), max(high, 0.0)
        return {"p": p, "slope_low": low, "slope_high": high, "patterns": len(flips["a"]), "exact": exact}

    @staticmethod
    def flip_sums(sums: dict, patterns) -> dict:
        """Five numbers per sign pattern from which its t can be worked out for any tested slope b0 (see t_at()).
        A child flipped with weight w gives w x (cross_y - b0 x sxx_child) to the slope x sxx, and to its score
        w x (cross_y - b0 x sxx_child) - slope x sxx_child = u - b0 x v, with u and v as below.

        Args:
            sums: The sums per child (see child_sums()).
            patterns: Arrays of sign patterns, one row per pattern and one column per child (+1 or -1).

        Returns:
            A dict of numpy arrays, one number per pattern: 'a' and 'b' (the flipped slope is a - b0 x b), and 'uu',
            'uv', 'vv' (the sum of the squared scores is uu - 2 x b0 x uv + b0^2 x vv).
        """
        cross, sxx_child, sxx = sums["cross_y"], sums["sxx_child"], sums["sxx"]
        parts = {name: [] for name in ("a", "b", "uu", "uv", "vv")}
        for weights in patterns:
            wc, ws = weights * cross, weights * sxx_child
            a, b = wc.sum(axis=1) / sxx, ws.sum(axis=1) / sxx
            u, v = wc - a[:, None] * sxx_child, ws - b[:, None] * sxx_child
            for name, value in (("a", a), ("b", b), ("uu", (u * u).sum(axis=1)), ("uv", (u * v).sum(axis=1)),
                                ("vv", (v * v).sum(axis=1))):
                parts[name].append(value)
        return {name: np.concatenate(values) for name, values in parts.items()}

    @staticmethod
    def t_at(b0: float, flips: dict, factor: float, sxx: float) -> np.ndarray:
        """The t of the test 'slope = b0' for every sign pattern: the flipped slope / its child-clustered standard
        error.

        Args:
            b0: The slope that is tested.
            flips: The five numbers per pattern (see flip_sums()).
            factor: The small-sample factor of the child-clustered standard error.
            sxx: The sum of (age - the child's mean age)^2 over all samples.

        Returns:
            One t per pattern (inf when the standard error is 0 and the slope is not; nan when both are 0).
        """
        slope = flips["a"] - b0 * flips["b"]
        scores = np.maximum(flips["uu"] - 2 * b0 * flips["uv"] + b0 * b0 * flips["vv"], 0.0)   # never below 0
        with np.errstate(divide="ignore", invalid="ignore"):
            return slope * sxx / np.sqrt(factor * scores)

    def p_at(self, b0: float, flips: dict, real: dict, exact: bool, factor: float, sxx: float) -> float:
        """The bootstrap p of the test 'slope = b0' (b0 = 0: the p of the test).

        Args:
            b0: The slope that is tested.
            flips: The five numbers per sign pattern (see flip_sums()).
            real: The same for the real data (no flip).
            exact: True if every pattern is in flips.
            factor: The small-sample factor of the child-clustered standard error.
            sxx: The sum of (age - the child's mean age)^2 over all samples.

        Returns:
            The share of flips whose |t| is at least the real |t| (with random patterns: (1 + hits) / (patterns + 1)).
        """
        t_real = abs(float(self.t_at(b0, real, factor, sxx)[0]))
        hits = int(np.sum(np.abs(self.t_at(b0, flips, factor, sxx)) >= t_real * (1 - 1e-12)))
        count = len(flips["a"])
        return hits / count if exact else (1 + hits) / (count + 1)

    def ci_end(self, p_at, slope: float, step: float) -> float:
        """One end of the slope CI: step out from the slope until p < LEVEL, then halve the gap (see above).

        Args:
            p_at: The bootstrap p of the test 'slope = b0', as a function of b0.
            slope: The slope of the test.
            step: The first step: minus or plus one child-clustered standard error.

        Returns:
            The end of the CI (minus or plus infinity if p never falls below LEVEL).
        """
        size = abs(step)
        inside, outside = slope, None
        for _ in range(60):
            if p_at(slope + step) < self.LEVEL:
                outside = slope + step
                break
            inside = slope + step
            step *= 2
        if outside is None:
            return math.copysign(math.inf, step)
        for _ in range(200):                          # far more halvings than ever needed
            middle = (inside + outside) / 2
            if abs(outside - inside) <= self.CI_PRECISION * size or middle in (inside, outside):
                break                                 # precise enough, or no number left between the two
            if p_at(middle) < self.LEVEL:
                outside = middle
            else:
                inside = middle
        return (inside + outside) / 2

    @staticmethod
    def child_sums(main: CorrelationResult) -> dict:
        """The sums per child that the bootstrap needs, from the fit of an rmcorr result.

        Args:
            main: An rmcorr result.

        Returns:
            A dict with 'children', 'samples', 'sxx' (all children), and one number per child (numpy arrays, children
            sorted by name): 'sxx_child' (sum of (age - the child's mean age)^2) and 'cross_y' (sum of
            (age - mean age) x (value - the child's mean value)).
        """
        points, means = main.fit["points"], main.fit["child_means"]
        children = sorted({pt.child for pt in points})
        index = {child: i for i, child in enumerate(children)}
        sxx_child, cross_y = np.zeros(len(children)), np.zeros(len(children))
        for pt in points:
            mx, my = means[pt.child]
            i = index[pt.child]
            dx = pt.x - mx
            sxx_child[i] += dx * dx
            cross_y[i] += dx * (pt.value - my)
        return {"children": len(children), "samples": len(points), "sxx": float(sxx_child.sum()),
                "sxx_child": sxx_child, "cross_y": cross_y}

    def sign_patterns(self, k: int, exact: bool):
        """The sign patterns, FLIP_BATCH at a time: all 2^k of them, or N_FLIPS random ones with the fixed seed.

        Args:
            k: The number of children.
            exact: True for all 2^k patterns.

        Returns:
            A generator of arrays, one row per pattern and one column per child (+1 or -1).
        """
        if exact:
            every = np.array(list(itertools.product((-1.0, 1.0), repeat=k)))
            for start in range(0, len(every), self.FLIP_BATCH):
                yield every[start:start + self.FLIP_BATCH]
            return
        rng = np.random.default_rng(self.FLIP_SEED)
        left = self.N_FLIPS
        while left > 0:
            size = min(self.FLIP_BATCH, left)
            left -= size
            yield rng.choice((-1.0, 1.0), size=(size, k))

    # ------------------------------------------------------------------------------------------------------
    # Are a child's recordings linked?
    # ------------------------------------------------------------------------------------------------------
    # If a child's values go up and down together from one recording to the next, around the child's own growth
    # line (a good day is followed by a good day), the recordings are linked.
    # The number (lag-1 r): each child's values minus the child's OWN straight line in age (residuals); for every
    # pair of neighbouring recordings of the same child (in age order), the residual of the first and of the
    # second. Pooled over all children:
    #     r = sum(first * second) / sqrt(sum(first^2) * sum(second^2))     (over the pairs that are used)
    # A recording that shares its age with another recording of the same child is not paired (their real order is
    # not known). Children with fewer than 3 recordings have no residuals left and are not used.
    # p-value: made-up data with NO link, put through the same fitting. Each child gets independent normal noise with
    # its own spread (the SD of its own residuals), the same ages, and its own line is taken away, LAG_SIMULATIONS
    # times (fixed seed). 'With no link' = the average lag-1 r of these; p = the share with an r at least as large as
    # the real one. p < 0.05 = linked. Only positive links are tested.

    LAG_SIMULATIONS = 1999
    LAG_SEED = 20261012

    def lag_one(self, points: list) -> tuple[float, float, float] | None:
        """(lag-1 r, r expected with no link, p for a positive link), or None if there are no pairs to use.

        Args:
            points: The FitPoints of the fit (one per sample).

        Returns:
            The three numbers described above; None if there are no pairs, or no spread, to use.
        """
        series = self._lag_series(points)
        if not series:
            return None
        real = self._lag_r([(e, pairs) for _, e, pairs, _ in series])
        if real is None:
            return None
        rng = np.random.default_rng(self.LAG_SEED)
        null = self._lag_r([(self._own_line_residuals(rng.standard_normal((self.LAG_SIMULATIONS, len(ages))) * sd,
                                                      ages), pairs)
                            for ages, _, pairs, sd in series])
        p = (1 + int(np.sum(null >= real - 1e-12))) / (self.LAG_SIMULATIONS + 1)
        return float(real), float(np.mean(null)), float(p)

    @classmethod
    def _lag_series(cls, points: list) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
        """Per child with 3 or more recordings and at least one pair: (ages in order, residuals of the child's own
        line, positions i whose pair (i, i+1) is used, SD of those residuals).

        Args:
            points: The FitPoints of the fit (one per sample).

        Returns:
            A list with one tuple per child, as described above.
        """
        by_child = defaultdict(list)
        for p in points:
            by_child[p.child].append((p.age, p.residual))
        out = []
        for rows in by_child.values():
            rows.sort(key=lambda row: row[0])                  # by age only (never by the residual)
            counts = Counter(age for age, _ in rows)
            pairs = [i for i in range(len(rows) - 1) if counts[rows[i][0]] == 1 and counts[rows[i + 1][0]] == 1]
            if len(rows) < 3 or not pairs:
                continue
            ages = np.array([age for age, _ in rows])
            own = cls._own_line_residuals(np.array([e for _, e in rows]), ages)
            sd = math.sqrt(float(own @ own) / (len(rows) - 2))
            out.append((ages, own, np.array(pairs), sd))
        return out

    @staticmethod
    def _own_line_residuals(values: np.ndarray, ages: np.ndarray) -> np.ndarray:
        """values minus the child's own straight line in age; works on one row or many rows at once (last axis).

        Args:
            values: One child's values: one row, or many made-up rows.
            ages: The child's ages, in the same order.

        Returns:
            The residuals, in the same shape as values.
        """
        x = ages - ages.mean()
        y = values - values.mean(axis=-1, keepdims=True)
        xx = float(x @ x)
        if xx == 0:                                            # all recordings at one age: no line, only the mean
            return y
        return y - ((y @ x) / xx)[..., None] * x

    @staticmethod
    def _lag_r(series: list[tuple[np.ndarray, np.ndarray]]):
        """Pooled lag-1 r; works on one residual row per child or on many made-up rows at once (last axis).

        Args:
            series: One (residuals, pair positions) per child; the residuals can be one row or many made-up rows.

        Returns:
            The pooled lag-1 r (one number, or one per made-up row); None if, for a single row, the pairs have no spread
            (nothing to divide by).
        """
        num = first = second = 0.0
        for e, pairs in series:
            a, b = e[..., pairs], e[..., pairs + 1]
            num = num + (a * b).sum(axis=-1)
            first = first + (a * a).sum(axis=-1)
            second = second + (b * b).sum(axis=-1)
        if np.ndim(num) == 0 and first * second == 0:
            return None
        return num / np.sqrt(first * second)

    # ------------------------------------------------------------------------------------------------------
    # Outliers: distance from the child's own line (the rule itself is in AgeTest)
    # ------------------------------------------------------------------------------------------------------
    # The difference is scaled by sqrt(1 - leverage) (FitPoint.scaled_residual).
    # Without an rmcorr fit nothing is flagged and RQ1Analysis lists it under Not done.

    def outliers(self, samples: list[Sample], measure: str,
                 result: CorrelationResult | None) -> list[tuple] | None:
        """Longitudinal corpora: distance from the child's own rmcorr line (result = this corpus's rmcorr test).
        None if there is no fit to compare with.

        Args:
            samples: The corpus's used samples (not needed here: the fit holds them).
            measure: The measure name, e.g. MLU.
            result: This corpus's rmcorr result, or None.

        Returns:
            The outlier rows (see AgeTest.flag_outliers), largest |z| first; an empty list if there are too few samples;
            None if there is no rmcorr result.
        """
        if result is None:
            return None
        points = [p for p in result.fit.get("points", []) if p.scaled_residual is not None]
        if not self.enough_for_outliers([p.sample for p in points]):
            return []
        return self.flag_outliers([(p.sample, p.value, p.fitted, p.scaled_residual) for p in points], measure)
