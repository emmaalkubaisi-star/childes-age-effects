# PerChildCheck.py
"""The RQ2 per-child check: each child counts once (RQ2_methods_and_plots.docx, 1.5, check 1)."""
from __future__ import annotations

import numpy as np
import statsmodels.api as sm

from rq2.Difference import Difference
from rq2.PairMeasure import PairMeasure


class PerChildCheck:
    """A check of the mixed model, not one of the RQ2 tests. Each child is first reduced to one line (pairs A and C)
    or one row (pair B), so each child counts once.
    - Pairs A and C: each child's own straight line (PairMeasure.child_lines, at least 3 ages); the children's
      levels (at the middle of the shared ages) and rates are compared between the corpora with Welch's t-test
      (Welch 1947).
    - Pair B: one row per child (mean value, mean age), one regression value ~ age * second, with HC3 robust
      standard errors and a t distribution with the residual degrees of freedom. It runs only when each corpus
      has at least MIN_CHILDREN_B children, all four terms can be estimated (the ages vary within each corpus),
      no single child fixes a line on its own (a leverage of 1 makes HC3 impossible), and the results are real
      numbers; otherwise why_not says why.
    """

    METHOD = "per child"
    MIN_CHILDREN_B = 3          # pair B: children per corpus (with 2, each corpus's line goes exactly through both)
    MAX_LEVERAGE = 1 - 1e-8     # pair B: a leverage at or above this counts as 1 (HC3 divides by 1 - leverage)

    def __init__(self):
        """A check with no comparison run yet."""
        self.why_not = ""                                # why the last compare() gave None ('' if it did not)
        self.left_out: tuple[int, int] = (0, 0)          # pairs A and C: children without a line, per corpus

    def compare(self, pm: PairMeasure) -> tuple[Difference, Difference] | None:
        """Compare the two corpora of one pair and measure.

        Args:
            pm: The pair and measure.

        Returns:
            (level difference, rate difference), or None if the check cannot run (the reason is in why_not).
        """
        self.why_not = ""
        return self._welch(pm) if pm.longitudinal else self._regression(pm)

    def _welch(self, pm: PairMeasure) -> tuple[Difference, Difference] | None:
        """Pairs A and C: Welch's t-test on the children's own levels and rates.

        Args:
            pm: The pair and measure.

        Returns:
            (level difference, rate difference), or None if a corpus has fewer than 2 children with a line.
        """
        lines = pm.child_lines()
        n = [sum(s == i for s, *_ in lines) for i in (0, 1)]
        self.left_out = tuple(len(pm.children(i)) - n[i] for i in (0, 1))
        if min(n) < 2:
            self.why_not = f"fewer than 2 children with {pm.MIN_AGES}+ ages in a corpus ({n[0]} and {n[1]})"
            return None
        out = []
        for j, term in ((2, "level"), (3, "rate")):
            x1 = np.array([r[j] for r in lines if r[0] == 0])
            x2 = np.array([r[j] for r in lines if r[0] == 1])
            v1, v2 = x1.var(ddof=1) / len(x1), x2.var(ddof=1) / len(x2)
            df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x1) - 1) + v2 ** 2 / (len(x2) - 1))
            out.append(Difference(pm.pair.name, pm.measure, term, self.METHOD, float(x2.mean() - x1.mean()),
                                  float(np.sqrt(v1 + v2)), float(df), pm.counts()[0], (len(x1), len(x2))))
        return out[0], out[1]

    def _regression(self, pm: PairMeasure) -> tuple[Difference, Difference] | None:
        """Pair B: one row per child, value ~ age * second, HC3 standard errors.

        Args:
            pm: The pair and measure.

        Returns:
            (level difference, rate difference), or None if the regression cannot be run or gives no usable result
            (why_not says why).
        """
        rows = pm.child_means()
        n_children = [sum(r[0] == i for r in rows) for i in (0, 1)]
        if min(n_children) < self.MIN_CHILDREN_B:
            self.why_not = (f"fewer than {self.MIN_CHILDREN_B} children in a corpus ({n_children[0]} and "
                            f"{n_children[1]})")
            return None
        second = np.array([r[0] for r in rows], dtype=float)
        age = np.array([r[2] for r in rows])
        x = np.column_stack([np.ones(len(rows)), age, second, age * second])
        if np.linalg.matrix_rank(x) < x.shape[1]:
            self.why_not = "the ages do not vary within a corpus, so the four terms cannot all be estimated"
            return None
        leverage = np.einsum("ij,jk,ik->i", x, np.linalg.pinv(x.T @ x), x)
        if leverage.max() >= self.MAX_LEVERAGE:
            self.why_not = "one child fixes a corpus's line on its own (leverage 1), so HC3 cannot be computed"
            return None
        fit = sm.OLS(np.array([r[3] for r in rows]), x).fit(cov_type="HC3", use_t=True)
        if not (np.all(np.isfinite(fit.params)) and np.all(np.isfinite(fit.bse))):
            self.why_not = "the regression gave estimates or HC3 standard errors that are not real numbers"
            return None
        n = pm.counts()[0]
        return tuple(Difference(pm.pair.name, pm.measure, term, self.METHOD, float(fit.params[j]),
                                float(fit.bse[j]), float(fit.df_resid), n, n) for j, term in ((2, "level"),
                                                                                             (3, "rate")))
