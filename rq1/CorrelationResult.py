# CorrelationResult.py
"""The result of one RQ1 test: one measure against age in one corpus."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CorrelationResult:
    """One correlation between a measure and age in one corpus, with its 95% confidence interval (Spearman: of rho;
    rmcorr: of the slope, see Rmcorr)."""

    corpus: str
    measure: str
    method: str                 # 'Spearman' or 'rmcorr'
    children: int               # children in the test
    points: int                 # values in the test (Spearman: one per child; rmcorr: every sample)
    r: float                    # Spearman rho or rmcorr r
    ci_low: float | None        # 95% CI of r: Spearman only (rmcorr gives the CI of the slope, below)
    ci_high: float | None
    p: float
    p_bh: float | None = None   # Benjamini-Hochberg adjusted p (set by RQ1Analysis.benjamini_hochberg)
    p_by: float | None = None   # Benjamini-Yekutieli adjusted p, a stricter check (set by RQ1Analysis.benjamini_hochberg)
    p_method: str = ""          # how p was found, e.g. 'permutation, 100000 shuffles' or 'wild cluster bootstrap, ...'
    p_rmcorr: float | None = None   # rmcorr only: rmcorr's own p, kept to compare; p above decides
    slope: float | None = None      # rmcorr only: the common slope, in the measure's units per month
    slope_low: float | None = None  # rmcorr only: 95% CI of the slope, from the same bootstrap as p (leaves out 0
    slope_high: float | None = None #   exactly when p < 0.05)
    fit: dict = field(default_factory=dict)   # rmcorr only: slope, child means, FitPoints (see Rmcorr.fit)

    @property
    def significant(self) -> bool:
        """Significant after the Benjamini-Hochberg correction (false discovery rate 5%).

        Returns:
            True if p(BH) is below 0.05; False otherwise (also while p(BH) is not set).
        """
        return self.p_bh is not None and self.p_bh < 0.05

    @property
    def significance(self) -> str:
        """'yes' (BH and BY), 'yes, BH only' (rests on BH's assumption, see RQ1Analysis.benjamini_hochberg) or 'no'.

        Returns:
            'yes', 'yes, BH only' or 'no'.
        """
        if not self.significant:
            return "no"
        return "yes" if self.p_by is not None and self.p_by < 0.05 else "yes, BH only"
