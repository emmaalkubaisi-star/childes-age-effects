# FitPoint.py
"""One sample in an rmcorr fit: its value, the child's fitted line at its age, and how far off it is."""
from __future__ import annotations

import math
from dataclasses import dataclass

from common.Sample import Sample


@dataclass
class FitPoint:
    """One sample in the rmcorr fit (the Sample itself is kept, so the outlier list names the right file)."""

    sample: Sample
    x: float                    # the age used in the test: months, or log(months)
    value: float                # the measure
    fitted: float               # the child's fitted line at this age
    leverage: float             # how much this point pulls its own fitted value (0-1, see Rmcorr.fit)

    @property
    def child(self) -> str:
        """The child this sample belongs to.

        Returns:
            The child, as named in the sample.
        """
        return self.sample.child

    @property
    def age(self) -> float:
        """Age in months (for plots), also when the test used log(age).

        Returns:
            The sample's age in months.
        """
        return self.sample.age

    @property
    def residual(self) -> float:
        """value - fitted

        Returns:
            The residual: the value minus the child's fitted line.
        """
        return self.value - self.fitted

    @property
    def scaled_residual(self) -> float | None:
        """residual / sqrt(1 - leverage) (the usual 'studentized' scaling).

        Returns:
            The scaled residual, or None if the leverage is 1.
        """
        if self.leverage >= 1 - 1e-12:
            return None
        return self.residual / math.sqrt(1 - self.leverage)
