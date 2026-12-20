# ChildRow.py
"""One child in a cross-sectional corpus, with the mean of the child's samples."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ChildRow:
    """One row per child for Spearman: the mean of the child's samples (see Spearman.merge)."""

    corpus: str
    child: str
    samples: int            # how many samples were averaged
    age: float              # mean age in months
    value: float            # mean of the measure (a grammatical form: the rate over all the child's words)
    youngest: float = 0.0   # age of the child's first sample (months), to show the age span
    oldest: float = 0.0     # age of the child's last sample (months)

    @property
    def age_span(self) -> float:
        """Months between the child's first and last sample (0 for one sample).

        Returns:
            The age span in months.
        """
        return self.oldest - self.youngest
