# ModelFit.py
"""One term of one fitted RQ2 mixed model, as rq2\\RQ2Models.R writes it."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass


# A data class (a record): MixedModels.fit() fills it from the R output; other classes only read it.
@dataclass
class ModelFit:
    """One term of one model: 'intercept' (the first corpus at age 0), 'age' (the first corpus's rate), 'level'
    (second corpus minus first at age 0), 'rate' (second minus first, rate), 'age_second' (the second corpus's own
    rate), 'level_start' or 'level_end' (second minus first at the start or at the end of the shared ages, for the
    band test). All on the pair's z scale."""

    key: str                    # which model, e.g. 'A|MLU|main'
    term: str                   # 'intercept', 'age', 'level', 'rate', 'age_second', 'level_start' or 'level_end'
    estimate: float
    se: float                   # standard error
    df: float                   # Satterthwaite degrees of freedom
    p: float                    # two-sided p of 'the term is 0', with those degrees of freedom
    form: str                   # the model form used, e.g. 'random slope' (see RQ2Models.R)
    notes: str                  # the forms that were tried and dropped, and why ('' if none)
    children: int               # children in the model
    samples: int                # samples in the model
    # the Kenward-Roger standard error, degrees of freedom and p of the same estimate (nan when the model was not
    # asked for them, or when they could not be worked out)
    se_kr: float = float("nan")
    df_kr: float = float("nan")
    p_kr: float = float("nan")

    def kenward_roger(self) -> ModelFit:
        """The same term with the Kenward-Roger numbers in place of the Satterthwaite ones.

        Returns:
            A copy with se, df and p set to se_kr, df_kr and p_kr (the estimate is the same).
        """
        return dataclasses.replace(self, se=self.se_kr, df=self.df_kr, p=self.p_kr)
