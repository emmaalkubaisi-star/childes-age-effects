# SyntheticChildren.py
"""Synthetic children with a known level: a table of ages and MLUs, each labelled by two published rules (our rule on
Brown's stages, and Miller & Chapman 1981), side by side, and judged by the three RQ3 norms, to see how often each norm
agrees with each rule."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np

from common.Age import Age
from common.ExcelBook import ExcelBook
from rq3.KidevalNorm import KidevalNorm

if TYPE_CHECKING:                               # only for the type hints, so this file does not need PyTorch
    from rq3.SameNetwork import SameNetwork


class SyntheticChildren:
    """A table of synthetic children: every whole month of the training ages (1;09-3;00) with every MLU from 1.0 to 5.0
    in steps of 0.1. No CHILDES file is read: a synthetic child is only an age and an MLU.

    Two rules give each synthetic child its label (the 'known level'), shown side by side:
    brown-stages: our rule on Brown's stages. Miller & Chapman (1981, Table 6, p. 160) give the MLU of each stage and
        the ages where it is expected (STAGES). A synthetic child whose MLU is in the expected stage is typical; one
        stage below or above is low or high; two or more stages below or above is very low or very high
        (brown_level()). Early I and Late I count as one stage, stage I (MLU 1.00-1.99, expected at 19-26 months); an
        MLU below 1.00 is one stage below stage I. Inside the training ages: stage I at 21-26 months, II at 27-30,
        III at 31-34, Early IV at 35-36.
    miller-chapman-1981: the mean and SD that Miller & Chapman (1981) predict from age (MLU = -.548 + .103 x age,
        equation 1, p. 156; SD = -.0446 + .0205 x age, Table 3 note b, p. 158), with the same lines as the RQ3 norms.
    The three RQ3 norms (mlu-replicate-ai, kideval-engu-toyplay-ai, kideval-table) each give a mean and an SD at each
    age. The score of a synthetic child = (MLU - mean) / SD, and its level (level()) is its group by the lines of RQ3
    (KidevalNorm.group): very low below -2, low -2 to -1, typical -1 to +1, high +1 to +2, very high above +2.
    The table counts agreement with each rule.
    """

    BROWN = "brown-stages"
    MILLER = "miller-chapman-1981"
    LABELS = (BROWN, MILLER)                         # the two rules that give the known level
    LEVELS = KidevalNorm.GROUPS                      # lowest first: the five groups of RQ3
    MLU_FROM, MLU_TO, MLU_STEP = 1.0, 5.0, 0.1       # the MLUs of the synthetic children
    # Brown's stages, lowest first (Miller & Chapman 1981, Table 6, p. 160): (stage, its lowest MLU, the first and last
    # month where it is expected; None = no last month). Early I (1.01-1.49, 19-22 months) and Late I (1.50-1.99,
    # 23-26 months) are one stage, stage I, taken from 1.00. A stage ends where the next one starts.
    STAGES = (("I", 1.00, 19, 26), ("II", 2.00, 27, 30), ("III", 2.50, 31, 34), ("Early IV", 3.00, 35, 38),
              ("Late IV/Early V", 3.50, 39, 42), ("Late V", 4.00, 43, 46), ("Post V", 4.50, 47, None))
    BELOW = "below I"                                # an MLU below 1.00: one stage below stage I
    # how many stages the MLU is from the expected stage -> the level (two or more is very low / very high)
    STEPS = {-1: "low", 0: "typical", 1: "high"}
    MILLER_MEAN = (-0.548, 0.103)                    # MLU = -.548 + .103 x age in months
    MILLER_SD = (-0.0446, 0.0205)                    # SD = -.0446 + .0205 x age in months

    def __init__(self, norms: dict[str, Callable], first_month: int = 21, last_month: int = 36):
        """Keep the norms to compare and the ages of the synthetic children.

        Args:
            norms: Norm name -> a function that gets ages in months (a numpy array) and returns the norm's mean MLU
                and SD at each age (two numpy arrays), e.g. NormModel.predict.
            first_month: The youngest age, in whole months (the training ages of RQ3: 21 = 1;09).
            last_month: The oldest age, in whole months (36 = 3;00).
        """
        self.norms = dict(norms)
        self.months = list(range(first_month, last_month + 1))
        self.names = list(self.LABELS) + list(self.norms)       # every column of levels, the two rules first
        self.rows: list[dict] = []                              # one per synthetic child (run())
        self.means: dict[str, dict[int, tuple[float, float]]] = {}   # norm -> month -> (mean, SD)

    # ---- the two rules ----
    @classmethod
    def mlus(cls) -> list[float]:
        """The MLUs of the synthetic children.

        Returns:
            1.0, 1.1, ... 5.0 (rounded to 2 decimals, so 2.5 is exactly 2.5).
        """
        steps = round((cls.MLU_TO - cls.MLU_FROM) / cls.MLU_STEP)
        return [round(cls.MLU_FROM + i * cls.MLU_STEP, 2) for i in range(steps + 1)]

    @classmethod
    def expected_stage(cls, age: float) -> str | None:
        """Brown's stage expected at an age (Miller & Chapman 1981, Table 6).

        Args:
            age: The age in months (whole months as written: 26.9 is 26).

        Returns:
            e.g. 'I', 'II', 'III', 'Early IV', or None before 19 months.
        """
        month = int(age + 1e-9)
        return next((stage for stage, _, start, end in cls.STAGES if start <= month and (end is None or month <= end)),
                    None)

    @classmethod
    def stage_index(cls, stage: str) -> int:
        """The place of a stage in STAGES.

        Args:
            stage: A stage, or BELOW.

        Returns:
            0 for stage I, 1 for II, ...; -1 for BELOW.
        """
        return -1 if stage == cls.BELOW else [s[0] for s in cls.STAGES].index(stage)

    @classmethod
    def stage_of(cls, mlu: float) -> str:
        """The stage an MLU is in.

        Args:
            mlu: The MLU.

        Returns:
            e.g. 'II' for 2.30, 'III' for 2.50, or BELOW for an MLU below 1.00.
        """
        m = round(mlu, 2)                      # 2.50 stays 2.50 (no 2.4999999 from adding tenths)
        stage = cls.BELOW
        for name, lowest, _, _ in cls.STAGES:
            if m >= lowest:
                stage = name
        return stage

    @classmethod
    def brown_level(cls, mlu: float, age: float) -> str | None:
        """The level of a synthetic child by our rule on Brown's stages: the MLU's stage against the expected stage.
        The same stage is typical, one stage below or above is low or high, two or more is very low or very high.

        Args:
            mlu: The MLU.
            age: The age in months.

        Returns:
            The level (one of LEVELS), or None if no stage is expected at that age.
        """
        expected = cls.expected_stage(age)
        if expected is None:
            return None
        steps = cls.stage_index(cls.stage_of(mlu)) - cls.stage_index(expected)
        if steps in cls.STEPS:
            return cls.STEPS[steps]
        return "very low" if steps < 0 else "very high"

    @classmethod
    def stage_mlu(cls, index: int) -> str:
        """The MLUs of a stage, as text.

        Args:
            index: The place of the stage in STAGES (-1 = below stage I).

        Returns:
            e.g. '2.00-2.49', 'below 1.00', '4.50 or more'.
        """
        if index < 0:
            return f"below {cls.STAGES[0][1]:.2f}"
        lowest = cls.STAGES[index][1]
        if index == len(cls.STAGES) - 1:
            return f"{lowest:.2f} or more"
        return f"{lowest:.2f}-{cls.STAGES[index + 1][1] - 0.01:.2f}"

    @classmethod
    def stage_text(cls, index: int) -> str:
        """The MLUs of a stage with its name, as text.

        Args:
            index: The place of the stage in STAGES (-1 = below stage I).

        Returns:
            e.g. '2.00-2.49 (stage II)', 'below 1.00 (below I)'.
        """
        return f"{cls.stage_mlu(index)} ({cls.BELOW if index < 0 else 'stage ' + cls.STAGES[index][0]})"

    def tested_stages(self) -> list[tuple[int, int, int]]:
        """The stages brown-stages tests: the stages expected at the ages of the synthetic children.

        Returns:
            (place in STAGES, first month, last month) of each, e.g. (0, 21, 26) for stage I.
        """
        out = []
        for i, (_, _, start, end) in enumerate(self.STAGES):
            first, last = max(start, self.months[0]), min(end if end is not None else self.months[-1], self.months[-1])
            if first <= last:
                out.append((i, first, last))
        return out

    def tested_names(self) -> str:
        """The names of the stages brown-stages tests, short.

        Returns:
            e.g. 'stages I, II, III and Early IV'.
        """
        names = [self.STAGES[i][0] for i, _, _ in self.tested_stages()]
        if len(names) == 1:
            return f"stage {names[0]}"
        return "stages " + ", ".join(names[:-1]) + f" and {names[-1]}"

    def tested_text(self) -> str:
        """Which of Brown's stages brown-stages tests, and which it does not, in words.

        Returns:
            One sentence or two, for the notes of the Excel file and the PDF.
        """
        tested = self.tested_stages()
        parts = [f"{'stage ' if n == 0 else ''}{self.STAGES[i][0]} (MLU {self.stage_mlu(i)}) at {first}-{last} months"
                 for n, (i, first, last) in enumerate(tested)]
        which = "the stage" if len(tested) == 1 else f"the {len(tested)} stages"
        text = (f"{self.BROWN} tests only {which} of Brown's that are expected at {Age.fmt(self.months[0])}-"
                f"{Age.fmt(self.months[-1])}: " + ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "")
                + parts[-1] + ".")
        others = [self.STAGES[i][0] for i in range(len(self.STAGES)) if i not in {t[0] for t in tested}]
        if others:
            text += (f" The other stages ({', '.join(others)}) are not expected at these ages and are not tested; "
                     "they only count how many stages away from the expected stage an MLU is.")
        return text

    @classmethod
    def miller(cls, ages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Miller & Chapman's (1981) predicted mean MLU and SD at some ages.

        Args:
            ages: Ages in months.

        Returns:
            The mean MLU and the SD at each age.
        """
        ages = np.asarray(ages, dtype=float)
        return (cls.MILLER_MEAN[0] + cls.MILLER_MEAN[1] * ages, cls.MILLER_SD[0] + cls.MILLER_SD[1] * ages)

    @staticmethod
    def table_norm(norm: KidevalNorm) -> Callable:
        """KIDEVAL's table (kideval-table) in the form the norms are given: ages -> mean and SD, by age band.

        Args:
            norm: KIDEVAL's norm, read from its outputs.

        Returns:
            A function that gets ages in months and returns the band's mean MLU and SD at each age.

        Raises:
            ValueError: (when the function is called) if KIDEVAL's norm for the band of an age was not read.
        """
        def predict(ages: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            bands = [KidevalNorm.band_of(float(a)) for a in np.asarray(ages, dtype=float)]
            missing = sorted({b for b in bands if b not in norm.bands}, key=KidevalNorm.start)
            if missing:
                raise ValueError(f"KIDEVAL's norm for {', '.join(missing)} was not read (no KIDEVAL output of that "
                                 f"band)")
            return (np.array([norm.bands[b][0] for b in bands]), np.array([norm.bands[b][1] for b in bands]))
        return predict

    @staticmethod
    def level(score: float) -> str:
        """The level of an SD score: its group by the lines of RQ3 (KidevalNorm.group).

        Args:
            score: (MLU - mean) / SD.

        Returns:
            'very low' (below -2), 'low' (-2 to -1), 'typical' (-1 to +1), 'high' (+1 to +2) or 'very high'
            (above +2).
        """
        return KidevalNorm.group(score)

    # ---- the table ----
    def run(self) -> None:
        """Make the synthetic children and give each one its level by the two rules and by each norm."""
        ages = np.array(self.months, dtype=float)
        sources = {self.MILLER: self.miller, **self.norms}
        self.means = {}
        for name, predict in sources.items():
            mean, sd = predict(ages)
            self.means[name] = {m: (float(mean[i]), float(sd[i])) for i, m in enumerate(self.months)}
        self.rows = []
        for month in self.months:
            for mlu in self.mlus():
                row = {"age": float(month), "mlu": mlu, "stage": self.expected_stage(month),
                       "score": {}, "level": {self.BROWN: self.brown_level(mlu, month)}}
                for name in sources:
                    mean, sd = self.means[name][month]
                    row["score"][name] = (mlu - mean) / sd
                    row["level"][name] = self.level(row["score"][name])
                self.rows.append(row)

    def pairs(self) -> list[tuple[str, str]]:
        """The comparisons: each rule against everything after it.

        Returns:
            (rule, other) pairs: brown-stages against miller-chapman-1981 and each norm, then miller-chapman-1981
            against each norm.
        """
        return [(label, other) for i, label in enumerate(self.LABELS) for other in self.names[i + 1:]]

    def labelled(self, label: str, other: str) -> list[dict]:
        """The synthetic children that both have a level.

        Args:
            label: The rule.
            other: The other rule or the norm.

        Returns:
            The rows (brown-stages has no label before 19 months).
        """
        return [r for r in self.rows if r["level"][label] is not None and r["level"][other] is not None]

    def agreement(self, label: str, other: str) -> dict:
        """How often a norm (or the other rule) gives a synthetic child the same level as a rule.

        Args:
            label: The rule.
            other: The other rule or the norm.

        Returns:
            'rows', 'same level' (of the five), 'higher' and 'lower' (the other's level is higher or lower than the
            rule's).
        """
        rows = self.labelled(label, other)
        out = Counter(rows=len(rows))
        for r in rows:
            a, b = self.LEVELS.index(r["level"][label]), self.LEVELS.index(r["level"][other])
            out["same level"] += a == b
            out["higher"] += b > a
            out["lower"] += b < a
        return dict(out)

    def balanced(self, label: str, other: str) -> float | None:
        """The balanced share: for each level of the rule, the share of its synthetic children that get the same level
        from the other; then the average of these shares. A level with many synthetic children (e.g. very high, which
        has every high MLU) does not count more than a level with few.

        Args:
            label: The rule.
            other: The other rule or the norm.

        Returns:
            The share (0 to 1), or None if no synthetic child has both levels.
        """
        table = self.cross(label, other)
        shares = []
        for level in self.LEVELS:
            n = sum(v for (a, _), v in table.items() if a == level)
            if n:
                shares.append(table[(level, level)] / n)
        return sum(shares) / len(shares) if shares else None

    def cross(self, label: str, other: str) -> Counter:
        """How the synthetic children move between the levels of a rule and of a norm.

        Args:
            label: The rule.
            other: The other rule or the norm.

        Returns:
            (level by the rule, level by the other) -> number of synthetic children.
        """
        return Counter((r["level"][label], r["level"][other]) for r in self.labelled(label, other))

    def typical_range(self, name: str, month: int) -> str:
        """The MLUs a rule or norm calls typical at an age.

        Args:
            name: The rule or norm.
            month: The age in whole months.

        Returns:
            e.g. '1.48-2.37' (mean - 1 SD to mean + 1 SD), the stage's MLU for brown-stages, '' if none.
        """
        if name == self.BROWN:
            stage = self.expected_stage(month)
            return self.stage_mlu(self.stage_index(stage)) if stage else ""
        mean, sd = self.means[name][month]
        line = KidevalNorm.LINE
        return f"{mean - line * sd:.2f}-{mean + line * sd:.2f}"

    @staticmethod
    def percent(x: float) -> str:
        """A share as a whole percent, never shown as 0% or 100% unless it is exactly that.

        Args:
            x: The share, 0 to 1.

        Returns:
            e.g. '61%'; '>99%' for 0.996; '<1%' for 0.004 or 0.005.
        """
        text = f"{100 * x:.0f}"
        if x > 0 and text == "0":
            return "<1%"
        if x < 1 and text == "100":
            return ">99%"
        return text + "%"

    @classmethod
    def share(cls, n: int, total: int) -> str:
        """A count as a share.

        Args:
            n: The count.
            total: All.

        Returns:
            e.g. '61%', or '' if total is 0.
        """
        return cls.percent(n / total) if total else ""

    # ---- the rows of the Excel file (the PDF draws the summary as bars); first the summary: rules in the columns ----
    OTHER_RULE = "the other rule"                    # the row that compares the two rules with each other
    NEAREST = "nearest"                              # the row that names the norm nearest to each rule

    def summary_cell(self, label: str, other: str, count: str, level: str = "") -> tuple[float | None, str]:
        """One cell of the summary: how often the other agrees with the rule.

        Args:
            label: The rule (the column).
            other: The norm or the other rule (the row).
            count: 'level' (same level), 'balanced' (balanced share) or 'by level' (same level, only the synthetic
                children the rule puts at one level).
            level: The rule's level, for 'by level'.

        Returns:
            (the share, 0 to 1, or None if no synthetic child counts; the cell text, e.g. '70% (456 of 656)').
        """
        if count == "balanced":
            share = self.balanced(label, other)
            return share, "" if share is None else self.percent(share)
        if count == "by level":
            table = self.cross(label, other)
            n = sum(v for (a, _), v in table.items() if a == level)
            same = table[(level, level)]
        else:
            a = self.agreement(label, other)
            n, same = a.get("rows", 0), a.get("same level", 0)
        if not n:
            return None, "none"
        return same / n, f"{self.share(same, n)} ({same} of {n})"

    def summary_blocks(self) -> list[list[tuple]]:
        """The summary, one block per way of counting: how often each norm agrees with each rule.

        Returns:
            Blocks of rows (what is counted, norm, then one cell per rule). In each block: one row per norm, a row for
            the other rule (under brown-stages: miller-chapman-1981 against brown-stages, and the other way round; a
            rule against itself is 'the same rule') and a row naming the nearest norm to each rule.
        """
        counts = [("level", "", "Same level (of 5)"),
                  ("balanced", "", "Balanced share (average over the rule's levels)")]
        counts += [("by level", level, f"Same level, when the rule says {level}") for level in self.LEVELS]
        blocks = []
        for count, level, what in counts:
            shares = {norm: {label: self.summary_cell(label, norm, count, level) for label in self.LABELS}
                      for norm in self.norms}
            rows = [(what, norm) + tuple(shares[norm][label][1] for label in self.LABELS) for norm in self.norms]
            other = []
            for label in self.LABELS:
                rule = next(x for x in self.LABELS if x != label)
                other.append(self.summary_cell(label, rule, count, level)[1])
            rows.append((what, self.OTHER_RULE) + tuple(other))
            nearest = []
            for label in self.LABELS:
                values = {norm: shares[norm][label][0] for norm in self.norms if shares[norm][label][0] is not None}
                best = max(values.values(), default=None)
                nearest.append(" and ".join(n for n, v in values.items() if best is not None
                                            and abs(v - best) < 1e-12))
            rows.append((what, self.NEAREST) + tuple(nearest))
            blocks.append(rows)
        return blocks

    def summary_header(self) -> list[str]:
        """The column names of the summary; the brown-stages column names the stages it tests.

        Returns:
            e.g. ['What is counted', 'Norm', 'brown-stages (stages I, II, III and Early IV only)',
            'miller-chapman-1981'].
        """
        return ["What is counted", "Norm"] + [f"{label} ({self.tested_names()} only)" if label == self.BROWN else label
                                              for label in self.LABELS]

    def summary_rows(self) -> list[tuple]:
        """The summary as one table: the blocks with an empty row between them.

        Returns:
            The rows of sheet Summary.
        """
        out = []
        for block in self.summary_blocks():
            if out:
                out.append(tuple("" for _ in block[0]))
            out += block
        return out

    def agreement_rows(self) -> list[tuple]:
        """One row per comparison.

        Returns:
            (rule, compared with, synthetic children, same level, share, balanced share, higher, lower).
        """
        out = []
        for label, other in self.pairs():
            a = self.agreement(label, other)
            n = a.get("rows", 0)
            balanced = self.balanced(label, other)
            out.append((label, other, n, a.get("same level", 0), self.share(a.get("same level", 0), n),
                        "" if balanced is None else self.percent(balanced), a.get("higher", 0), a.get("lower", 0)))
        return out

    def by_level_rows(self) -> list[tuple]:
        """For each level of each rule: how many synthetic children the norm (or the other rule) puts at the same
        level.

        Returns:
            (rule, level by the rule, compared with, synthetic children, same level, share, higher, lower).
        """
        out = []
        for label, other in self.pairs():
            table = self.cross(label, other)
            for level in self.LEVELS:
                n = sum(v for (a, _), v in table.items() if a == level)
                if not n:
                    continue
                same = table[(level, level)]
                higher = sum(v for (a, b), v in table.items() if a == level and self.LEVELS.index(b)
                             > self.LEVELS.index(a))
                out.append((label, level, other, n, same, self.share(same, n), higher, n - same - higher))
        return out

    def cross_rows(self) -> list[tuple]:
        """The level tables in long form.

        Returns:
            (rule, compared with, level by the rule, level by the other, synthetic children), only cells with children.
        """
        out = []
        for label, other in self.pairs():
            table = self.cross(label, other)
            out += [(label, other, a, b, table[(a, b)]) for a in self.LEVELS for b in self.LEVELS if table[(a, b)]]
        return out

    def range_rows(self) -> list[tuple]:
        """The typical MLUs of every rule and norm at each age.

        Returns:
            (age in months, age y;mm, expected stage, then one range per rule and norm).
        """
        return [(m, Age.fmt(m), self.expected_stage(m) or "") + tuple(self.typical_range(n, m) for n in self.names)
                for m in self.months]

    def norm_rows(self) -> list[tuple]:
        """The mean and SD of miller-chapman-1981 and each norm at each age, with the lines between the levels.

        Returns:
            (norm, age in months, age y;mm, mean, SD, mean - 2 SD, mean - 1 SD, mean + 1 SD, mean + 2 SD).
        """
        line, line2 = KidevalNorm.LINE, KidevalNorm.LINE2
        out = []
        for name, months in self.means.items():
            for m, (mean, sd) in months.items():
                out.append((name, m, Age.fmt(m), round(mean, 3), round(sd, 3), round(mean - line2 * sd, 3),
                            round(mean - line * sd, 3), round(mean + line * sd, 3), round(mean + line2 * sd, 3)))
        return out

    def child_rows(self) -> list[tuple]:
        """One row per synthetic child.

        Returns:
            (number, age in months, age y;mm, MLU, expected stage, the MLU's stage, level by each rule and norm,
            then the score by miller-chapman-1981 and by each norm).
        """
        out = []
        for i, r in enumerate(self.rows, 1):
            levels = tuple(r["level"][n] or "" for n in self.names)
            scores = tuple(round(r["score"][n], 3) for n in self.names[1:])
            out.append((i, int(r["age"]), Age.fmt(r["age"]), r["mlu"], r["stage"] or "", self.stage_of(r["mlu"]))
                       + levels + scores)
        return out

    def rule_rows(self) -> list[tuple]:
        """The two rules, written out.

        Returns:
            (rule, ages, level, MLU or score).
        """
        out = []
        last_stage = len(self.STAGES) - 1
        for e, (stage, _, start, end) in enumerate(self.STAGES):
            first, last = max(start, self.months[0]), min(end if end is not None else self.months[-1], self.months[-1])
            if first > last:
                continue
            ages = f"{first}-{last} months ({Age.fmt(first)}-{Age.fmt(last)}), stage {stage} expected"
            named = self.stage_text
            if e >= 1:
                out.append((self.BROWN, ages, "very low", f"below {self.STAGES[e - 1][1]:.2f} (2 or more stages "
                                                          "below)"))
            out.append((self.BROWN, ages, "low", named(e - 1)))
            out.append((self.BROWN, ages, "typical", named(e)))
            if e + 1 <= last_stage:
                out.append((self.BROWN, ages, "high", named(e + 1)))
            if e + 2 <= last_stage:
                out.append((self.BROWN, ages, "very high", f"{self.STAGES[e + 2][1]:.2f} or more (2 or more stages "
                                                           "above)"))
        line, line2 = KidevalNorm.LINE, KidevalNorm.LINE2
        scores = {"very low": f"score below -{line2:g}", "low": f"-{line2:g} to below -{line:g}",
                  "typical": f"-{line:g} to +{line:g}", "high": f"above +{line:g} to +{line2:g}",
                  "very high": f"above +{line2:g}"}
        for level in self.LEVELS:
            out.append((f"{self.MILLER} and every norm", "all", level, scores[level]))
        return out

    def about(self) -> list[str]:
        """The notes of the About sheet.

        Returns:
            One note per row.
        """
        n = len(self.rows)
        brown = sum(1 for r in self.rows if r["level"][self.BROWN] is not None)
        return [
            "Synthetic children with a known level, to see how often each RQ3 norm agrees with a published rule. No "
            "CHILDES file is used: a synthetic child is only an age and an MLU.",
            f"The table: every whole month from {Age.fmt(self.months[0])} to {Age.fmt(self.months[-1])} (the "
            f"training ages of RQ3) with every MLU from {self.MLU_FROM:.1f} to {self.MLU_TO:.1f} in steps of "
            f"{self.MLU_STEP:.1f}: {n} synthetic children. Sheet Synthetic children.",
            f"Two rules give the known level, side by side. {self.BROWN}: our rule on Brown's stages. Miller & "
            "Chapman (1981, Table 6, p. 160) give the MLU of each stage and the ages where it is expected. A synthetic "
            "child whose MLU is in the expected stage is typical; one stage below or above is low or high; two or "
            "more stages below or above is very low or very high. Early I and Late I count as one stage, stage I "
            "(MLU 1.00-1.99, expected at 19-26 months); an MLU below 1.00 is one stage below stage I. "
            f"{self.tested_text()} {brown} of the {n} synthetic children have a label from this rule. Sheet Rules.",
            f"{self.MILLER}: the mean MLU and SD that Miller & Chapman (1981) predict from age: MLU = -.548 + .103 x "
            "age in months (equation 1, p. 156), SD = -.0446 + .0205 x age (Table 3, note b, p. 158). At 24 months "
            "this gives 1.48-2.37 as mean +/- 1 SD (their Table 3 prints 1.47-2.37, made from rounded numbers).",
            "Each norm gives a score = (MLU - mean) / SD and a level: its group by the lines of RQ3, very low below "
            "-2, low -2 to -1, typical -1 to +1, high +1 to +2, very high above +2 (the same five groups as in "
            "RQ3_test_ai_real.xlsx).",
            "Sheet Summary: the two rules in the columns, the three norms in the rows, and in each cell how often "
            "the norm gives a synthetic child the same level as the rule (the share, and how many of how many). One "
            "block per way of counting: same level (of 5), the balanced share, and the same level for each level of "
            "the rule. The row 'the other rule' compares the two rules with each "
            "other; the row 'nearest' names the norm that agrees most with each rule.",
            "Sheet Agreement: for each rule and each norm, how many synthetic children get the same level (of five), "
            "and how many get a higher or a lower level from the norm. The balanced "
            "share is the average of the shares for each level of the rule (sheet By level), so that a level with "
            "many synthetic children (very high has every high MLU) does not count more than a level with few. Sheet "
            "Level tables: every rule level against every norm level.",
            "Sheet Typical MLU: the MLUs each rule and norm calls typical at each age. Sheet Norms: the mean, the SD "
            "and the lines between the levels of each norm at each age.",
            "Limitation: there is no true gold standard. The two rules do not agree with each other (the first row "
            "of sheet Agreement). Miller & Chapman's norms come from 123 children in one US city (Madison), in free "
            "play with their mother, with MLU counted by hand by Brown's rules (p. 156); the SDs come from small "
            "groups. Our Brown rule is a rule of thumb, with sharp steps between the stages, and the stages are not "
            "equally wide: stage I is 1.00 MLU wide, the others 0.50, so one stage is a bigger step at stage I ages.",
            "Limitation: an MLU below 1.0 cannot happen (every utterance has at least one morpheme), so no synthetic "
            f"child is low by {self.BROWN} at stage I ages, and none is very low at stage II ages.",
            "Limitation: the synthetic children are a grid, not a sample of real children: every MLU counts once at "
            "every age, so the shares depend on the MLUs chosen (1.0 to 5.0). Compare the norms with each other, "
            "and look at the balanced share and sheet By level, rather than reading the shares as rates in real "
            "children.",
            "Source: Miller, J. F., & Chapman, R. S. (1981). The relation between age and mean length of utterance "
            "in morphemes. Journal of Speech and Hearing Research, 24, 154-161.",
        ]

    def save_excel(self, path: Path, same: SameNetwork | None = None) -> None:
        """Save the Excel file. Gives a PermissionError if it is open in Excel.

        Args:
            path: Where to save it, e.g. Results\\RQ3_test_ai_synth.xlsx.
            same: The same-network check, after run_synthetic() (sheet Same network), or None.
        """
        book = ExcelBook()
        book.add_sheet("Summary", self.summary_header(), self.summary_rows(), max_width=50)
        book.add_sheet("Agreement", ["Rule", "Compared with", "Synthetic children", "Same level (of 5)", "Share",
                                     "Balanced share", "Level higher", "Level lower"],
                       self.agreement_rows())
        book.add_sheet("By level", ["Rule", "Level by the rule", "Compared with", "Synthetic children", "Same level",
                                    "Share", "Level higher", "Level lower"], self.by_level_rows())
        book.add_sheet("Level tables", ["Rule", "Compared with", "Level by the rule", "Level by the other",
                                        "Synthetic children"], self.cross_rows())
        book.add_sheet("Typical MLU", ["Age (months)", "Age (y;mm)", "Expected stage"] + self.names,
                       self.range_rows())
        book.add_sheet("Norms", ["Norm", "Age (months)", "Age (y;mm)", "Mean MLU", "SD", "Mean - 2 SD",
                                 "Mean - 1 SD", "Mean + 1 SD", "Mean + 2 SD"], self.norm_rows())
        book.add_sheet("Synthetic children", ["Number", "Age (months)", "Age (y;mm)", "MLU", "Expected stage",
                                            "Stage of the MLU"]
                       + [f"Level {n}" for n in self.names] + [f"Score {n}" for n in self.names[1:]],
                       self.child_rows())
        book.add_sheet("Rules", ["Rule", "Ages", "Level", "MLU or score"], self.rule_rows())
        if same and not same.same_version:
            book.add_sheet("Same network", same.synth_header(), same.synth_rows())
        notes = self.about() + ([same.synth_note()] if same and not same.same_version else [])
        book.add_sheet("About", ["Note"], [(note,) for note in notes], max_width=120)
        path.parent.mkdir(parents=True, exist_ok=True)
        book.save(path)

    def console_lines(self) -> list[str]:
        """The result as console lines.

        Returns:
            One line per comparison, e.g. 'brown-stages vs mlu-replicate-ai: 160 synthetic children, same level 98
            (61%)'.
        """
        out = [f"Synthetic children: {len(self.rows)} ({Age.fmt(self.months[0])}-{Age.fmt(self.months[-1])}, MLU "
               f"{self.MLU_FROM:.1f}-{self.MLU_TO:.1f} in steps of {self.MLU_STEP:.1f})"]
        for label, other, n, same, s1, balanced, higher, lower in self.agreement_rows():
            out.append(f"  {label} vs {other}: {n} synthetic children, same level {same} ({s1}; balanced "
                       f"{balanced}); the second higher {higher}, lower {lower}")
        return out
