# RQ3Result.py
"""The RQ3 result: for every test sample three scores, from mlu-replicate-ai, from kideval-engu-toyplay-ai and from
kideval-table, their groups, how many samples are in a different group between two of them, and how many samples are
in each group, for each test corpus."""
from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

import numpy as np

from rq3.KidevalNorm import KidevalNorm
from rq3.RQ3Data import RQ3Data

if TYPE_CHECKING:                               # only for the type hints, so this file does not need PyTorch
    from rq3.NormModel import NormModel


class RQ3Result:
    """Three scores for every test sample, the RQ3 result per test corpus, and the samples in each group.

    The three scores (SCORES; the names are set in RQ3Data and shown in every output; the letters are only the keys
    inside the program):
    A = (MLU - mean) / SD with mlu-replicate-ai: our AI, trained on pair C, the corpora whose MLU replicates.
    K = the same with kideval-engu-toyplay-ai: the same AI, the same recipe, trained on KIDEVAL's database, which pools
    corpora without checking that they agree. Only the training data differ between A and K.
    B = (MLU - KIDEVAL's database mean of the sample's band) / KIDEVAL's database SD (KidevalNorm): kideval-table,
    KIDEVAL's own table, as clinicians use it.
    All three use our MLU, so only the norm differs. Each score goes into one of five groups by the 1 and 2 SD lines
    (KidevalNorm.group): very low (below -2), low (-2 to -1), typical (-1 to +1), high (+1 to +2), very high (above
    +2).
    The comparisons (COMPARISONS): A against K is the RQ3 result (replicated against pooled data, the same AI);
    A against B and K against B show the same for KIDEVAL's table. In a comparison of a first and a second score,
    'yes+' = a higher group with the first score (e.g. the second says low, the first typical), 'yes-' = a lower
    group, 'no' = the same group. For each test corpus: how many samples, and what share, are in a different group,
    and how many are yes+ and yes-. A sample is a session where a child has several, a child where each child has
    one file (unit()).
    The groups (group_rows()): with each score, how many samples are in each of the five groups, for each test corpus
    and for all test samples together; they add up to the samples.
    """

    GROUPS = KidevalNorm.GROUPS                 # lowest first: a group further to the right is higher
    ALL = "all test samples"                    # the row of group_rows() over all test corpora
    CHANGES = ("yes+", "yes-")                  # the first score's group higher, lower than the second score's
    SCORES = {"A": RQ3Data.OUR_AI, "K": RQ3Data.KIDEVAL_AI, "B": RQ3Data.KIDEVAL_TABLE}
    # (first score, second score); the first comparison is the RQ3 result
    COMPARISONS = (("A", "K"), ("A", "B"), ("K", "B"))

    def __init__(self, data: RQ3Data, model: NormModel, kideval_model: NormModel):
        """Keep the data (test samples, score B) and the two AIs.

        Args:
            data: The RQ3 data, already loaded.
            model: mlu-replicate-ai, trained or read from the saved file.
            kideval_model: kideval-engu-toyplay-ai, trained or read from the saved file.
        """
        self.data = data
        self.model = model
        self.kideval_model = kideval_model
        self.rows: dict[str, list[dict]] = {}       # test corpus -> one row per test sample

    @classmethod
    def change(cls, group_first: str, group_second: str) -> str:
        """How the group by the first score differs from the group by the second score.

        Args:
            group_first: The group by the first score, e.g. score A (mlu-replicate-ai).
            group_second: The group by the second score, e.g. score K (kideval-engu-toyplay-ai).

        Returns:
            'yes+' if the first group is higher, 'yes-' if it is lower, 'no' if it is the same.
        """
        a, b = cls.GROUPS.index(group_first), cls.GROUPS.index(group_second)
        if a == b:
            return "no"
        return "yes+" if a > b else "yes-"

    @staticmethod
    def key(first: str, second: str) -> str:
        """The row key of a comparison.

        Args:
            first: The first score, e.g. 'A'.
            second: The second score, e.g. 'K'.

        Returns:
            e.g. 'changed A-K'.
        """
        return f"changed {first}-{second}"

    def run(self) -> None:
        """Give every test sample its scores A and K, and put the three scores in their groups."""
        mlu_name = self.data.mlu.name
        for corpus in self.data.corpora:
            samples = [s for s in self.data.test[corpus] if (s.corpus, s.file) in self.data.score_b]
            if not samples:
                self.rows[corpus] = []
                continue
            ages = np.array([s.age for s in samples])
            ours_mean, ours_sd = self.model.predict(ages)
            k_mean, k_sd = self.kideval_model.predict(ages)
            rows = []
            for i, s in enumerate(samples):
                mlu = s.measures[mlu_name]
                band = KidevalNorm.band_of(s.age)
                t_mean, t_sd, _ = self.data.norm.bands[band]
                row = {"corpus": s.corpus, "child": s.child, "file": s.file, "age": s.age, "mlu": mlu,
                       "our mean": float(ours_mean[i]), "our SD": float(ours_sd[i]),
                       "A": float((mlu - ours_mean[i]) / ours_sd[i]),
                       "KIDEVAL AI mean": float(k_mean[i]), "KIDEVAL AI SD": float(k_sd[i]),
                       "K": float((mlu - k_mean[i]) / k_sd[i]),
                       "band": band, "KIDEVAL mean": t_mean, "KIDEVAL SD": t_sd,
                       "B": self.data.score_b[(s.corpus, s.file)]}
                for score in self.SCORES:
                    row[f"group {score}"] = KidevalNorm.group(row[score])
                for first, second in self.COMPARISONS:
                    row[self.key(first, second)] = self.change(row[f"group {first}"], row[f"group {second}"])
                rows.append(row)
            self.rows[corpus] = rows

    def unit(self, corpus: str) -> str:
        """What one sample of a test corpus is.

        Args:
            corpus: The test corpus.

        Returns:
            'children' if every sample is a different child, 'sessions' if not, 'samples' if there are none.
        """
        rows = self.rows[corpus]
        if not rows:
            return "samples"
        return "children" if len({r["child"] for r in rows}) == len(rows) else "sessions"

    def table(self, corpus: str, first: str = "A", second: str = "K") -> Counter:
        """How the samples of one test corpus move between the groups of two scores.

        Args:
            corpus: The test corpus.
            first: The first score.
            second: The second score.

        Returns:
            (group by the second score, group by the first score) -> number of samples.
        """
        return Counter((r[f"group {second}"], r[f"group {first}"]) for r in self.rows[corpus])

    def changed(self, corpus: str, first: str = "A", second: str = "K") -> tuple[int, int]:
        """How many samples of one test corpus are in a different group with two scores (A and K: the RQ3 result).

        Args:
            corpus: The test corpus.
            first: The first score.
            second: The second score.

        Returns:
            (samples in a different group, all samples).
        """
        rows = self.rows[corpus]
        return sum(1 for r in rows if r[self.key(first, second)] != "no"), len(rows)

    def changes(self, corpus: str, first: str = "A", second: str = "K") -> Counter:
        """How many samples of one test corpus have a higher and a lower group with the first score.

        Args:
            corpus: The test corpus.
            first: The first score.
            second: The second score.

        Returns:
            'yes+' -> number of samples, 'yes-' -> number of samples.
        """
        k = self.key(first, second)
        return Counter(r[k] for r in self.rows[corpus] if r[k] != "no")

    def groups(self, corpus: str, score: str) -> Counter:
        """How many samples of one test corpus are in each group with one score.

        Args:
            corpus: The test corpus.
            score: 'A', 'K' or 'B'.

        Returns:
            group -> number of samples (the five groups add up to all samples).
        """
        return Counter(r[f"group {score}"] for r in self.rows[corpus])

    def group_rows(self) -> list[dict]:
        """How many samples are in each group with each score: one row per test corpus, then one for all test samples
        together.

        Returns:
            One dict per row: corpus, unit, n, and 'A', 'K', 'B' (group -> number of samples).
        """
        out = []
        for c in self.data.corpora:
            row = {"corpus": c, "unit": self.unit(c), "n": len(self.rows[c])}
            row.update({score: self.groups(c, score) for score in self.SCORES})
            out.append(row)
        rows = [r for c in self.data.corpora for r in self.rows[c]]
        row = {"corpus": self.ALL, "unit": "samples", "n": len(rows)}
        row.update({score: Counter(r[f"group {score}"] for r in rows) for score in self.SCORES})
        out.append(row)
        return out

    @staticmethod
    def share(count: int, n: int) -> str:
        """A count with its share, for the console.

        Args:
            count: The count.
            n: All samples.

        Returns:
            e.g. '6 (85.7%)', or '0' if there are no samples.
        """
        return f"{count} ({100 * count / n:.1f}%)" if n else str(count)

    def comparison_lines(self, first: str, second: str, indent: str = "  ") -> list[str]:
        """One comparison for every test corpus, for the console: the samples in a different group, yes+ and yes-,
        the 5 x 5 table and the average scores.

        Args:
            first: The first score.
            second: The second score.
            indent: The indent of the lines.

        Returns:
            The console lines.
        """
        out = []
        name1, name2 = self.SCORES[first], self.SCORES[second]
        for corpus in self.data.corpora:
            n_changed, n = self.changed(corpus, first, second)
            moves = self.changes(corpus, first, second)
            out.append(f"{indent}{corpus}: {n_changed} of {n} {self.unit(corpus)} in a different group "
                       f"({100 * n_changed / n:.1f}%): yes+ {moves['yes+']}, yes- {moves['yes-']}" if n else
                       f"{indent}{corpus}: no samples")
            table = self.table(corpus, first, second)
            for b in self.GROUPS:
                cells = ", ".join(f"{a} {table[(b, a)]}" for a in self.GROUPS)
                out.append(f"{indent}  {name2} {b:<9} -> {name1}: {cells}")
            if n:
                means = {s: np.mean([r[s] for r in self.rows[corpus]]) for s in (first, second)}
                out.append(f"{indent}  average score: {name1} {means[first]:+.2f}, {name2} {means[second]:+.2f}")
        return out

    def console_lines(self) -> list[str]:
        """The RQ3 result per test corpus, the other two comparisons, and the samples in each group.

        Returns:
            The console lines.
        """
        ours, kai, table = self.SCORES["A"], self.SCORES["K"], self.SCORES["B"]
        out = [f"RQ3 result: {ours} (trained on the corpora that replicate) against {kai} (the same AI trained on "
               f"KIDEVAL's pooled database); group by {kai} -> group by {ours}; yes+ = {ours}'s group higher, yes- = "
               "lower:"]
        out += self.comparison_lines("A", "K")
        out.append(f"{ours} against {table} (KIDEVAL's own table); yes+ = {ours}'s group higher:")
        out += self.comparison_lines("A", "B")
        out.append(f"{kai} against {table}, the same data with another method; yes+ = {kai}'s group higher:")
        out += self.comparison_lines("K", "B")
        line, line2 = KidevalNorm.LINE, KidevalNorm.LINE2
        out.append(f"Samples in each group (very low = below -{line2:g}; low = -{line2:g} to -{line:g}; typical; "
                   f"high = +{line:g} to +{line2:g}; very high = above +{line2:g}; they add up to all samples):")
        for r in self.group_rows():
            out.append(f"  {r['corpus']}, {r['n']} {r['unit']}:")
            for score, name in self.SCORES.items():
                cells = ", ".join(f"{g} {self.share(r[score][g], r['n'])}" for g in self.GROUPS)
                out.append(f"    {name}: {cells}")
        return out
