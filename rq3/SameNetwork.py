# SameNetwork.py
"""The same-network check of RQ3: each AI made again with the version of the network that the other AI chose, so that
the results can be counted for two AIs that share a network."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common.Age import Age
from common.ConsoleLog import ConsoleLog
from rq3.NormModel import NormModel
from rq3.RQ3Data import RQ3Data
from rq3.RQ3Result import RQ3Result
from rq3.SyntheticChildren import SyntheticChildren


class SameNetwork:
    """Each AI chooses its version of the network on its own check (NormModel), so the two AIs can end with different
    versions. This check makes each AI again with the version the other AI chose, by the same recipe as in
    NormModel.run() with only that one version: its leave-one-child-out check (the same random starts), its SD
    factor and the final networks. Then two pairs of AIs share a network:
      'both with <mlu-replicate-ai's version>': mlu-replicate-ai against kideval-engu-toyplay-ai made again with it;
      'both with <kideval-engu-toyplay-ai's version>': mlu-replicate-ai made again with it against
      kideval-engu-toyplay-ai.
    If their results are close to the main results (each AI with its own version), the difference between the AIs
    comes from their training data, not from their networks.

    Step 1 makes the two AIs and saves them next to the main AIs (FILES); steps 2 and 3 read them (make()). Step 1
    also makes each main AI again with its own version, which must give its saved norm again (own_check()). Step 2
    counts the agreement with the two rules on the synthetic children (run_synthetic()); step 3 counts the RQ3 result
    on the real test children (run_real()). If both AIs chose the same version, nothing is made: the main results
    already share a network.
    """

    # the AI made again with the other AI's version, saved in Results (by the AI whose training samples it uses)
    FILES = {RQ3Data.OUR_AI: "RQ3_model_same_network.pt", RQ3Data.KIDEVAL_AI: "RQ3_model_kideval_same_network.pt"}

    def __init__(self, model: NormModel, kideval_model: NormModel):
        """Keep the two AIs; nothing is made or read yet (make()).

        Args:
            model: mlu-replicate-ai.
            kideval_model: kideval-engu-toyplay-ai.
        """
        self.model = model
        self.kideval_model = kideval_model
        self.ours_with_kai: NormModel | None = None     # mlu-replicate-ai made again with the KIDEVAL AI's version
        self.kai_with_ours: NormModel | None = None     # kideval-engu-toyplay-ai made again with our AI's version
        self.own: dict[str, tuple[float, float]] = {}   # AI name -> largest difference (mean, SD) from its saved norm
        self.synthetic: SyntheticChildren | None = None  # step 2: the synthetic children judged by every norm
        # step 3: one (name, our AI, KIDEVAL AI, result) for each pair
        self.pairs: list[tuple[str, NormModel, NormModel, RQ3Result]] = []

    @property
    def same_version(self) -> bool:
        """Whether both AIs chose the same version (then the main results already share a network).

        Returns:
            True if the two chosen versions are the same.
        """
        return tuple(self.model.chosen) == tuple(self.kideval_model.chosen)

    @staticmethod
    def with_version(ai: NormModel, version: tuple) -> NormModel:
        """A new AI from the training samples of an AI, set to one version of the network (not trained yet).

        Args:
            ai: The AI whose training samples are used.
            version: The version (name, hidden layers, units, training steps).

        Returns:
            The new AI: run() checks this version only, chooses it and trains it; load() reads it.
        """
        new = NormModel(ai.samples, ai.device, ai.label)
        new.VERSIONS = (tuple(version),)
        return new

    # ---- making and reading the AIs ----
    def make(self, results: Path, log: ConsoleLog, train: bool) -> None:
        """Read the two AIs made with the other AI's version from Results, or (step 1) make and save them.

        Args:
            results: The Results folder.
            log: Prints each line and writes it to the log file.
            train: True in step 1; False in steps 2 and 3, which only read them.

        Raises:
            FileNotFoundError: In steps 2 and 3, if one cannot be read (step 1 has not made it yet).
        """
        if self.same_version:
            log.say(f"Same-network check: both AIs chose version {self.model.chosen[0]}; nothing to make.")
            return
        made = []
        for ai, other in ((self.model, self.kideval_model), (self.kideval_model, self.model)):
            new = self.with_version(ai, other.chosen)
            path = results / self.FILES[ai.label]
            if new.load(path):
                log.say(f"{ai.label} with version {other.chosen[0]} read from {path}")
            elif not train:
                raise FileNotFoundError(f"{ai.label} with version {other.chosen[0]}: {path} is not there, or it was "
                                        "made from other training samples, settings or model code. Run "
                                        "main-rq3-train-ai.py first (step 1).")
            else:
                log.say(f"Making {ai.label} with version {other.chosen[0]} (the other AI's version) ...")
                new.run()
                new.save(path)
                log.say(f"Saved: {path}")
            made.append(new)
        self.ours_with_kai, self.kai_with_ours = made

    def own_check(self) -> None:
        """Step 1: make each main AI again with its own version; it must give its saved norm again (any difference
        comes only from rounding on the GPU)."""
        for ai in (self.model, self.kideval_model):
            again = self.with_version(ai, ai.chosen)
            again.run()
            self.own[ai.label] = self.difference(ai, again)

    def ages(self) -> np.ndarray:
        """The whole months of the training ages of mlu-replicate-ai, as in the sheet Norms of step 1.

        Returns:
            The ages in months.
        """
        return np.arange(np.floor(min(self.model.ages)), np.floor(max(self.model.ages)) + 1)

    def difference(self, a: NormModel, b: NormModel) -> tuple[float, float]:
        """The largest difference between two norms over the training ages.

        Args:
            a: One norm.
            b: The other norm.

        Returns:
            (largest difference in the mean, largest difference in the SD), in morphemes.
        """
        mean_a, sd_a = a.predict(self.ages())
        mean_b, sd_b = b.predict(self.ages())
        return float(np.abs(mean_a - mean_b).max()), float(np.abs(sd_a - sd_b).max())

    def norms(self) -> list[tuple[str, NormModel]]:
        """Each AI, followed by the same training data with the other AI's version.

        Returns:
            (name, norm), e.g. ('mlu-replicate-ai (A, its own)', ...), ('mlu-replicate-ai with P', ...).
        """
        ours_v, kai_v = self.model.chosen[0], self.kideval_model.chosen[0]
        out = [(f"{RQ3Data.OUR_AI} ({ours_v}, its own)", self.model)]
        if self.ours_with_kai:
            out.append((f"{RQ3Data.OUR_AI} with {kai_v}", self.ours_with_kai))
        out.append((f"{RQ3Data.KIDEVAL_AI} ({kai_v}, its own)", self.kideval_model))
        if self.kai_with_ours:
            out.append((f"{RQ3Data.KIDEVAL_AI} with {ours_v}", self.kai_with_ours))
        return out

    def norm_header(self) -> list[str]:
        """The column names of the sheet Same network norms (step 1).

        Returns:
            The column names.
        """
        return ["Age (months)", "Age (y;mm)"] + [f"{name} {k}" for name, _ in self.norms() for k in ("mean", "SD")]

    def norm_rows(self) -> list[tuple]:
        """The two AIs and the two AIs made again, month by month over the training ages (step 1).

        Returns:
            The rows of the sheet Same network norms.
        """
        ages = self.ages()
        values = [norm.predict(ages) for _, norm in self.norms()]
        return [(int(age), Age.fmt(age)) + tuple(round(float(v[k][i]), 3) for v in values for k in (0, 1))
                for i, age in enumerate(ages)]

    def own_lines(self) -> list[str]:
        """Step 1, for the console: the check of the remaking.

        Returns:
            The console lines.
        """
        return [f"  {name} made again with its own version: largest difference from its saved norm {d_mean:.6f} "
                f"(mean), {d_sd:.6f} (SD) morphemes" for name, (d_mean, d_sd) in self.own.items()]

    def own_note(self) -> str:
        """Step 1, for the About sheet: what was made, and the check of the remaking.

        Returns:
            The note.
        """
        own = "; ".join(f"{name}: {d_mean:.6f} (mean), {d_sd:.6f} (SD)" for name, (d_mean, d_sd) in self.own.items())
        if self.same_version:
            made = f"Both AIs chose version {self.model.chosen[0]}, so the main results already share a network."
        else:
            made = (f"Each AI is made again with the version the other AI chose ({RQ3Data.OUR_AI} with "
                    f"{self.kideval_model.chosen[0]}, {RQ3Data.KIDEVAL_AI} with {self.model.chosen[0]}), by the same "
                    "recipe with only that version (its leave-one-child-out check with the same random starts, its "
                    "SD factor, the final networks), and saved in Results\\" + self.FILES[RQ3Data.OUR_AI] + " and "
                    "Results\\" + self.FILES[RQ3Data.KIDEVAL_AI] + ". Steps 2 and 3 count their results. Sheet Same "
                    "network norms: the four norms month by month.")
        return (f"Same-network check: each AI chooses its version of the network on its own check, so the two AIs "
                f"can end with different versions. {made} Each AI made again with its own version gives its saved "
                f"norm again; largest difference in morphemes: {own}.")

    # ---- step 2: the synthetic children ----
    def run_synthetic(self, first_month: int, last_month: int) -> None:
        """Judge the synthetic children by every norm of norms() and count the agreement with the two rules.

        Args:
            first_month: The youngest age, in whole months.
            last_month: The oldest age, in whole months.
        """
        self.synthetic = SyntheticChildren({name: norm.predict for name, norm in self.norms()}, first_month,
                                           last_month)
        self.synthetic.run()

    def synth_header(self) -> list[str]:
        """The column names of the sheet Same network of step 2.

        Returns:
            The column names.
        """
        return ["Rule", "Norm", "Version", "Synthetic children", "Same level (of 5)", "Share (%)",
                "Balanced share (%)"]

    def synth_rows(self) -> list[tuple]:
        """For each rule and each norm: how often the norm gives a synthetic child the same level as the rule.

        Returns:
            The rows of the sheet Same network of step 2.
        """
        rows = []
        for label in SyntheticChildren.LABELS:
            for name, norm in self.norms():
                a = self.synthetic.agreement(label, name)
                balanced = self.synthetic.balanced(label, name)
                rows.append((label, name, norm.chosen[0], a["rows"], a["same level"],
                             round(100 * a["same level"] / a["rows"], 1),
                             round(100 * balanced, 1) if balanced is not None else ""))
        return rows

    def synth_lines(self) -> list[str]:
        """Step 2, for the console.

        Returns:
            The console lines.
        """
        out = ["Same-network check on the synthetic children (same level as the rule; balanced share):"]
        for label, name, _, n, same, share, balanced in self.synth_rows():
            out.append(f"  {label} vs {name}: {same} of {n} ({share}%; balanced {balanced}%)")
        return out

    def synth_note(self) -> str:
        """Step 2, for the About sheet.

        Returns:
            The note.
        """
        return ("Same-network check (sheet Same network): the two AIs, and each AI made again in step 1 with the "
                "version the other AI chose, judge the same synthetic children; the same level and the balanced share "
                "are counted as in sheet Summary. If each AI agrees with the rules about as often with the other "
                "version as with its own, the difference between the AIs comes from their training data, not from "
                "their networks.")

    # ---- step 3: the real test children ----
    @staticmethod
    def counted(r: RQ3Result, rows: list[dict]) -> tuple[int, int, int]:
        """The RQ3 result in some test samples of one pair.

        Args:
            r: The result of the pair.
            rows: Its rows of the test samples to count.

        Returns:
            (samples in a different group, yes+, yes-).
        """
        changes = [x[r.key("A", "K")] for x in rows]
        return sum(c != "no" for c in changes), changes.count("yes+"), changes.count("yes-")

    def run_real(self, data: RQ3Data) -> None:
        """Count the RQ3 result for the main pair and the two pairs that share a network.

        Args:
            data: The RQ3 data, with the test samples loaded.
        """
        ours_v, kai_v = self.model.chosen[0], self.kideval_model.chosen[0]
        pairs = [(f"main: each AI with its own version ({ours_v} and {kai_v})", self.model, self.kideval_model)]
        if not self.same_version:
            pairs += [(f"both with version {ours_v}", self.model, self.kai_with_ours),
                      (f"both with version {kai_v}", self.ours_with_kai, self.kideval_model)]
        self.pairs = []
        for name, ours, kai in pairs:
            r = RQ3Result(data, ours, kai)
            r.run()
            self.pairs.append((name, ours, kai, r))

    def real_parts(self, r: RQ3Result) -> list[tuple[str, str, list[dict]]]:
        """The test corpora of one pair, and all test samples together.

        Args:
            r: The result of the pair.

        Returns:
            (test corpus, unit, rows), the last one for all test samples.
        """
        parts = [(c, r.unit(c), r.rows[c]) for c in r.data.corpora]
        return parts + [(r.ALL, "samples", [x for c in r.data.corpora for x in r.rows[c]])]

    def real_rows(self) -> list[tuple]:
        """For each pair, one row per test corpus and one for all test samples: the RQ3 result.

        Returns:
            The rows of the sheet Same network of step 3.
        """
        rows = []
        for name, ours, kai, r in self.pairs:
            for corpus, unit, rs in self.real_parts(r):
                n = len(rs)
                changed, up, down = self.counted(r, rs)
                rows.append((name, ours.chosen[0], kai.chosen[0], corpus, unit, n, changed,
                             round(100 * changed / n, 1) if n else "", up, down,
                             round(float(np.mean([x["A"] for x in rs])), 2) if n else "",
                             round(float(np.mean([x["K"] for x in rs])), 2) if n else ""))
        return rows

    def real_lines(self) -> list[str]:
        """Step 3, for the console.

        Returns:
            The console lines.
        """
        out = ["Same-network check on the real test children (the RQ3 result for each pair):"]
        for name, ours, kai, r in self.pairs:
            every = self.real_parts(r)[-1][2]
            changed, up, down = self.counted(r, every)
            out.append(f"  {name}: {RQ3Data.OUR_AI} {ours.chosen[0]} vs {RQ3Data.KIDEVAL_AI} {kai.chosen[0]}: "
                       f"{r.share(changed, len(every))} of {len(every)} test samples in a different group "
                       f"(yes+ {up}, yes- {down})")
        return out

    def real_note(self) -> str:
        """Step 3, for the About sheet.

        Returns:
            The note.
        """
        if self.same_version:
            return (f"Same-network check: both AIs chose version {self.model.chosen[0]}, so the main result already "
                    "shares a network.")
        return ("Same-network check (sheet Same network): each AI made again in step 1 with the version the other AI "
                f"chose ({RQ3Data.OUR_AI} with {self.kideval_model.chosen[0]}, {RQ3Data.KIDEVAL_AI} with "
                f"{self.model.chosen[0]}). The RQ3 result is counted for the main pair and for the two pairs that "
                "share a network. If the counts are close, the difference between the AIs comes from their training "
                "data, not from their networks.")
