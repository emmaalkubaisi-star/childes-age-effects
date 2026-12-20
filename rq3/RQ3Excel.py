# RQ3Excel.py
"""The two RQ3 Excel files: the AIs (step 1: the norms, the checks of the two AIs, KIDEVAL's norm, the training samples
of both AIs, also month by month, the norms of the same-network check) and the test on real children (step 3: the
result, the samples in each group, the same-network check, every test sample with its three scores, the test corpora),
each with its notes."""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from common.Age import Age
from common.ExcelBook import ExcelBook
from rq3.KidevalDatabase import KidevalDatabase
from rq3.KidevalNorm import KidevalNorm
from rq3.RQ3Data import RQ3Data
from rq3.RQ3Result import RQ3Result

if TYPE_CHECKING:                               # only for the type hints, so this file does not need PyTorch
    from rq3.NormModel import NormModel
    from rq3.SameNetwork import SameNetwork


class RQ3Excel:
    """Builds Results\\RQ3_train_ai.xlsx (save_ai(), step 1) and Results\\RQ3_test_ai_real.xlsx (save_real(),
    step 3)."""

    LARGEST = 4                         # sheet 'Training data by month': how many corpora are named for each month

    def __init__(self, data: RQ3Data, model: NormModel, kideval_model: NormModel, device: str = "",
                 torch_version: str = "", result: RQ3Result | None = None, same: SameNetwork | None = None):
        """Keep what goes into the files.

        Args:
            data: The RQ3 data (the training samples; in step 3 also the test samples).
            model: mlu-replicate-ai.
            kideval_model: kideval-engu-toyplay-ai.
            device: Where this run was made, e.g. the GPU's name.
            torch_version: The PyTorch version.
            result: The RQ3 result, after run() (step 3 only).
            same: The same-network check (steps 1 and 3), after make() (and in step 3 run_real()).
        """
        self.r = result
        self.same = same
        self.data = data
        self.model = model
        self.kideval_model = kideval_model
        self.device = device
        self.torch_version = torch_version

    def save_ai(self, path: Path) -> None:
        """Write the Excel file of step 1: the norms, the checks of both AIs, KIDEVAL's norm, the training samples
        (each sample, and month by month). Gives a PermissionError if it is open in Excel.

        Args:
            path: Where to save the file.
        """
        ours, kai, table = (RQ3Result.SCORES[k] for k in ("A", "K", "B"))
        book = ExcelBook()
        book.add_sheet("Norms", ["Age (months)", "Age (y;mm)", f"{ours} mean", f"{ours} SD", f"{kai} mean",
                                 f"{kai} SD", "Line mean (our data)", "Line SD (our data)", "KIDEVAL band",
                                 f"{table} mean", f"{table} SD"], self.norm_rows())
        check = ["Version", "Hidden layers", "Units", "Training steps", "Single network: NLL (mean)",
                 "NLL (SD)", "MAE (mean)", "MAE (SD)", "Within 1 SD (mean)", "Within 1 SD (SD)",
                 f"Average of {self.model.RUNS}: NLL", "MAE", "Within 1 SD", "Seconds", "Chosen"]
        book.add_sheet(f"{ours} check", check, self.check_rows(self.model))
        book.add_sheet(f"{kai} check", check, self.check_rows(self.kideval_model))
        book.add_sheet("KIDEVAL norm", ["Band", "Mean", "SD", "Database files", "Database",
                                        "Mean from the database file", "SD from the database file",
                                        "Files in the database file"], self.kideval_rows())
        book.add_sheet(f"{ours} data", ["Corpus", "Child", "File", "Age (y;mm)", "Age (months)", "MLU"],
                       self.training_rows(self.data.training))
        book.add_sheet(f"{kai} data", ["Corpus", "Child (from the path)", "File", "Age (y;mm)", "Age (months)",
                                       "MLU"], self.training_rows(self.data.kideval_training))
        book.add_sheet("Training data by month",
                       ["Age (months)", "Age (y;mm)", f"{ours}: samples", f"{ours}: children", f"{ours}: mean MLU",
                        f"{kai}: files", f"{kai}: children", f"{kai}: corpora", f"{kai}: mean MLU",
                        f"{kai}: SD of MLU",
                        f"{kai}: the corpora with the most files (files, children, mean MLU)"],
                       self.month_rows(), max_width=90)
        if self.same:
            book.add_sheet("Same network norms", self.same.norm_header(), self.same.norm_rows())
        book.add_sheet("About", ["Note"], [(t,) for t in self.about_ai()], max_width=130)
        path.parent.mkdir(parents=True, exist_ok=True)
        book.save(path)

    def save_real(self, path: Path) -> None:
        """Write the Excel file of step 3: the result, the samples in each group, the group changes, the same-network
        check, every test sample, the test corpora. Gives a PermissionError if it is open in Excel.

        Args:
            path: Where to save the file.
        """
        ours, kai, table = (RQ3Result.SCORES[k] for k in ("A", "K", "B"))
        book = ExcelBook()
        book.add_sheet("Result", ["Test corpus", "Unit", "Samples", "Comparison", "First norm",
                                  "Second norm", "In a different group", "Share (%)",
                                  "yes+ (the first norm's group higher)", "yes- (the first norm's group lower)",
                                  "Average score, first norm", "Average score, second norm"], self.result_rows())
        groups = [f"{name}: {g}" for name in RQ3Result.SCORES.values() for g in
                  ("very low (below -2)", "low (-2 to -1)", "typical (-1 to +1)", "high (+1 to +2)",
                   "very high (above +2)")]
        book.add_sheet("Groups", ["Test corpus", "Unit", "Samples"] + groups, self.group_rows())
        book.add_sheet("Group changes", ["Test corpus", "Comparison", "Group by the second norm",
                                         "Group by the first norm", "Samples", "Changed"], self.change_rows())
        if self.same:
            book.add_sheet("Same network", ["Comparison", f"{ours} version", f"{kai} version", "Test corpus", "Unit",
                                            "Samples", "In a different group", "Share (%)",
                                            f"yes+ ({ours}'s group higher)", f"yes- ({ours}'s group lower)",
                                            f"Average score, {ours}", f"Average score, {kai}"],
                           self.same.real_rows())
        book.add_sheet("Test samples", ["Test corpus", "Child", "File", "Age (y;mm)", "Age (months)", "MLU",
                                        f"{ours} mean", f"{ours} SD", f"{ours} score", f"{ours} group",
                                        f"{kai} mean", f"{kai} SD", f"{kai} score", f"{kai} group", "KIDEVAL band",
                                        f"{table} mean", f"{table} SD", f"{table} score", f"{table} group",
                                        f"Changed: {ours} vs {kai} (the RQ3 result)", f"Changed: {ours} vs {table}",
                                        f"Changed: {kai} vs {table}"], self.sample_rows())
        book.add_sheet("Test corpora", ["Test corpus", ".cha files", "In KIDEVAL's database", "Samples used",
                                        "Children", "Left out (why: how many)"], self.corpus_rows(), max_width=80)
        book.add_sheet("About", ["Note"], [(t,) for t in self.about_real()], max_width=130)
        path.parent.mkdir(parents=True, exist_ok=True)
        book.save(path)

    def result_rows(self) -> list[tuple]:
        """For every test corpus, one row per comparison (the first is the RQ3 result).

        Returns:
            The rows of the sheet Result.
        """
        rows = []
        for corpus in self.data.corpora:
            rs = self.r.rows[corpus]
            for i, (first, second) in enumerate(self.r.COMPARISONS):
                changed, n = self.r.changed(corpus, first, second)
                moves = self.r.changes(corpus, first, second)
                name1, name2 = self.r.SCORES[first], self.r.SCORES[second]
                label = f"{name1} vs {name2}" + (" (the RQ3 result)" if i == 0 else "")
                rows.append((corpus, self.r.unit(corpus), n, label, name1,
                             name2, changed, round(100 * changed / n, 1) if n else "", moves["yes+"],
                             moves["yes-"], round(float(np.mean([x[first] for x in rs])), 3) if n else "",
                             round(float(np.mean([x[second] for x in rs])), 3) if n else ""))
        return rows

    def group_rows(self) -> list[tuple]:
        """The samples in each group with each norm: one row per test corpus, then all test samples together.

        Returns:
            The rows of the sheet Groups.
        """
        return [tuple([r["corpus"], r["unit"], r["n"]] + [r[score][g] for score in self.r.SCORES
                                                          for g in self.r.GROUPS])
                for r in self.r.group_rows()]

    def change_rows(self) -> list[tuple]:
        """The 5 x 5 table of each test corpus and comparison, one row per cell.

        Returns:
            The rows of the sheet Group changes.
        """
        rows = []
        for corpus in self.data.corpora:
            for first, second in self.r.COMPARISONS:
                table = self.r.table(corpus, first, second)
                name1, name2 = self.r.SCORES[first], self.r.SCORES[second]
                for b in self.r.GROUPS:
                    for a in self.r.GROUPS:
                        rows.append((corpus, f"{name1} vs {name2}", f"{name2}: {b}", f"{name1}: {a}",
                                     table[(b, a)], self.r.change(a, b)))
        return rows

    def sample_rows(self) -> list[tuple]:
        """One row per test sample.

        Returns:
            The rows of the sheet Test samples.
        """
        rows = []
        for corpus in self.data.corpora:
            for x in self.r.rows[corpus]:
                rows.append((corpus, x["child"], x["file"], Age.fmt(x["age"]), round(x["age"], 2), round(x["mlu"], 3),
                             round(x["our mean"], 3), round(x["our SD"], 3), round(x["A"], 3), x["group A"],
                             round(x["KIDEVAL AI mean"], 3), round(x["KIDEVAL AI SD"], 3), round(x["K"], 3),
                             x["group K"], x["band"], x["KIDEVAL mean"], x["KIDEVAL SD"], round(x["B"], 3),
                             x["group B"]) + tuple(x[self.r.key(f, s)] for f, s in self.r.COMPARISONS))
        return rows

    def norm_rows(self) -> list[tuple]:
        """The two AIs, the straight line and KIDEVAL's table, month by month over the training ages.

        Returns:
            The rows of the sheet Norms.
        """
        ages = np.arange(np.floor(min(self.model.ages)), np.floor(max(self.model.ages)) + 1)
        mean, sd = self.model.predict(ages)
        k_mean, k_sd = self.kideval_model.predict(ages)
        line_mean, line_sd = self.model.line(ages)
        rows = []
        for i, age in enumerate(ages):
            band = KidevalNorm.band_of(age)
            k = self.data.norm.bands.get(band)
            rows.append((int(age), Age.fmt(age), round(float(mean[i]), 3), round(float(sd[i]), 3),
                         round(float(k_mean[i]), 3), round(float(k_sd[i]), 3), round(float(line_mean[i]), 3),
                         round(float(line_sd[i]), 3), band, k[0] if k else "", k[1] if k else ""))
        return rows

    @staticmethod
    def check_rows(model: NormModel) -> list[tuple]:
        """One row per version of the network, one for the straight line, and the chosen version after the SD
        calibration.

        Args:
            model: One of the two AIs.

        Returns:
            The rows of the sheet '<AI name> check'.
        """
        rows = []
        for row in model.check:
            name, layers, units, steps = row["version"]
            avg = [round(v, 4) for v in row["average"]]
            if row["single"]:
                single = np.array(row["single"])
                m, s = single.mean(axis=0), single.std(axis=0, ddof=1)
                stats = [round(float(v), 4) for pair in zip(m, s) for v in pair]
            else:
                name, layers, units, steps = "straight line", "", "", ""
                stats = [""] * 6
            chosen = "yes" if model.chosen and row["version"][0] == model.chosen[0] else ""
            rows.append(tuple([name, layers, units, steps] + stats + avg + [row["seconds"], chosen]))
        cal = [round(v, 4) for v in model.calibrated]
        rows.append(tuple([f"{model.chosen[0]}, SD x {model.sd_factor:.3f}", "", "", ""] + [""] * 6
                          + cal + ["", "used"]))
        return rows

    def kideval_rows(self) -> list[tuple]:
        """KIDEVAL's norm per band, as read from its outputs, next to the same norm made from the database file.

        Returns:
            The rows of the sheet KIDEVAL norm.
        """
        mine = self.data.database.band_norms()
        rows = []
        for band, (mean, sd, n) in sorted(self.data.norm.bands.items(), key=lambda kv: KidevalNorm.start(kv[0])):
            m, s, k = mine.get(band, ("", "", 0))
            rows.append((band, mean, sd, n, self.data.norm.database, round(m, 3) if k else "",
                         round(s, 3) if k else "", k))
        return rows

    def corpus_rows(self) -> list[tuple]:
        """Every test corpus: its .cha files, how many of them are already in KIDEVAL's database, the samples used,
        their children, and why samples or files were left out.

        Returns:
            The rows of the sheet Test corpora.
        """
        rows = []
        for name in self.data.corpora:
            n, n_in = self.data.overlap.get(name, (0, 0))
            used = self.data.test[name]
            why = "; ".join(f"{reason}: {k}" for reason, k in sorted(self.data.left_out[name].items())) or "none"
            rows.append((name, n, n_in, len(used), len({s.child for s in used}), why))
        return rows

    def training_rows(self, samples: list) -> list[tuple]:
        """The training samples of one AI.

        Args:
            samples: The training samples.

        Returns:
            The rows of the sheet '<AI name> data'.
        """
        return [(s.corpus, s.child, s.file, Age.fmt(s.age), round(s.age, 2), round(s.measures["MLU"], 3))
                for s in samples]

    def month_rows(self) -> list[tuple]:
        """The training samples of both AIs month by month (whole months as written): how many, from how many
        children, and their mean MLU; for the KIDEVAL AI also the SD and the corpora that give the most files. It
        shows which corpora fill each month of the pooled database, and so what the KIDEVAL AI learns at each age.

        Returns:
            One row per whole month of the training ages.
        """
        def by_month(samples: list) -> dict[int, list]:
            months: dict[int, list] = {}
            for s in samples:
                months.setdefault(KidevalDatabase.month(s.age), []).append(s)
            return months

        def mlu(samples: list) -> list[float]:
            return [s.measures["MLU"] for s in samples]

        def largest(samples: list) -> str:
            corpora: dict[str, list] = {}
            for s in samples:
                corpora.setdefault(s.corpus, []).append(s)
            ranked = sorted(corpora.items(), key=lambda item: (-len(item[1]), item[0]))[:self.LARGEST]
            parts = []
            for corpus, rows in ranked:
                n_children = len({s.child_id for s in rows})
                parts.append(f"{corpus} {len(rows)} ({n_children} {'child' if n_children == 1 else 'children'}, "
                             f"{np.mean(mlu(rows)):.2f})")
            return "; ".join(parts)

        ours, kai = by_month(self.data.training), by_month(self.data.kideval_training)
        rows = []
        for month in sorted(set(ours) | set(kai)):
            a, k = ours.get(month, []), kai.get(month, [])
            rows.append((month, Age.fmt(month), len(a), len({s.child_id for s in a}),
                         round(float(np.mean(mlu(a))), 3) if a else None, len(k), len({s.child_id for s in k}),
                         len({s.corpus for s in k}), round(float(np.mean(mlu(k))), 3) if k else None,
                         round(float(np.std(mlu(k), ddof=1)), 3) if len(k) > 1 else None, largest(k)))
        return rows

    def chosen(self, model: NormModel) -> str:
        """The chosen version of one AI, in words.

        Args:
            model: One of the two AIs.

        Returns:
            e.g. 'version E (1 hidden layer(s) x 4 units, 500 training steps), SD calibrated x 1.058'.
        """
        name, layers, units, steps = model.chosen
        return (f"version {name} ({layers} hidden layer(s) x {units} units, {steps} training steps), SD calibrated x "
                f"{model.sd_factor:.3f}")

    def common_notes(self, step: str) -> list[str]:
        """The first notes of both About sheets.

        Args:
            step: e.g. 'Step 1 (main-rq3-train-ai.py): the two AIs.'

        Returns:
            The notes.
        """
        ours, kai, table = (RQ3Result.SCORES[x] for x in ("A", "K", "B"))
        return [
            f"RQ3, run on {datetime.date.today():%d %b %Y}. {step} The method is explained in "
            "RQ3_methods_and_plots.docx.",
            "RQ3 asks whether pooling corpora that do not agree makes an AI learn the differences between the corpora "
            "instead of child development. The same AI is trained twice, with the same recipe: on corpora that "
            f"replicate ({ours}) and on KIDEVAL's database, which pools corpora without checking that they agree "
            f"({kai}). Only the training data differ. Both judge the same children; KIDEVAL's own table ({table}) "
            "is shown next to them. The three steps: 1. main-rq3-train-ai.py (the AIs, Results\\RQ3_train_ai.xlsx); "
            "2. main-rq3-test-ai-synth.py (synthetic children, Results\\RQ3_test_ai_synth.xlsx); 3. "
            "main-rq3-test-ai-real.py (real test children, Results\\RQ3_test_ai_real.xlsx). main-rq3.py runs all "
            "three.",
            "Children and files are shown as codes (C01, F001, ...; each corpus has its own), not as names: "
            "TalkBank's Code of Ethics asks for pseudonyms in publication. The key from the codes to the children "
            "and files is Private\\child_codes.xlsx; never share it. A child keeps the same code in every program.",
        ]

    def about_ai(self) -> list[str]:
        """The notes of the About sheet of step 1.

        Returns:
            One note per row.
        """
        m, k = self.model, self.kideval_model
        ours, kai = RQ3Result.SCORES["A"], RQ3Result.SCORES["K"]
        pair = self.data.pair
        db = self.data.database
        corpora = len({s.corpus for s in self.data.kideval_training})

        def saved(model: NormModel, file: str) -> str:
            return f"Results\\{file}" + (" (read from there in this run, not trained again)" if model.loaded else "")

        return self.common_notes("Step 1 (main-rq3-train-ai.py): the two AIs.") + [
            f"{ours}'s training samples: pair {self.data.PAIR} ({' and '.join(pair.corpora)}), the pair whose MLU "
            f"replicated in RQ2, at the ages the two share ({pair.range_text}); the same samples as RQ2. Each sample "
            f"counts once, as each file does in KIDEVAL's database. Sheet {ours} data.",
            f"{kai}'s training samples: the records of KIDEVAL's database (KidEval\\database\\{db.path.name}, "
            f"a copy of the file in CLAN's lib\\kideval folder; '{db.header}') at the same whole months: "
            f"{len(self.data.kideval_training)} files from {corpora} corpora. MLU in morphemes = morphemes / MLU "
            "utterances, the 2nd and 4th numbers of a record. The program checks that the file gives exactly the "
            "norms KIDEVAL prints (sheet KIDEVAL norm). The database has no child names, so for the "
            "leave-one-child-out check the child of a file is found from its path (KidevalDatabase.child_key()). "
            f"Sheet {kai} data.",
            "Sheet Norms: the two AIs (expected MLU and SD), the straight line of our data and KIDEVAL's table, "
            "month by month over the training ages.",
            "Sheet Training data by month: the training samples of both AIs in each whole month as written (how many, "
            f"from how many children, their mean MLU; for {kai} also the SD and the {self.LARGEST} corpora with the "
            "most files, each with its files, children and mean MLU). It shows which corpora fill each month of the "
            f"pooled database, and so what {kai} learns at each age. The children of the database are those found "
            "from the paths.",
            f"The recipe of both AIs: {len(m.VERSIONS)} versions of the network are checked by leaving one child out "
            f"at a time (all of the child's samples together) with {m.RUNS} random starts each. NLL = the Gaussian "
            "negative log-likelihood per left-out sample (lower is better; it judges the mean and the SD together); "
            "MAE = the average distance between MLU and the expected MLU, in morphemes; within 1 SD = the share of "
            "left-out samples within 1 SD (about 0.68 if the SD is right). The version with the lowest NLL of the "
            f"average of {m.RUNS} is chosen and trained {m.RUNS} times on all training samples. The single-network "
            f"SDs are over the {m.RUNS} random starts (n - 1). Sheets {ours} check and {kai} check.",
            "SD calibration (the same for both AIs): the SD factor makes the chosen version's SD fit the left-out "
            "children (factor^2 = the average of ((MLU - mean) / SD)^2 over the left-out samples). The last row of "
            "each check sheet is the check after it. The chosen version's check is a little optimistic, because it "
            "was chosen and calibrated on the same check; the synthetic and the real test children are the real test.",
            f"{ours}: {self.chosen(m)}; trained on {m.trained_on}; saved in {saved(m, 'RQ3_model.pt')}. {kai}: "
            f"{self.chosen(k)}; trained on {k.trained_on}; saved in {saved(k, 'RQ3_model_kideval.pt')}. An AI is "
            "trained again only when its file is not there or was made from other training samples, settings or "
            "model code (training again would give the same AI); delete the two files to train both again.",
            "The straight regression line of MLU on age in our training data, with the SD of the samples around it, is "
            f"a second check of {ours} (sheet Norms).",
            f"Settings: Adam, learning rate {m.LEARNING_RATE}, full batch; random starts from seed {m.SEED}. This run "
            f"on {self.device}, PyTorch {self.torch_version}.",
        ] + ([self.same.own_note()] if self.same else [])

    def about_real(self) -> list[str]:
        """The notes of the About sheet of step 3.

        Returns:
            One note per row.
        """
        ours, kai, table = (RQ3Result.SCORES[x] for x in ("A", "K", "B"))
        pair = self.data.pair
        training_ages = [s.age for s in self.data.training]
        test_ages = [x["age"] for rows in self.r.rows.values() for x in rows]
        older = sum(1 for a in test_ages if a > max(training_ages))
        younger = sum(1 for a in test_ages if a < min(training_ages))
        outside = f"outside the training ages ({pair.range_text})"
        left_out = ", ".join(f"{c} {self.data.left_out[c][outside]}" for c in self.data.corpora)
        seen = ", ".join(f"{c} {self.data.left_out[c][self.data.IN_DATABASE]}" for c in self.data.corpora)
        corpora = ", ".join(self.data.corpora) or "none"
        m, k = self.model, self.kideval_model
        return self.common_notes("Step 3 (main-rq3-test-ai-real.py): the test on real children.") + [
            f"Test corpora: the folders in TestData\\{self.data.TYPICAL} (typically developing children: {corpora}); "
            "test_data.docx says what each one is. "
            "init\\Init_TestCorporaCheck.py checks them first and moves every file RQ3 cannot use to "
            "TestData\\excluded (could not be read, machine transcripts, no target child or two, no age, outside "
            "the training ages, fewer than 50 usable utterances, tagged in another run or with no tagging comment, "
            "already in KIDEVAL's database). This step applies again the rules of RQ1 (Corpus.samples()) and the "
            f"training ages, and leaves out a test file that is already in KIDEVAL's database, because {kai} has "
            f"seen it (left out: {seen}); it does not check the tagging run itself, so run Init_TestCorporaCheck "
            "first. A sample is a session where a child has several files, a child where each child has one. Sheet "
            "Test corpora.",
            f"The two AIs were trained in step 1 and read from Results\\RQ3_model.pt ({ours}: {self.chosen(m)}) and "
            f"Results\\RQ3_model_kideval.pt ({kai}: {self.chosen(k)}). Their checks are in "
            "Results\\RQ3_train_ai.xlsx.",
            "MLU: our own count from %mor for every test sample (MluMorphemes), so only the norm differs between the "
            "scores.",
            f"{ours} score = (MLU - {ours}'s expected MLU at the sample's age) / {ours}'s SD at that age. {kai} "
            "score = the same with that AI. Each AI is the average of its networks (small neural networks: age -> "
            "expected MLU and SD), each trained on all its training samples, with the SD calibrated on the left-out "
            "children.",
            f"{table} score = (MLU - KIDEVAL's database mean) / KIDEVAL's database SD, for the 6-month band of the "
            "age as written (1;11.20 is in 1;6-1;11). Read from KIDEVAL outputs made with the database comparison "
            f"(database {self.data.norm.database}).",
            "Groups: below -2 = very low, -2 to -1 = low, -1 to +1 = typical, +1 to +2 = high, above +2 = very high "
            "(the 1 and 2 SD lines; CLAN's EVAL marks 1 SD or more with '*' and 2 SD or more with '**'), for every "
            "score. "
            f"Comparisons: {ours} vs {kai} is the RQ3 result (the same AI, replicated against pooled data); {ours} "
            f"vs {table} and {kai} vs {table} compare each AI with KIDEVAL's table ({kai} vs {table}: the same data, "
            "another method). Changed: yes+ = a higher group with the first norm than with the second (e.g. the "
            "second says low, the first typical); yes- = a lower group; no = the same group. Sheets Result and Group "
            "changes.",
            "Groups: with each norm, how many samples are in each of the five groups; for each norm they add up to "
            f"the samples. Given for each test corpus and for all test samples together ('{self.r.ALL}'; a corpus "
            "with many sessions counts more there). Sheet Groups.",
        ] + ([self.same.real_note()] if self.same else []) + [
            f"Ages: only test samples inside the training ages are used ({pair.range_text}, in whole months as "
            f"written: 3;00.25 is kept, 3;01.00 is not), because both AIs are learned only there. Left out as "
            f"outside: {left_out}. Of the test samples used, {older} are older than the oldest training sample of "
            f"{ours} ({max(training_ages):.2f} months) and {younger} younger than the youngest "
            f"({min(training_ages):.2f} months), inside the same whole months; they are scored with the norms at "
            "their age.",
        ]
