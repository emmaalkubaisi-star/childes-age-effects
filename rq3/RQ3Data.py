# RQ3Data.py
"""The RQ3 data: the training samples of our AI (Manchester and Champaign at their shared ages), the training samples
of the KIDEVAL AI (KIDEVAL's database at the same ages) and the test samples (the test corpora in TestData\\Typical),
with score B for every test sample."""
from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

from common.Age import Age
from common.Corpus import Corpus
from common.CorpusPair import CorpusPair
from common.Measures import MluMorphemes
from common.Sample import Sample
from rq3.KidevalDatabase import KidevalDatabase
from rq3.KidevalNorm import KidevalNorm


class RQ3Data:
    """The samples RQ3 uses, all with our MLU (counted from %mor, as in RQ1 and RQ2).

    Training of our AI: the pair whose MLU replicated in RQ2 (pair C, Manchester and Champaign), at the ages the two
    share, with the same samples as RQ2 (CorpusPair). Each sample counts once.
    Training of the KIDEVAL AI: the records of KIDEVAL's database (KidevalDatabase) at the same whole months, after a
    check that the database gives KIDEVAL's printed norms.
    Test: the test corpora in TestData, with the same rules as RQ1 for which samples are used (Corpus.samples():
    no machine transcripts, a target child, a known age, at least 50 usable utterances), and only the ages inside
    the training ages, in whole months as written (training 1;09-3;00: 3;00.25 is kept, 3;01.00 is not). A test
    sample whose file is already in KIDEVAL's database is left out: the KIDEVAL AI has seen it.
    The test corpora are the folders inside TestData\\Typical (typically developing children), as
    Corpus.test_folders() finds them; TestData\\excluded and any other folder in TestData are not read. The name of a
    test corpus is its folder name.
    """

    # the names of the two AIs and of KIDEVAL's own table, in every output
    OUR_AI = "mlu-replicate-ai"                 # trained on the corpora whose MLU replicates (score A)
    KIDEVAL_AI = "kideval-engu-toyplay-ai"      # the same AI trained on KIDEVAL's database (score K)
    KIDEVAL_TABLE = "kideval-table"             # KIDEVAL's band mean and SD (score B)
    PAIR = "C"                                  # the pair whose MLU replicated in RQ2 (6-month band test)
    TYPICAL = "Typical"                         # the folder in TestData with the test corpora (Corpus.TEST_GROUPS)
    KIDEVAL_OUTPUTS = ("test 1", "test 2")      # folders in KidEval with KIDEVAL's outputs (its four band norms)
    IN_DATABASE = "in KIDEVAL's database"       # why a test sample is left out when the KIDEVAL AI has seen it

    def __init__(self, base: Path, norm: KidevalNorm):
        """Set the folders and KIDEVAL's norm.

        Args:
            base: The project folder (with TrainingData and TestData in it).
            norm: KIDEVAL's norm, for score B.
        """
        self.base = base
        self.norm = norm
        self.mlu = MluMorphemes()
        self.pair: CorpusPair | None = None
        self.training: list[Sample] = []                  # the training samples of our AI, both corpora
        self.database: KidevalDatabase | None = None      # KIDEVAL's database
        self.database_check: list[str] = []               # the check that it gives KIDEVAL's printed norms
        self.kideval_training: list[Sample] = []          # the training samples of the KIDEVAL AI
        self.folders: dict[str, Path] = {}                # test corpus -> its folder
        self.corpora: list[str] = []                      # every test corpus, in the order shown
        self.other_folders: list[str] = []                # folders in TestData that are not a group (not read)
        self.overlap: dict[str, tuple[int, int]] = {}     # test corpus -> (.cha files, of them in KIDEVAL's database)
        self.test: dict[str, list[Sample]] = {}           # test corpus -> its used samples
        self.left_out: dict[str, Counter] = {}            # test corpus -> why samples or files were left out -> count
        self.score_b: dict[tuple[str, str], float] = {}   # (corpus, file) -> score B
        self.no_band: list[Sample] = []                   # test samples whose KIDEVAL band was not read

    def load(self) -> None:
        """Read the training corpora, KIDEVAL's database and the test corpora, and give every test sample its
        score B."""
        self.load_training()
        self.load_database()
        self.load_tests()

    def load_database(self) -> None:
        """Read KIDEVAL's database, check it against KIDEVAL's outputs and keep its records at the training ages."""
        self.database = KidevalDatabase(self.base / KidevalDatabase.FILE)
        self.database_check = self.database.check(self.norm)
        self.kideval_training = self.database.samples(*self.training_months())

    def load_tests(self) -> None:
        """Find the test corpora (the folders inside TestData\\Typical), count their files that are already in
        KIDEVAL's database, and read each one (load_test()).

        Raises:
            FileNotFoundError: If TestData or a test corpus is not there.
            ValueError: If a test file has two target children used, or a test sample's KIDEVAL band was not read.
        """
        root = self.base / "TestData"
        if not root.is_dir():
            raise FileNotFoundError(f"TestData not found: {root}")
        folders, self.other_folders = Corpus.test_folders(root)
        self.folders = {f.name: f for f in folders}
        self.corpora = [f.name for f in folders]
        if not self.corpora:
            raise FileNotFoundError(f"No test corpus found: put each test corpus in a folder inside "
                                    f"{root / self.TYPICAL}.")
        self.overlap = self.database.overlap(folders)
        for name in self.corpora:
            self.load_test(name)
        if self.no_band:                   # every test sample needs KIDEVAL's norm for its band
            bands = sorted({KidevalNorm.band_of(s.age) for s in self.no_band}, key=KidevalNorm.start)
            raise ValueError(f"No KIDEVAL norm for the band of {len(self.no_band)} test sample(s), band(s) "
                             f"{', '.join(bands)}. Run KIDEVAL with the database comparison for that band and put "
                             f"the output in KidEval\\test 1 or KidEval\\test 2.")

    def load_training(self) -> None:
        """Read the two corpora of the pair and keep their samples at the shared ages."""
        _, first, second, _ = next(p for p in CorpusPair.PAIRS if p[0] == self.PAIR)
        samples = {}
        for name in (first, second):
            folder = self.base / "TrainingData" / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Training corpus not found: {folder}")
            samples[name], _ = Corpus(folder).samples([self.mlu])
        self.pair = next(p for p in CorpusPair.all(samples) if p.name == self.PAIR)
        self.training = [s for c in self.pair.corpora for s in self.pair.used(c)
                         if s.measures.get(self.mlu.name) is not None]

    def training_months(self) -> tuple[int, int]:
        """The training ages in whole months as written: the youngest training sample's month to the oldest's.

        Returns:
            (first month, last month), e.g. (21, 36) for 1;09-3;00.
        """
        ages = [s.age for s in self.training]
        return math.floor(min(ages) + 1e-9), math.floor(max(ages) + 1e-9)   # 1e-9: 21 months stored as 20.999...

    def load_test(self, name: str) -> None:
        """Read one test corpus, keep its used samples inside the training ages and give each one its score B.

        Args:
            name: The test corpus (its folder name).
        """
        folder = self.folders[name]
        if not folder.is_dir():
            raise FileNotFoundError(f"Test corpus not found: {folder}")
        samples, problems = Corpus(folder).samples([self.mlu])
        why = Counter(s.excluded for s in samples if s.excluded)
        why.update(text for _, _, text in problems if text.startswith(("excluded:", "no target child", "could not")))
        used = [s for s in samples if not s.excluded and s.measures.get(self.mlu.name) is not None]
        first, last = self.training_months()
        inside = [s for s in used if first <= math.floor(s.age + 1e-9) <= last]
        if len(inside) < len(used):        # our norm is learned only at the training ages
            why[f"outside the training ages ({self.pair.range_text})"] += len(used) - len(inside)
        used = inside
        seen = [s for s in used if self.database.contains(folder / s.file)]
        if seen:                           # the KIDEVAL AI was trained on these files
            why[self.IN_DATABASE] += len(seen)
            seen_ids = {id(s) for s in seen}
            used = [s for s in used if id(s) not in seen_ids]
        files = Counter(s.file for s in used)
        twice = [f for f, n in files.items() if n > 1]
        if twice:                          # score B and the results are kept per file: one sample per file only
            raise ValueError(f"Test corpus {name}: {len(twice)} file(s) with more than one target child. RQ3 "
                             "expects one target child per test file: run init\\Init_TestCorporaCheck.py, which "
                             "moves such files to TestData\\excluded (its sheet Moved out lists them, as codes).")
        missing_mlu = sum(1 for s in samples if not s.excluded and s.measures.get(self.mlu.name) is None)
        if missing_mlu:
            why["no MLU"] += missing_mlu
        self.test[name] = used
        self.left_out[name] = why
        for s in used:
            b = self.norm.score(s.measures[self.mlu.name], s.age)
            if b is None:
                self.no_band.append(s)
            else:
                self.score_b[(s.corpus, s.file)] = b

    def training_lines(self) -> list[str]:
        """The training samples of both AIs and the check of KIDEVAL's database, for the console.

        Returns:
            The console lines.
        """
        out = [f"Training of {self.OUR_AI} (pair {self.PAIR}, shared ages {self.pair.range_text}):"]
        for c in self.pair.corpora:
            used = [s for s in self.training if s.corpus == c]
            out.append(f"  {c:<11} samples {len(used):>4}, children {len({s.child for s in used}):>3}")
        out += self.database.lines(self.kideval_training, self.KIDEVAL_AI)
        out.append("  the check that it is KIDEVAL's database:")
        out += ["  " + line for line in self.database_check]
        return out

    def test_lines(self) -> list[str]:
        """The test corpora as read, to check before the test samples are scored.

        Returns:
            The console lines: for each test corpus its files in KIDEVAL's database, its samples, children, ages, the
            samples left out and why, and how many samples fall in each group by score B.
        """
        out = ["Test corpora: .cha files already in KIDEVAL's database (a test sample must not be one of them):"]
        out += [f"  {name}: {self.overlap[name][1]} of {self.overlap[name][0]} files" for name in self.corpora
                if name in self.overlap]
        if self.other_folders:
            out.append(f"Folders in TestData that are not read: {', '.join(self.other_folders)}")
        oldest = max(s.age for s in self.training)
        youngest = min(s.age for s in self.training)
        for name in self.corpora:
            used = self.test[name]
            out.append(f"Test corpus {name}: samples {len(used)}, children {len({s.child for s in used})}")
            if used:
                ages = [s.age for s in used]
                older = sum(1 for a in ages if a > oldest)
                younger = sum(1 for a in ages if a < youngest)
                out.append(f"  ages {Age.fmt(min(ages))}–{Age.fmt(max(ages))}; older than the oldest training "
                           f"sample ({oldest:.2f} months): {older}; younger than the youngest ({youngest:.2f}): "
                           f"{younger}")
                bands = Counter(KidevalNorm.band_of(s.age) for s in used)
                out.append("  KIDEVAL bands: " + ", ".join(f"{b} {n}" for b, n in
                                                           sorted(bands.items(), key=lambda kv: KidevalNorm.start(kv[0]))))
                groups = Counter(KidevalNorm.group(self.score_b[(s.corpus, s.file)]) for s in used
                                 if (s.corpus, s.file) in self.score_b)
                out.append("  score B groups: " + ", ".join(f"{g} {groups[g]}" for g in KidevalNorm.GROUPS))
            for reason, n in sorted(self.left_out[name].items()):
                out.append(f"  left out: {reason}: {n}")
        return out
