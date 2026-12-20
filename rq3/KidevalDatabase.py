# KidevalDatabase.py
"""KIDEVAL's database: one record per transcript, with the child's age and MLU. It is used to train the same AI as
ours on KIDEVAL's pooled data (the KIDEVAL AI), and to find test files that are already inside it."""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

from common.Age import Age
from common.Sample import Sample
from rq3.KidevalNorm import KidevalNorm


class KidevalDatabase:
    """KIDEVAL's English toy-play database, the 'engu toyplay TD' database named in the KIDEVAL outputs. The file
    engu_toyplay_db.cut is copied from CLAN's lib\\kideval folder to KidEval\\database (the original stays where KIDEVAL
    needs it).

    The file: a first line with the version, the minimum number of utterances and the date
    (e.g. 'V8 50 2025-07-01, 04:28'), then one record per transcript:
        =Eng-NA/Brown/Adam/020304.cha       the transcript's path in CHILDES
        +eng|Brown|CHI|2;03.04|male|...      the child's @ID line
        81 92 55 53 ...                      the numbers KIDEVAL keeps for the transcript
        -
    MLU in morphemes = the 2nd number / the 4th (morphemes / MLU utterances). check() tests on every run that the
    records of each 6-month band (by the @ID age in whole months, whatever the group field says) give exactly the
    mean, SD and number of files that KIDEVAL prints.

    The database has no child names. For the leave-one-child-out check of the KIDEVAL AI, the child of a record is
    found from its path (child_key()); where the path does not tell children apart, they are kept together.
    """

    FILE = Path("KidEval") / "database" / "engu_toyplay_db.cut"
    MORPHEMES, MLU_UTTERANCES = 1, 3          # the positions of the two numbers in a record's number line
    DATE_NAME = re.compile(r"\d{6}[a-z]?")    # a file named by the child's age, e.g. 020304.cha or 020514a.cha

    def __init__(self, path: Path):
        """Read the database file.

        Args:
            path: The copy of engu_toyplay_db.cut.

        Raises:
            FileNotFoundError: If the file is not there.
            ValueError: If a record cannot be read.
        """
        if not path.is_file():
            raise FileNotFoundError(f"KIDEVAL's database not found: {path}. Copy engu_toyplay_db.cut from "
                                    f"C:\\TalkBank\\CLAN\\lib\\kideval to this place (copy it, do not move it).")
        self.path = path
        self.header = ""
        self.records: list[dict] = []          # one per transcript: file, corpus, id (the @ID fields), age, mlu
        self.no_mlu = 0                         # records with no MLU utterances (no MLU can be made)
        self.no_age = 0                         # records whose @ID age cannot be read
        self.read()
        self.index = {}                         # (file name, @ID corpus field), small letters -> (age, sex) of records
        for r in self.records:
            sex = r["id"][4].lower() if len(r["id"]) > 4 else ""
            key = (r["file"].rsplit("/", 1)[-1].lower(), r["id"][1].lower())
            self.index.setdefault(key, []).append((r["age"], sex))

    def read(self) -> None:
        """Read the records of the file.

        Raises:
            ValueError: If a record has no @ID line or too few numbers.
        """
        current = None
        with open(self.path, encoding="utf-8", errors="replace") as f:
            self.header = f.readline().strip()
            for number, line in enumerate(f, start=2):
                line = line.rstrip("\n")
                if line.startswith("="):
                    current = {"file": line[1:].strip(), "numbers": None, "id": None}
                elif line.startswith("+") and current is not None:
                    current["id"] = [x.strip() for x in line[1:].split("|")]
                elif line.startswith("-") and current is not None:
                    self.add(current, number)
                    current = None
                elif current is not None and line.strip() and current["numbers"] is None:
                    current["numbers"] = [float(x) for x in line.split()]

    def add(self, record: dict, line: int) -> None:
        """Keep one record: its corpus, age and MLU.

        Args:
            record: The record as read: file, id (the @ID fields) and numbers.
            line: The line where the record ends, for the error message.

        Raises:
            ValueError: If the record has no @ID line or too few numbers.
        """
        numbers, fields = record["numbers"], record["id"]
        if not fields or len(fields) < 4 or not numbers or len(numbers) <= self.MLU_UTTERANCES:
            # the line only, not the record's path: a path can name the child (the message goes into the log)
            raise ValueError(f"{self.path.name}, line {line}: a record that cannot be read")
        age = Age.months(fields[3])
        if age is None:
            self.no_age += 1
            return
        if numbers[self.MLU_UTTERANCES] <= 0:
            self.no_mlu += 1
            return
        self.records.append({"file": record["file"], "corpus": "/".join(record["file"].split("/")[:2]),
                             "id": fields, "age": age,
                             "mlu": numbers[self.MORPHEMES] / numbers[self.MLU_UTTERANCES],
                             "utterances": int(numbers[self.MLU_UTTERANCES])})

    @staticmethod
    def month(age: float) -> int:
        """An age in whole months as written (1;11.20 is month 23).

        Args:
            age: The age in months.

        Returns:
            The whole month.
        """
        return math.floor(age + 1e-9)               # 1e-9: 24 months stored as 23.999... stays 24

    def band_norms(self) -> dict[str, tuple[float, float, int]]:
        """KIDEVAL's band norms made from this file: mean, SD and number of records per 6-month band.

        Returns:
            Band, e.g. '2;0-2;5' -> (mean, SD, number of records).
        """
        values: dict[str, list[float]] = {}
        for r in self.records:
            values.setdefault(KidevalNorm.band_of(r["age"]), []).append(r["mlu"])
        out = {}
        for band, v in values.items():
            mean = sum(v) / len(v)
            sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
            out[band] = (mean, sd, len(v))
        return out

    def check(self, norm: KidevalNorm) -> list[str]:
        """Check that this file is the database of the KIDEVAL outputs: every band KIDEVAL printed must come out with
        the same number of files, and the same mean and SD to 3 decimals.

        Args:
            norm: KIDEVAL's norm as read from its outputs.

        Returns:
            One line per band, for the console.

        Raises:
            ValueError: If a band does not come out the same.
        """
        mine = self.band_norms()
        out = []
        for band, (mean, sd, n) in sorted(norm.bands.items(), key=lambda kv: KidevalNorm.start(kv[0])):
            m, s, k = mine.get(band, (math.nan, math.nan, 0))
            if k != n or round(m, 3) != round(mean, 3) or round(s, 3) != round(sd, 3):
                raise ValueError(f"{self.path.name} does not give KIDEVAL's norm for {band}: {k} files, mean {m:.3f}, "
                                 f"SD {s:.3f}; KIDEVAL's output says {n} files, mean {mean:.3f}, SD {sd:.3f}. Is it "
                                 f"the database KIDEVAL used ({norm.database})?")
            out.append(f"  {band}: {k} files, mean {m:.3f}, SD {s:.3f}: the same as KIDEVAL's output")
        return out

    @classmethod
    def child_key(cls, path: str) -> str:
        """The child of a record, from its path (the database has no names). Inside a corpus:
        - files named by the child's age (Brown/Adam/020304.cha): the first folder below the corpus (Adam), or the
          corpus's name when the files are directly in it (Kuczaj/020424.cha -> Kuczaj; all its files are one group);
        - Conti: the name after the 6-letter beginning (fatconjanet and motconjanet -> janet);
        - Feldman: the name without its last two digits, which are the age (nchi0127 -> nchi01);
        - Morisset: the number before m or f and the age (702m30 -> 702);
        - Tardif: the file name (e01, e03 are different children);
        - other files: the file name without an age or session number at the end (keith28 -> keith,
          06BB_18 -> 06BB, andy2 -> andy, aik36 -> aik; Valian 01a -> 01), so a child recorded at several ages, in
          different folders, is one child (NewEngland 20/01.cha and 32/01.cha -> 01).

        Args:
            path: The record's path, e.g. 'Eng-NA/Brown/Adam/020304.cha'.

        Returns:
            The child, e.g. 'Adam'.
        """
        parts = path.split("/")
        corpus, stem, folders = "/".join(parts[:2]), parts[-1].rsplit(".", 1)[0], parts[2:-1]
        if cls.DATE_NAME.fullmatch(stem):
            return folders[0] if folders else corpus.split("/")[-1]
        if corpus.endswith("/Conti"):
            return stem[6:]
        if corpus.endswith("/Feldman"):
            return stem[:-2]
        if corpus.endswith("/Morisset"):
            return re.sub(r"[mf]\d+$", "", stem)
        if corpus.endswith("/Tardif") or not re.search(r"[a-z]", stem, re.I):
            return stem
        shorter = re.sub(r"[_-]?\d{1,2}[a-z]?$", "", stem)
        return shorter if shorter else re.sub(r"[a-z]$", "", stem)

    def samples(self, first: int, last: int) -> list[Sample]:
        """The records inside some whole months, as samples to train the KIDEVAL AI.

        Args:
            first: The first month, e.g. 21 (1;09).
            last: The last month, e.g. 36 (3;00, so 3;00.30 is kept).

        Returns:
            One sample per record: corpus (e.g. Eng-NA/Brown), child (child_key()), file, age, MLU utterances and
            the measure 'MLU'.
        """
        return [Sample(r["corpus"], self.child_key(r["file"]), r["file"], r["age"], r["utterances"],
                       measures={"MLU": r["mlu"]})
                for r in self.records if first <= self.month(r["age"]) <= last]

    @staticmethod
    def header_id(path: Path) -> tuple[str, float | None, str] | None:
        """The corpus field, the age and the sex of the first target child's @ID line, read from the file's header
        only.

        Args:
            path: A .cha file.

        Returns:
            (corpus field, age in months or None, sex in small letters or ''), or None if the header has no target
            child.
        """
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("*"):                # the first utterance: the header is over
                    break
                if line.startswith("@ID:"):
                    fields = [x.strip() for x in line[4:].split("|")]
                    if len(fields) >= 8 and "Target_Child" in fields[7]:
                        return fields[1], Age.months(fields[3]), fields[4].lower()
        return None

    def contains(self, path: Path) -> bool:
        """Whether a .cha file is already in the database: a record with the same file name, the same corpus in its
        @ID line, the same age (within half a month) and the same sex (when both give one). The sex keeps apart two
        children of one corpus whose files have the same name and age (e.g. 020002a.cha of two children).

        Args:
            path: A .cha file.

        Returns:
            True if the file is in the database.
        """
        found = self.header_id(path)
        if found is None:
            return False
        corpus, age, sex = found
        for a, s in self.index.get((path.name.lower(), corpus.lower()), []):
            if (age is None or abs(a - age) < 0.5) and (not sex or not s or sex == s):
                return True
        return False

    def overlap(self, folders: list[Path]) -> dict[str, tuple[int, int]]:
        """How many .cha files of each test corpus are already in the database.

        Args:
            folders: The test corpus folders (Corpus.test_folders()).

        Returns:
            Test corpus (its folder name) -> (.cha files, of them in the database).
        """
        out = {}
        for folder in folders:
            files = sorted(folder.rglob("*.cha"))
            out[folder.name] = (len(files), sum(1 for f in files if self.contains(f)))
        return out

    def lines(self, training: list[Sample], name: str) -> list[str]:
        """The database and the training samples of the AI trained on it, for the console.

        Args:
            training: The samples the AI is trained on (samples()).
            name: The AI's name.

        Returns:
            The console lines.
        """
        corpora = Counter(s.corpus for s in training)
        return [f"KIDEVAL's database ({self.path.name}, '{self.header}'): {len(self.records)} records with an age and "
                f"an MLU ({self.no_age} without an age, {self.no_mlu} without MLU utterances left out)",
                f"  {name}'s training samples (the records at the training ages): {len(training)} files, "
                f"{len({s.child_id for s in training})} children (as grouped from the paths), {len(corpora)} corpora"]
