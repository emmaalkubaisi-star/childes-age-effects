# Init_TestCorporaCheck.py
"""Is anything wrong with the test corpora, and what can RQ3 use from them? The check of Init_CorporaCheck, run on
every test corpus in TestData with all its files, plus one sheet on what RQ3 can use from each corpus. Then every file
RQ3 cannot use is moved to TestData\\excluded, so that the test folders hold only the files RQ3 uses.

Run on your own computer; saves Results\\test_corpora_check.xlsx: python init\\Init_TestCorporaCheck.py
main-init.py runs it after the three Init programs that check the training data (and skips it when there is no
TestData folder).

The test corpora are the folders inside the group folder of TestData (Corpus.test_folders()), e.g.
TestData\\Typical\\Belfast. Every corpus is checked with all its .cha files: the
rules of the training corpora on which files are used do not apply here. The sheets are those of corpora_check.xlsx
(Init_CorporaCheck.CorpusCheck), with one row per test corpus, plus two first sheets:
  RQ3 use     per test corpus: the files tagged in the same run as the training corpora, in another run, or with no
              tagging comment; the machine transcripts (ASR); the files already in KIDEVAL's database; the samples RQ3
              can use (a target child with a known age inside the training ages and at least 50 usable utterances,
              in a file tagged in the training run, not in KIDEVAL's database and with one target child); and the
              files moved out.
  Moved out   every file RQ3 cannot use, with the reason (REASONS: the first one that applies). After the Excel file is
              saved, these files are moved to TestData\\excluded\\<group>\\<corpus>, in the same sub-folders, and the
              folders they leave empty are removed. A file is never written over: if a file of that name is already
              in TestData\\excluded, it stays where it is and the console says so. The next run moves nothing.
"""
from __future__ import annotations

import math
import shutil
import sys
from collections import Counter
from pathlib import Path

# The project folder = the folder above init\ (this file is in init\)
# Another folder can be given when running: python init\Init_TestCorporaCheck.py D:\some\other\folder
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))        # so that common\, rq3\ and tools\ are found when this file is run on its own

from common.Age import Age  # noqa: E402  (after the line above)
from common.ChildCodes import ChildCodes  # noqa: E402  (after the line above)
from common.Corpus import Corpus  # noqa: E402  (after the line above)
from common.ExcelBook import ExcelBook  # noqa: E402  (after the line above)
from init.Init_CorporaCheck import CorpusCheck  # noqa: E402  (after the line above)
from rq3.KidevalDatabase import KidevalDatabase  # noqa: E402  (after the line above)


class TestCorpusCheck(CorpusCheck):
    """The check of one test corpus: everything CorpusCheck counts, what RQ3 can use (rq3 row) and the files RQ3
    cannot use (moves), which move() puts in TestData\\excluded."""

    # the training ages of RQ3 in whole months as written: pair C's shared ages, 1;09-3;00 (RQ3Data.training_months())
    FIRST_MONTH, LAST_MONTH = 21, 36
    # the newest tagging tool of the training corpora (ChatFile.tagging_tool() gives it without the run date)
    TRAINING_TOOL = "batchalign3 8e6fa18 | morphosyntax: stanza:1.12.2:noretok:native-mwt9"

    # why a file is moved out: the first reason that applies, in this order
    UNREADABLE = "could not be read"
    ASR = "machine transcript (ASR)"
    NO_CHILD = "no target child"
    MANY_CHILDREN = "more than one target child"
    NO_AGE = "no age"
    OUTSIDE = "outside the training ages (1;09-3;00)"
    SHORT = f"fewer than {Corpus.MIN_UTTERANCES} usable utterances"
    OTHER_RUN = "tagged in another run"
    NO_TOOL = "no tagging comment"
    IN_DATABASE = "in KIDEVAL's database"
    REASONS = (UNREADABLE, ASR, NO_CHILD, MANY_CHILDREN, NO_AGE, OUTSIDE, SHORT, OTHER_RUN, NO_TOOL, IN_DATABASE)

    RQ3_HEADER = ["Group", "Test folder", "Files", "Training tagging run", "Another tagging run", "No tagging comment",
                  "The other runs (files)", "ASR files", "In KIDEVAL's database", "Target children (samples)",
                  "With an age inside 1;09-3;00", "... and 50+ usable utterances",
                  "... and in the training run, not in KIDEVAL's database (RQ3 can use)", "Children RQ3 can use",
                  "Files moved to TestData\\excluded"]
    MOVED_HEADER = ["Group", "Test folder", "File", "Child", "Why it is moved", "Detail"]

    ABOUT = [
        "Purpose: check every test corpus in TestData before RQ3 uses it, show what RQ3 can use from it, and move the "
        "files RQ3 cannot use to TestData\\excluded. The test corpora are the folders inside the group folder "
        "(Typical) of TestData; every corpus is checked with all its .cha files. Summary and the sheets "
        "after it: the same checks as corpora_check.xlsx (Init_CorporaCheck), with one row per test corpus.",

        "RQ3 use: per test corpus. Tagging: the newest tagging comment of each file (as in the sheet Tagging tools); "
        "'Training tagging run' = 'batchalign3 8e6fa18 | morphosyntax: stanza:1.12.2:noretok:native-mwt9', the run "
        "of the training corpora. RQ3 needs that run, so that the MLU is counted from the same kind of %mor; a corpus "
        "tagged in another run can be re-tagged by the CLAN team and downloaded again.",

        "ASR files: machine transcripts (an @Comment that names ASR). RQ3, like RQ1, never uses them "
        "(Corpus.samples).",

        "In KIDEVAL's database: files that are already in KIDEVAL's database (KidEval\\database\\engu_toyplay_db.cut; "
        "the same file name, @ID corpus, age and sex; KidevalDatabase.contains()). RQ3 leaves them out, because the "
        "KIDEVAL AI was trained on them. Empty if the database copy is not there (then no file is moved for this "
        "reason).",

        "Samples: one per target child per file (Corpus.samples, the same rules as RQ1). 'With an age inside "
        "1;09-3;00': the training ages of RQ3 in whole months as written (3;00.25 is inside, 3;01.00 is not). "
        "'50+ usable utterances': the RQ1 minimum. 'RQ3 can use': these samples, in files tagged in the training run, "
        "not in KIDEVAL's database and with one target child. 'Children RQ3 can use': the children of those samples "
        "(Corpus.child_key: "
        "the rule of each test corpus is in Corpus.TEST_CHILD_RULES; otherwise the folder of the file is the child).",

        "Moved out: every file RQ3 cannot use, with the first reason that applies, in this order: could not be read; "
        "machine transcript (ASR); no target child; more than one target child (RQ3 keeps one sample per file); no "
        "age; outside the training ages (Detail: the age); fewer than 50 usable utterances (Detail: how many); tagged "
        "in another run (Detail: the run); no tagging comment; in KIDEVAL's database. After this file is saved, they "
        "are moved to TestData\\excluded\\<group>\\<corpus>, in the same sub-folders, and the folders they leave "
        "empty are removed. A file is never written over: if a file of that name is already in TestData\\excluded, "
        "it stays and the console says so. 'Files moved to TestData\\excluded' in RQ3 use counts the files of this "
        "list; the next run moves none.",

        "File problems: files that could not be read, lack a %mor tier, still contain lowercase -irr tags (an older "
        "tagging convention), contain an ASR comment, lack a target child, or have no recorded age for the target "
        "child; also corrected ages, ages that look wrong and text that is not valid UTF-8 (Corpus.samples).",

        "The other sheets (Child S3 by word type, Marked words, Task labels, Tagging tools) are explained in the About "
        "sheet of corpora_check.xlsx.",
    ]

    def __init__(self, corpus: Corpus, database: KidevalDatabase | None, group: str = ""):
        """Set up the check of one test corpus.

        Args:
            corpus: The test corpus folder, as a corpus.
            database: KIDEVAL's database, or None if its copy is not there.
            group: The group folder the corpus is in (Typical).
        """
        super().__init__(corpus)
        self.database = database
        self.group = group
        self.rq3: tuple = ()                                     # the row of the sheet RQ3 use (run())
        self.moves: list[tuple[str, str, str, str]] = []         # (file, child, why it is moved, detail) (run())
        self.moved: list[str] = []                               # the files move() moved
        self.not_moved: list[str] = []                           # the files move() left (one of that name is there)

    def run(self) -> TestCorpusCheck:
        """Everything CorpusCheck counts, then what RQ3 can use from this corpus and which files it cannot use.

        Returns:
            The same TestCorpusCheck, now with all its counts filled in.
        """
        super().run()
        tool_of = {f: tool for tool, files in self.tool_files.items() for f in files}
        tools = Counter(tool_of.get(f, "") for f in self.checked)
        other = {t: n for t, n in tools.items() if t and t != self.TRAINING_TOOL}
        in_db = {f for f in self.checked if self.database and self.database.contains(self.corpus.folder / f)}
        samples = self.samples                                   # Corpus.samples(), kept by CorpusCheck.run()
        inside = [s for s in samples if s.age is not None and self.inside(s.age)]
        enough = [s for s in inside if not s.excluded]
        shared = {f for f, n in Counter(s.file for s in samples).items() if n > 1}   # files with two target children
        usable = [s for s in enough if tool_of.get(s.file) == self.TRAINING_TOOL and s.file not in in_db
                  and s.file not in shared]
        self.moves = self.find_moves(tool_of, in_db)
        self.rq3 = (self.group, self.name, self.files, tools[self.TRAINING_TOOL], sum(other.values()), tools[""],
                    "; ".join(f"{t} ({n})" for t, n in sorted(other.items(), key=lambda kv: -kv[1])),
                    len(self.asr), len(in_db) if self.database else "", len(samples), len(inside), len(enough),
                    len(usable), len({s.child for s in usable}), len(self.moves))
        return self

    def inside(self, age: float) -> bool:
        """Whether an age is inside the training ages, in whole months as written.

        Args:
            age: The age in months.

        Returns:
            True if the whole month is FIRST_MONTH to LAST_MONTH.
        """
        return self.FIRST_MONTH <= math.floor(age + 1e-9) <= self.LAST_MONTH   # 1e-9: 21 stored as 20.999...

    def find_moves(self, tool_of: dict[str, str], in_db: set[str]) -> list[tuple[str, str, str, str]]:
        """The files RQ3 cannot use, each with the first reason that applies (REASONS).

        Args:
            tool_of: Each file's newest tagging tool (files with no tagging comment are not in it).
            in_db: The files already in KIDEVAL's database.

        Returns:
            One row per file: (file, child, why it is moved, detail), in the order of the files.
        """
        samples_of: dict[str, list] = {}
        for s in self.samples:
            samples_of.setdefault(s.file, []).append(s)
        why: dict[str, tuple[str, str, str]] = {}                # file -> (child, why, detail)
        for f, err in self.unreadable:
            why[f] = ("", self.UNREADABLE, err)
        for f in self.asr:
            why.setdefault(f, ("", self.ASR, ""))
        for f in self.no_child:
            why.setdefault(f, ("", self.NO_CHILD, ""))
        for f in self.checked:
            if f in why:
                continue
            kids = samples_of.get(f, [])
            if not kids:                                         # Corpus.samples() made no sample of the file
                why[f] = ("", self.NO_CHILD, "")
                continue
            s = kids[0]
            tool = tool_of.get(f, "")
            if len(kids) > 1:
                why[f] = ("", self.MANY_CHILDREN, f"{len(kids)} target children")
            elif s.age is None:
                why[f] = (s.child, self.NO_AGE, "")
            elif not self.inside(s.age):
                why[f] = (s.child, self.OUTSIDE, f"age {Age.fmt(s.age)}")
            elif s.excluded:
                why[f] = (s.child, self.SHORT if s.excluded == self.SHORT else s.excluded,
                          f"{s.utterances} usable utterances")
            elif tool and tool != self.TRAINING_TOOL:
                why[f] = (s.child, self.OTHER_RUN, tool)
            elif not tool:
                why[f] = (s.child, self.NO_TOOL, "")
            elif f in in_db:
                why[f] = (s.child, self.IN_DATABASE, "")
        order = {f: i for i, f in enumerate(self.checked + [f for f, _ in self.unreadable])}
        return [(f, child, reason, detail) for f, (child, reason, detail)
                in sorted(why.items(), key=lambda kv: order.get(kv[0], len(order)))]

    def moved_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Moved out sheet.

        Returns:
            One row per file to move: group, corpus, file, child, why it is moved, detail.
        """
        return [(self.group, self.name, f, child, reason, detail) for f, child, reason, detail in self.moves]

    def move(self, excluded: Path) -> None:
        """Move the files RQ3 cannot use to excluded\\<group>\\<corpus>, in the same sub-folders, then remove the
        folders inside the corpus that are left empty. A file that is already there is never written over.

        Args:
            excluded: The TestData\\excluded folder.
        """
        target_root = excluded / self.group / self.name
        for f, _, _, _ in self.moves:
            source, target = self.corpus.folder / f, target_root / f
            if target.exists() or not source.is_file():
                self.not_moved.append(f)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(target))
            self.moved.append(f)
        for folder in sorted((p for p in self.corpus.folder.rglob("*") if p.is_dir()),
                             key=lambda p: len(p.parts), reverse=True):
            if not any(folder.iterdir()):                        # empty: deepest folders first
                folder.rmdir()

    def rq3_line(self) -> str:
        """The RQ3 use of this corpus in one console line.

        Returns:
            The line.
        """
        (_, _, files, training, other, none, _, asr, in_db, samples, inside, enough, usable, children,
         moves) = self.rq3
        db = f", in KIDEVAL's database {in_db}" if in_db != "" else ""
        return (f"  RQ3 use: training tagging run {training} of {files} files (another run {other}, no comment "
                f"{none}), ASR {asr}{db}; samples {samples}, inside {Age.fmt(self.FIRST_MONTH)}-"
                f"{Age.fmt(self.LAST_MONTH)} {inside}, with 50+ utterances {enough}, RQ3 can use {usable} "
                f"({children} {'child' if children == 1 else 'children'})")

    def moves_line(self) -> str:
        """The files to move out, by reason, in one console line.

        Returns:
            The line.
        """
        reasons = Counter(reason for _, _, reason, _ in self.moves)
        detail = ", ".join(f"{reason} {reasons[reason]}" for reason in self.REASONS if reasons[reason])
        return f"  to move to TestData\\excluded: {len(self.moves)}" + (f" ({detail})" if detail else "")

    @classmethod
    def save_excel(cls, checks: list[TestCorpusCheck], data_folder: Path, path: Path) -> None:
        """Write test_corpora_check.xlsx: the sheets RQ3 use and Moved out, then the sheets of corpora_check.xlsx,
        one row per test corpus.

        Args:
            checks: The checked test corpora.
            data_folder: The TestData folder, shown on the About sheet.
            path: Where to save the Excel file.
        """
        book = ExcelBook()
        book.add_sheet("RQ3 use", cls.RQ3_HEADER, [c.rq3 for c in checks], max_width=60)
        book.add_sheet("Moved out", cls.MOVED_HEADER, [r for c in checks for r in c.moved_rows()], max_width=70)
        book.add_sheet("Summary", ["Group"] + cls.SUMMARY_HEADER, [(c.group,) + c.summary_row() for c in checks],
                       max_width=16)
        book.add_sheet("File problems", ["Test folder", "File", "Problem"],
                       [r for c in checks for r in c.problem_rows()])
        book.add_sheet("Child S3 by word type", ["Test folder", "Word type", "Group", "Child S3 count"],
                       [r for c in checks for r in c.s3_rows()])
        book.add_sheet("Marked words", ["Test folder", "File", "Line", "Speaker", "Word", "Utterance"],
                       [r for c in checks for r in c.marked_rows()], max_width=60)
        book.add_sheet("Task labels", ["Test folder", "Header", "Label", "Lines", "Files"],
                       [r for c in checks for r in c.label_rows()], max_width=70)
        book.add_sheet("Tagging tools", ["Test folder", "Tool (from @Comment)", "Files with it", "Files checked",
                                         "Files without it", "Which files lack it"],
                       [r for c in checks for r in c.tool_rows()], max_width=80)
        book.add_sheet("About", ["Note"], [(t,) for t in cls.ABOUT] + [(f"Data folder: {data_folder}",)],
                       max_width=130)
        book.save(path)


def main(base: Path = BASE) -> None:
    """Check every test corpus in TestData, save test_corpora_check.xlsx in the Results folder, then move the files
    RQ3 cannot use to TestData\\excluded.

    Prints three lines per test corpus (the counts of Init_CorporaCheck, what RQ3 can use, the files to move out),
    then how many files were moved.

    Args:
        base: The project folder: the folder above init\\, unless another folder is given when running.
    """
    root = base / "TestData"
    excluded = root / Corpus.EXCLUDED
    results = base / "Results"                  # all program results go here
    out = results / "test_corpora_check.xlsx"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")
    try:
        database = KidevalDatabase(base / KidevalDatabase.FILE)
    except (FileNotFoundError, ValueError) as e:
        print(f"{e}\nThe column 'In KIDEVAL's database' stays empty, and no file is moved for that reason.")
        database = None

    folders, other = Corpus.test_folders(root)
    if other:
        print(f"Not checked (not a group folder: {', '.join(Corpus.TEST_GROUPS)}): {', '.join(other)}")
    ChildCodes.start(base)                      # no child names in Results: codes (key in Private\child_codes.xlsx)
    checks = []
    for folder in folders:
        check = TestCorpusCheck(Corpus(folder), database, folder.parent.name).run()
        ChildCodes.register(check.samples)
        print(f"{check.group}: {check.console_line()}")
        print(check.rq3_line())
        print(check.moves_line())
        checks.append(check)

    results.mkdir(exist_ok=True)
    try:
        TestCorpusCheck.save_excel(checks, root, out)
        ChildCodes.save()
    except PermissionError as e:
        sys.exit(f"Could not save {e.filename}. Close it in Excel and run again. No file was moved.")
    print(f"Saved: {out}")

    for check in checks:                        # only after the Excel file says which files and why
        check.move(excluded)
    moved = sum(len(c.moved) for c in checks)
    print(f"Moved to {excluded}: {moved} files (the sheet Moved out lists them, with the reasons)")
    not_moved = [(c.name, len(c.not_moved)) for c in checks if c.not_moved]
    if not_moved:
        print("Not moved, because a file of that name is already in TestData\\excluded (or the file is gone): "
              + ", ".join(f"{name} {n}" for name, n in not_moved))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
