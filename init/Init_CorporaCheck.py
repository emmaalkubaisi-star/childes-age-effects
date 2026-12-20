# Init_CorporaCheck.py
"""Is anything wrong with the files? Check every corpus in TrainingData before the analysis program runs.

Run on your own computer; saves Results\\corpora_check.xlsx. main-init.py runs the four Init programs one after the
other; this one alone: python init\\Init_CorporaCheck.py

The three Init programs each answer one question:
  corpora_check.xlsx (this program)              is anything wrong with the files? (checked before the analysis)
  compare_children.xlsx (Init_CompareChildren)   what data do we have, and what goes into the analysis? (report)
  repetitions.xlsx (Init_Repetitions)            how much do the children repeat, and how is it marked?

Corpora: the five in Corpus.USED (Champaign, Garvey, Gleason, Manchester, Wells). Other folders in TrainingData
are skipped and named in the console.

Counted per corpus:
- files used and not used (see Corpus.py for which files are used, and why)
- files without a %mor tier, files still tagged with lowercase -irr (all speakers: is the whole file re-tagged?),
  files with an ASR comment
- S3 marks in the TARGET CHILDREN's %mor, per word type (only the child's S3 counts).
  %mor is read in small letters, so Irr/irr/IRR or S3/s3 count as one (see Utterance.mor_items)
- files with 2+ target children, files with a missing age, files with no target child
- words with a morpheme marker left on the target children's main tier (dog-s, abc-s), with file and line
- task/situation header labels, and the tagging tool of each file: the newest one named in its @Comment lines
  (with how many files carry each)
- the File problems that Corpus.samples() finds and this check does not find itself:
  ages that were corrected (Corpus.AGE_FIXES), ages that look wrong (Corpus.age_problems) and files with text
  that is not valid UTF-8.
"""
from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

# The project folder = the folder above init\ (this file is in init\)
# Another folder can be given when running: python init\Init_CorporaCheck.py D:\some\other\folder
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))        # so that common\ is found when this file is run on its own

from common.ChatFile import ChatFile  # noqa: E402  (after the line above)
from common.ChildCodes import ChildCodes  # noqa: E402  (after the line above)
from common.Corpus import Corpus  # noqa: E402  (after the line above)
from common.ExcelBook import ExcelBook  # noqa: E402  (after the line above)


class CorpusCheck:
    """Everything counted for one corpus (see the top of this file), and the rows it gives to each Excel sheet.
    run() reads all used files of the corpus and fills the counts; save_excel() writes the rows of all corpora.
    """
    #     @G: a “gem”, a named part of the session, for example @G: book reading.
    #     @Bg and @Eg: “begin gem” and “end gem”. They mark where a named part starts and ends,
    #     so you can tell which utterances belong to it.
    #     They have no colon in the list because they sometimes appear alone, without a label.
    #     @Situation: where the recording happens and who is there,
    #     for example “mother and child at home playing with toys”.
    #     @Activities: what the people are doing, for example “playing with blocks, eating”.
    LABELS = ("@G:", "@Bg", "@Eg", "@Situation:", "@Activities:")
    # a word with a morpheme marker on the main tier, e.g. dog-s, abc-s, jump-ed, go-ing (not &-um fillers)
    MARKED = re.compile(r"(?<![&\w-])([A-Za-z']+-(?:s|es|ed|d|ing|en|z|er|est))\b")
    S3 = re.compile(r"[-&]s3\b")                    # small letters, like every %mor item (see Utterance.mor_items)

    VERB_POS = {"verb", "aux", "v", "cop", "mod"}   # word types counted as verbs for S3
    LIST_UP_TO = 20                                 # "Tagging tools": name the files missing a tool if this many or fewer
    # Problems from Corpus.samples() that this check already lists itself, in its own words.
    # Only these three are left out; any other kind samples() gives is added.
    ALREADY_LISTED = ("could not read", "excluded: machine transcription", "no target child")

    SUMMARY_HEADER = ["Corpus", "Files used", "Files not used", "No %mor", "Lowercase -irr", "ASR comment",
                      "Child S3 on verbs", "Child S3 on other word types", "Files with 2+ target children",
                      "Files with missing age", "Files with no target child", "Child marked words",
                      "Task label kinds", "Tagging tools"]


    ABOUT = [
        "Purpose: Check whether there are problems with the corpus files before analysis. "
        "Summary: One row per corpus. The other sheets provide the details behind each summary.",
        "Corpora: Champaign, Garvey, Gleason, Manchester, and Wells (Corpus.USED).",

        "Files used: "
        "Champaign parent sessions only (folders ending in P, containing mother-child "
        "sessions; X folders contain examiner sessions). "
        "Gleason Mother and Father lab sessions only, excluding Dinner sessions. "
        "All files in Garvey, Manchester, and Wells are included.",

        "File problems: "
        "Files that could not be read, lack a %mor tier, still contain lowercase "
        "-irr tags (an older tagging convention), "
        "contain an ASR comment indicating speech-recognition output rather than manual transcription, "
        "lack a target child, or have no recorded age for the target child. "
        "For lowercase -irr, the Problem column also gives the number of -irr items, counted across all speakers "
        "in the file.",

        "Sample and age checks (also listed in File problems): The checks identify corrected ages "
        "(known errors corrected in memory without changing the original .cha file), suspicious ages, "
        "and text that is not valid UTF-8. "
        "An age is suspicious if it is not valid CHAT age information or differs substantially from the age "
        "indicated by the folder name (Champaign) or file name (Manchester and Wells). "
        "Samples with suspicious ages are still included in the analysis. "
        "Inspect these files and correct the age or move the file manually when necessary.",

        "Child S3 by word type: Counts of %mor items marked S3 for the target children, grouped by word type. "
        "The verb group includes verb, auxiliary, v, copula, and modal tags. "
        "S3 on a pronoun (e.g. he or it) describes the pronoun's own person and number, not a verb ending. "
        "Both target children are included in Garvey. The %mor tags are read in lowercase, so S3 "
        "and s3 are treated identically.",

        "Marked words: Words on the target children's main speaker tiers that retain a morpheme marker, "
        "such as dog-s or abc-s. The File and Line columns identify the location of each "
        "item in the original .cha file for manual inspection. Line is the line number in that file.",

        "Task labels: Header lines describing activities or contexts in the recording. "
        "@G identifies a named session segment (gem); "
        "@Bg and @Eg mark the beginning and end of a segment; "
        "@Situation describes where the interaction takes place and who is present; "
        "@Activities describes what participants are doing. "
        "Lines counts occurrences of a label, while Files counts the number of files containing it. "
        "Only the first 70 characters are shown.",

        "Tagging tools: @Comment lines identifying the software used to generate %mor and %gra, "
        "excluding run dates. "
        "A file that was tagged more than once keeps the comments of its earlier runs; only the newest comment "
        "(the latest run date) is counted, so earlier runs are not shown. "
        "The report shows Files with the comment, Files checked, and Files without it. "
        "The names of files lacking the comment are listed when there are 20 or fewer. "
        "The comment 'batchalign3 8e6fa18 ... stanza 1.12.2' identifies the tagging run used for the corpora; "
        "a file whose newest comment is another one was tagged in a different run.",
    ]

    def __init__(self, corpus: Corpus):
        """Set up the check of one corpus, with every count at zero.

        Args:
            corpus: The corpus to check.
        """
        self.corpus = corpus
        self.name = corpus.name
        self._clear()

    def _clear(self) -> None:
        """Set every count back to zero.

        This way run() gives the same result when it is called again.
        """
        self.files = 0
        self.skipped = 0
        self.checked: list = []                                  # every used file that could be read
        self.no_mor: list = []
        self.irr_lower: list = []                                # (file, how many -irr items), all speakers
        self.asr: list = []
        self.no_age: list = []
        self.no_child: list = []
        self.unreadable: list = []                               # (file, error)
        self.s3_pos: Counter = Counter()                         # target children only
        self.tool_files: defaultdict = defaultdict(list)         # tool -> files whose newest tool it is
        self.multi_child_files = 0
        self.marked: list = []                                   # (file, line, speaker, word, utterance)
        self.task_labels: Counter = Counter()                    # label (first 70 characters) -> lines
        self.label_files: defaultdict = defaultdict(set)         # label -> files
        self.sample_problems: list = []                          # (file, problem) from Corpus.samples()
        self.samples: list = []                                  # the samples of Corpus.samples() (for ChildCodes)

    # ---- counting ----
    def run(self) -> CorpusCheck:
        """Read every used file of the corpus and count everything shown in corpora_check.xlsx.

        A file that cannot be read is listed as a file problem. Then Corpus.samples() is called to add the file
        problems it finds and this check does not find itself (corrected ages, ages that look wrong, text that is not
        valid UTF-8).

        Returns:
            The same CorpusCheck, now with all its counts filled in.
        """
        self._clear()
        used, self.skipped = self.corpus.files()
        self.files = len(used)
        for f in used:
            try:
                chat = ChatFile(f, self.corpus)
            except OSError as e:
                self.unreadable.append((str(f.relative_to(self.corpus.folder)), e.strerror or str(e)))
                continue
            self.checked.append(chat.rel)
            self._check_file(chat)
        # The File problems of Corpus.samples() that are not counted above:
        # corrected ages, ages that look wrong, text that is not valid UTF-8. No measures are computed
        # ([] = no measures), so this only reads the used files a second time.
        self.samples, problems = self.corpus.samples([])
        self.sample_problems = [(file, text) for _, file, text in problems if not text.startswith(self.ALREADY_LISTED)]
        return self

    def _check_file(self, chat: ChatFile) -> None:
        """Count everything in one file and add it to the counts of the corpus.

        Checks whether the file has a %mor tier, its task labels, its tagging tool, the target children's marked
        words and S3 marks, an ASR comment, the target children and their ages, and lowercase -irr.

        Args:
            chat: The parsed CHAT file.
        """
        kids = chat.target_children()
        codes = {code for code, _, _ in kids}            # speaker codes of the target children
        if not chat.has_mor():
            self.no_mor.append(chat.rel)

        # ---- header lines: task/situation labels ----
        for line in chat.lines:
            if line.startswith(self.LABELS):
                label = line.strip()[:70]
                self.task_labels[label] += 1                 # how tasks/activities are marked
                self.label_files[label].add(chat.rel)

        # ---- the tagging tool named in @Comment lines (only the newest, if the file was tagged more than once) ----
        tool = chat.tagging_tool()
        if tool:
            self.tool_files[tool].append(chat.rel)

        # ---- the target children's utterances only ----
        for utt in chat.utterances():
            if utt.speaker not in codes:
                continue
            for tok in utt.main_words():                  # morpheme markers left in the main tier (dog-s, abc-s)
                for w in self.MARKED.findall(tok):
                    self.marked.append((chat.rel, utt.line, utt.speaker, w.lower(), utt.text.strip()[:100]))
            for item in utt.mor_items():                  # already in small letters (see Utterance.mor_items)
                if self.S3.search(item):
                    pos = item.split("|", 1)[0].split(":", 1)[0] if "|" in item else ""
                    self.s3_pos[pos] += 1                    # child S3 per word type (verbs and others)

        # ---- whole-file checks ----
        if chat.has_asr():                                # machine transcription (see ChatFile.ASR)
            self.asr.append(chat.rel)
        if len(kids) > 1:
            self.multi_child_files += 1
        if not kids:
            self.no_child.append(chat.rel)
        elif any(age is None for _, _, age in kids):
            self.no_age.append(chat.rel)
        # lowercase -irr = a sign that the file was NOT re-tagged with the newer version (old tagging).
        # Looked for in the raw %mor of ALL speakers, before anything is put in small letters.
        # When counting, irr and Irr are the same.
        irr = sum(1 for tok in chat.mor_tokens() if "-irr" in tok)
        if irr:
            self.irr_lower.append((chat.rel, irr))

    # ---- console ----
    def console_line(self) -> str:
        """Make a short summary line of this corpus for the console.

        It can be compared with the last corpora_check.xlsx to see whether anything changed.

        Returns:
            One line of text with the main counts of this corpus.
        """
        verb_s3 = sum(n for p, n in self.s3_pos.items() if p in self.VERB_POS)
        return (f"{self.name:<11} files used {self.files:>4}, not used {self.skipped:>3}, ASR {len(self.asr):>3}, "
                f"child S3 verbs {verb_s3:>6} other {sum(self.s3_pos.values()) - verb_s3:>6}, "
                f"marked words {len(self.marked)}, label kinds {len(self.task_labels)}, tools {len(self.tool_files)}")

    # ---- collect the rows for each sheet ----
    def summary_row(self) -> tuple:
        """Make the row of this corpus for the Summary sheet.

        Returns:
            A tuple with one value for each column in SUMMARY_HEADER, in the same order.
        """
        verb_s3 = sum(n for p, n in self.s3_pos.items() if p in self.VERB_POS)
        return (self.name, self.files, self.skipped, len(self.no_mor), len(self.irr_lower), len(self.asr),
                verb_s3, sum(self.s3_pos.values()) - verb_s3,
                self.multi_child_files, len(self.no_age), len(self.no_child),
                len(self.marked), len(self.task_labels), len(self.tool_files))

    def problem_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the File problems sheet.

        Returns:
            A list containing one row per problem: corpus name, file and problem text.
        """
        n = self.name
        return ([(n, f, "could not read: " + err) for f, err in self.unreadable]
                + [(n, f, "no %mor") for f in self.no_mor]
                + [(n, f, f"lowercase -irr (old tagging): {c} items, all speakers") for f, c in self.irr_lower]
                + [(n, f, "ASR comment") for f in self.asr]
                + [(n, f, "no target child") for f in self.no_child]
                + [(n, f, "missing child age") for f in self.no_age]
                + [(n, f, text) for f, text in self.sample_problems])   # from Corpus.samples()

    def s3_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Child S3 by word type sheet.

        Returns:
            A list containing one row per word type, the word type with the most S3 marks first: corpus name, word type
            ('(none)' if the item has no word type), group ('verb' or 'other') and the number of S3 marks.
        """
        return [(self.name, p or "(none)", "verb" if p in self.VERB_POS else "other", n)
                for p, n in self.s3_pos.most_common()]

    def marked_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Marked words sheet.

        Returns:
            A list containing one row per marked word: corpus name, file, line number, speaker, the word in small
            letters, and the utterance (first 100 characters).
        """
        return [(self.name,) + m for m in self.marked]

    def label_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Task labels sheet.

        Returns:
            A list containing one row per label, the most frequent first: corpus name, header (e.g. @G or @Situation),
            label text, number of lines and number of files.
        """
        rows = []
        for label, n in self.task_labels.most_common():
            kind = label.split(":", 1)[0].split()[0]          # @G, @Bg, @Eg, @Situation or @Activities
            text = label.split(":", 1)[1].strip() if ":" in label else ""
            rows.append((self.name, kind, text, n, len(self.label_files[label])))
        return rows

    def tool_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Tagging tools sheet.

        Returns:
            A list containing one row per tagging tool, the tool of the most files first: corpus name, tool, files with
            it, files checked, files without it, and which files lack it (their names if there are LIST_UP_TO or
            fewer). If no file names a tool, one row says '(none found)'.
        """
        if not self.tool_files:
            return [(self.name, "(none found)", 0, len(self.checked), len(self.checked), "")]
        rows = []
        for tool, files in sorted(self.tool_files.items(), key=lambda kv: (-len(kv[1]), kv[0])):   # most files first, then by name
            missing = sorted(set(self.checked) - set(files))
            which = ", ".join(missing) if len(missing) <= self.LIST_UP_TO else f"(more than {self.LIST_UP_TO})"
            rows.append((self.name, tool, len(files), len(self.checked), len(missing), which))
        return rows

    # ---- the Excel file ----
    @classmethod
    def save_excel(cls, checks: list[CorpusCheck], data_folder: Path, path: Path) -> None:
        """Write corpora_check.xlsx: one sheet per topic, with the rows of every corpus in the order they were checked.

        Args:
            checks: The checked corpora, one CorpusCheck each.
            data_folder: The TrainingData folder, shown on the About sheet.
            path: Where to save the Excel file.
        """
        book = ExcelBook()
        book.add_sheet("Summary", cls.SUMMARY_HEADER, [c.summary_row() for c in checks], max_width=16)
        book.add_sheet("File problems", ["Corpus", "File", "Problem"], [r for c in checks for r in c.problem_rows()])
        book.add_sheet("Child S3 by word type", ["Corpus", "Word type", "Group", "Child S3 count"],
                       [r for c in checks for r in c.s3_rows()])
        book.add_sheet("Marked words", ["Corpus", "File", "Line", "Speaker", "Word", "Utterance"],
                       [r for c in checks for r in c.marked_rows()], max_width=60)
        book.add_sheet("Task labels", ["Corpus", "Header", "Label", "Lines", "Files"],
                       [r for c in checks for r in c.label_rows()], max_width=70)
        book.add_sheet("Tagging tools", ["Corpus", "Tool (from @Comment)", "Files with it", "Files checked",
                                         "Files without it", "Which files lack it"],
                       [r for c in checks for r in c.tool_rows()], max_width=80)
        book.add_sheet("About", ["Note"], [(t,) for t in cls.ABOUT] + [(f"Data folder: {data_folder}",)],
                       max_width=130)
        book.save(path)


def main(base: Path = BASE) -> None:
    """Check every corpus in TrainingData and save corpora_check.xlsx in the Results folder.

    Prints one line per corpus, to compare with the last run.

    Args:
        base: The project folder: the folder above init\\, unless another folder is given when running.
    """
    root = base / "TrainingData"
    results = base / "Results"                  # all program results go here
    out = results / "corpora_check.xlsx"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")

    folders, skipped = Corpus.folders(root)
    if skipped:
        print(f"Not used (left out of the project): {', '.join(skipped)}")

    ChildCodes.start(base)                      # no child names in Results: codes (key in Private\child_codes.xlsx)
    checks = []
    for folder in folders:
        check = CorpusCheck(Corpus(folder)).run()
        ChildCodes.register(check.samples)
        print(check.console_line())             # check these against the last corpora_check.xlsx
        checks.append(check)

    results.mkdir(exist_ok=True)
    try:
        CorpusCheck.save_excel(checks, root, out)
        ChildCodes.save()
    except PermissionError as e:
        sys.exit(f"Could not save {e.filename}. Close it in Excel and run again.")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
