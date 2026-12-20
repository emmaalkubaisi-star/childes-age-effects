# Corpus.py
"""One corpus folder in TrainingData or TestData: which files are used, how its children and ages are found, and its
samples."""
from __future__ import annotations

import math
import re
from pathlib import Path

from common.Age import Age
from common.ChatFile import ChatFile
from common.Measures import Measure
from common.MorItem import MorItem
from common.Sample import Sample
from common.Utterance import Utterance


class Corpus:
    """One corpus folder in TrainingData, with the rules that differ between corpora.

    Which corpora are used: all five in USED
    - Champaign: only folders whose name ends in P (21P ... 36P) = parent sessions: mother and child only.
      Folders ending in X (21X ... 36X) are examiner sessions, so they are left out.
    - Gleason: only the Mother and Father folders = lab play sessions with one parent.
      Dinner is left out.
    - Garvey, Manchester, Wells: every .cha file.
    - Machine-transcribed (ASR) files are found by ChatFile.has_asr() and left out.
    """

    USED = ("Champaign", "Garvey", "Gleason", "Manchester", "Wells")   # the corpora in the project
    # longitudinal = the same children recorded many times;
    # the others are cross-sectional
    LONGITUDINAL = ("Champaign", "Manchester", "Wells")
    # the RQ3 test corpora: TestData\<group>\<corpus>, e.g. TestData\Typical\Belfast; the files RQ3 cannot use
    # are kept in TestData\excluded, which is not a group
    TEST_GROUPS = ("Typical",)
    EXCLUDED = "excluded"
    # how the path of a test file names its child (child_key()); a test corpus not named here: the folder the file
    # is in is the child (one folder per child)
    TEST_CHILD_RULES = {
        "Nicholas-TD": "after dash",          # nh24f-name.cha -> name
        "Howe": "before number",              # name2.cha -> name (the number is the session, 1 or 2)
        "Tommerdahl": "before number",        # ABC1.cha -> ABC (the number is the sample, 1 or 2)
    }
    NAME_AGE = re.compile(r"(\d\d)(\d\d)(\d\d)")     # yymmdd, e.g. 020910 = 2;09.10
    NAME_AGE_CORPORA = ("Manchester", "Wells")
    FOLDER_TOLERANCE = 2.0                           # months (a visit can be a few weeks after the nominal age)
    NAME_TOLERANCE = 0.5                             # months (the name and @ID should give the same day)
    MIN_UTTERANCES = 50

    # (corpus, file inside the corpus folder, speaker code) -> (right CHAT age, why)
    AGE_FIXES = {
        ("Champaign", "30P\\13B.cha", "CHI"): (
            "2;06.", "@ID 1;09. and @Date 01-JUL-2009 are copied from 21P\\13B.cha. The visits are 3 months apart "
                     "(24P: 2;00. in OCT-2009, 27P: 2;03. in JAN-2010), so the 30P visit is 2;06."),
        ("Champaign", "36P\\61B.cha", "CHI"): (
            "3;00.", "@ID 2;01. and @Date 01-FEB-2011 cannot be right: 24P\\61B.cha is 2;01. in MAR-2011 and "
                     "33P\\61B.cha is 2;09. in OCT-2011, so the 36P visit is 3;00."),
        ("Manchester", "Nicole\\020806.cha", "CHI"): (
            "2;08.06", "@ID 2;07.12 is copied from 020712.cha. The file name and @Date 13-MAR-1997 both give 2;08.06 "
                       "(Nicole was born 07-JUL-1994, from 020712.cha and 020820.cha)."),
        ("Manchester", "Nicole\\020730.cha", "CHI"): (
            "2;07.30", "@ID 2;08.29 does not fit (it is older than the next file, 020806). The file name gives "
                       "2;07.30; @Date 06-MAR-1997 gives 2;07.27, 3 days less."),
        ("Garvey", "kimada.cha", "ADA"): (
            "3;03.", "@ID 3;00. looks copied from CHI (Kim), the other child in this file (3;00.). A group's three "
                     "pairs were recorded on one visit (Garvey & Hogan 1973; Garvey 1979), so a child has one age: "
                     "in royada.cha ADA is 3;03., as on the TalkBank corpus page."),
        ("Garvey", "floguy.cha", "GUY"): (
            "5;02.", "@ID 5;01. looks copied from CHI (Flo), the other child in this file (5;01.). A group's three "
                     "pairs were recorded on one visit (Garvey & Hogan 1973; Garvey 1979), so a child has one age: "
                     "in bevguy.cha GUY is 5;02., as on the TalkBank corpus page."),
    }

    def __init__(self, folder: Path):
        """One corpus, named after its folder.

        Args:
            folder: The corpus folder, e.g. the Gleason folder in TrainingData.
        """
        self.folder = folder
        self.name = folder.name

    @property
    def longitudinal(self) -> bool:
        """
        Returns:
            True if the corpus follows the same children over time;
            False if it records different children at different ages.
        """
        return self.name in self.LONGITUDINAL

    @classmethod
    def folders(cls, root: Path) -> tuple[list[Path], list[str]]:
        """Find the corpus folders used in the project and list the other folders in the root directory.

        Args:
            root: The directory containing the corpus folders.

        Returns:
            A tuple containing the used corpus folders as Paths and the names of all other folders that are not used.
        """
        all_folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
        used = [p for p in all_folders if p.name in cls.USED]
        skipped = [p.name for p in all_folders if p.name not in cls.USED]
        return used, skipped

    @classmethod
    def test_folders(cls, root: Path) -> tuple[list[Path], list[str]]:
        """Find the test corpus folders: every folder inside a group folder of TestData (TEST_GROUPS).

        Args:
            root: The TestData folder.

        Returns:
            A tuple containing the test corpus folders as Paths (group by group) and the names of the other folders
            in TestData that are not checked (the excluded folder is not listed).
        """
        corpora, other = [], []
        for p in sorted(q for q in root.iterdir() if q.is_dir() and not q.name.startswith(".")):
            if p.name in cls.TEST_GROUPS:
                corpora += sorted(q for q in p.iterdir() if q.is_dir() and not q.name.startswith("."))
            elif p.name != cls.EXCLUDED:
                other.append(p.name)
        return corpora, other

    def use_file(self, f: Path) -> bool:
        """Gleason uses only Mother and Father folders.
        Champaign uses only folders ending in P (parent sessions).
        All files in the other corpora are used.

        Args:
            f: Path to a CHAT file.

        Returns:
            True if the file is used; False if it is left out.
        """
        if self.name == "Gleason":
            return f.parent.name in ("Mother", "Father")   # lab sessions with one parent only
        if self.name == "Champaign":
            return f.parent.name.endswith("P")             # parent sessions only (X = examiner sessions)
        return True                                        # Garvey, Manchester, Wells: every file

    def files(self) -> tuple[list[Path], int]:
        """Find the CHAT files in the corpus and separate used from unused files.

        Returns:
            A tuple containing the list of files used in the project and the
            number of files left out by use_file().
        """
        all_files = sorted(f for f in self.folder.rglob("*.cha") if f.is_file())
        used = [f for f in all_files if self.use_file(f)]
        return used, len(all_files) - len(used)

    # How each corpus names its children and gives their age
    # Child key = the name that ties one child's files together inside a corpus (child_key()).
    # Across corpora a child is corpus + key (Sample.child_id), so Manchester John and Gleason john stay apart.
    #
    #   Corpus      Example file            Child key                             Age shown in the path
    # ------------------------------------------------------------------------------------------------------
    #   Champaign   21P\01G.cha             file name: 01G                        folder: 21P = 21 months
    #   Gleason     Mother\andy.cha         file name: andy                       none (folder = which parent)
    #   Garvey      amyann.cha              two children per file: CHI = first    none
    #                                       3 letters in capitals (AMY); the
    #                                       other child keeps its own speaker
    #                                       code from @ID
    #   Manchester  Anne\011007.cha         folder: Anne                          file name: 1;10.07
    #   Wells       Abigail\030606.cha      folder: Abigail                       file name: 3;06.06
    #   test corpora (TestData): TEST_CHILD_RULES; the others (e.g. MPI-EVA-Manchester, Belfast): folder = child

    def child_key(self, f: Path, code: str) -> str:
        """Get the key used to identify a child across files within a corpus.
        Champaign and Gleason use the file name.
        Garvey uses the first three letters of the file name for CHI, and the speaker code for other target children.
        The test corpora in TEST_CHILD_RULES use their rule: the name after the dash (nh24f-name.cha -> name) or the
        name before the number at its end (name2.cha -> name).
        Manchester, Wells and the other corpora use the parent folder name.

        Args:
            f: Path to the CHAT file.
            code: The child's speaker code.

        Returns:
            The child's identifying key within the corpus.
        """
        if self.name in ("Champaign", "Gleason"):
            return f.stem  # file name = child
        if self.name == "Garvey":
            return f.stem[:3].upper() if code == "CHI" else code  # CHI = first child in file name
        rule = self.TEST_CHILD_RULES.get(self.name)
        if rule == "after dash":
            return f.stem.split("-", 1)[-1]
        if rule == "before number":
            return re.sub(r"\d+$", "", f.stem) or f.stem
        return f.parent.name  # Manchester, Wells and the other test corpora: folder = child

    def folder_age(self, f: Path) -> float | None:
        """Get the child's age in months from the Champaign folder name.

        Args:
            f: Path to the CHAT file.

        Returns:
            The age in months extracted from the folder name (e.g. 21P = 21),
            None if the corpus is not Champaign or the folder name has no matching age.
        """
        if self.name != "Champaign":
            return None
        fm = re.match(r"(\d+)[A-Z]", f.parent.name)  # age from the folder name, e.g. 21P
        return float(fm.group(1)) if fm else None

    # Known wrong @ID ages (AGE_FIXES). The .cha files are not changed; the right age is used instead, and every
    # correction is listed under File problems.

    def fix_age(self, file: str, code: str, age: float | None) -> tuple[float | None, str | None]:
        """Correct a known wrong age in @ID without changing the original file.
        Only applies to the files and speaker codes listed in AGE_FIXES.

        Args:
            file: The file path relative to the corpus folder.
            code: The child's speaker code.
            age: The age originally read from @ID, in months, or None.

        Returns:
            A tuple containing the age to use and a problem message if the age was corrected;
            otherwise, the original age and None.
        """
        found = self.AGE_FIXES.get((self.name, file.replace("/", "\\"), code))
        if found is None:
            return age, None
        right, why = found
        old = Age.fmt(age) if age is not None else "none"
        return Age.months(right), f"{code}: age in @ID ({old}) corrected to {right} by Corpus.AGE_FIXES: {why}"

    def age_problems(self, chat: ChatFile, code: str, age: float | None) -> list[str]:
        r"""Problem texts for one target child in one file (an empty list if the age looks right).

        Finds ages that are probably wrong: the problems are listed under File problems in the Excel file.
        1. The age field in @ID is filled in but is not a valid CHAT age (e.g. '2;13' or '2;06x').
        2. The @ID age does not fit the age that the corpus puts in the folder or file name:
            - Champaign: the folder is the age at the visit (21P = 21 months). More than FOLDER_TOLERANCE months away
              is listed.
            - Manchester and Wells: the file name is the age (020910 = 2;09.10). More than NAME_TOLERANCE months away is listed.
            - Garvey and Gleason: the names hold no age, so there is nothing to compare.

        Args:
            chat: The parsed CHAT file.
            code: The child's speaker code.
            age: The age read from @ID, in months, or None.

        Returns:
            A list of problem messages. An empty list means no age problems
            were found by these checks.
        """
        out = []
        text = chat.id_age_text(code)
        if Age.is_bad(text):
            used = "the folder age is used instead" if age is not None else "the sample has no age and is not used"
            out.append(f"{code}: age in @ID is not a valid CHAT age: '{text}' ({used})")
        expected, where, tolerance = self.expected_age(chat)
        if age is not None and expected is not None and abs(age - expected) > tolerance:
            out.append(f"{code}: age in @ID ({Age.fmt(age)}, {age:.1f} months) does not fit the {where} "
                       f"({Age.fmt(expected)}, {expected:.1f} months): check the @ID line")
        return out

    def expected_age(self, chat: ChatFile) -> tuple[float | None, str, float]:
        """Get the expected age from the folder or file name, where available.
        Champaign uses the folder name; Manchester and Wells use the file name.
        Garvey and Gleason do not provide an expected age through these names.

        Args:
            chat: The parsed CHAT file.

        Returns:
            A tuple containing the expected age in months (or None if unavailable),
            its source, and the allowed difference from the @ID age in months.
        """
        if self.name == "Champaign":
            return self.folder_age(chat.path), f"folder {chat.path.parent.name}", self.FOLDER_TOLERANCE
        if self.name in self.NAME_AGE_CORPORA:
            m = self.NAME_AGE.fullmatch(chat.path.stem)
            if m:
                years, months, days = (int(g) for g in m.groups())
                return (years * 12 + months + days / Age.DAYS_PER_MONTH, f"file name {chat.path.stem}",
                        self.NAME_TOLERANCE)
        return None, "", 0.0

    def samples(self, measures: list[Measure]) -> tuple[list[Sample], list[tuple]]:
        """Build samples for the target children and collect file problems.
        Each sample represents one target child in one used CHAT file.
        Files with machine-generated ASR transcripts or no target child are left out.
        Samples with no age or fewer than MIN_UTTERANCES usable utterances are created but marked as excluded.
        Age problems, known age corrections, unreadable files, and invalid UTF-8 bytes are recorded in the problems list.
        ASR files and files with no target child are also recorded in the problems list.
        Each file is read once, even when it contains multiple target children.

        Args:
            measures: The measures to calculate for each sample.

        Returns:
            A tuple containing the list of samples and a list of problem rows.
            Each problem row contains the corpus name, file path, and problem text.
        """
        used, _ = self.files()
        samples: list[Sample] = []
        problems: list[tuple] = []
        for f in used:
            try:
                chat = ChatFile(f, self)
            except OSError as e:
                problems.append((self.name, str(f.relative_to(self.folder)),
                                 "could not read: " + (e.strerror or str(e))))
                continue
            if chat.bad_places:                             # not valid UTF-8: still used, but listed
                problems.append((self.name, chat.rel, f"{chat.bad_places} place(s) in the file are not valid UTF-8 "
                                                      f"and were replaced by the sign U+FFFD: the file is still "
                                                      f"used; check the text"))
            if chat.has_asr():                             # ASR mixes child and adult: never use
                problems.append((self.name, chat.rel, "excluded: machine transcription (ASR comment)"))
                continue
            kids = chat.target_children()
            if not kids:                                  # no target child
                problems.append((self.name, chat.rel, "no target child"))
                continue
            utterances = list(chat.utterances())          # read once, for all target children of the file
            # each target child: correct a known wrong age (or list a doubtful one), then make the sample
            for code, key, age in kids:
                age, fixed = self.fix_age(chat.rel, code, age)
                if fixed:
                    problems.append((self.name, chat.rel, fixed))
                else:
                    problems += [(self.name, chat.rel, text) for text in self.age_problems(chat, code, age)]
                samples.append(self._sample(chat, utterances, code, key, age, measures))
        return samples, problems

    def _sample(self, chat: ChatFile, utterances: list[Utterance], code: str, key: str, age: float | None,
                measures: list[Measure]) -> Sample:
        """Build one child's sample and calculate its measures.
        Keeps only the child's usable utterances that have a %mor tier with at least one word.
        Counts the utterances left out because they have no %mor tier or no word on it, and the %mor items that have
        no word type or root (those items are not counted as words).
        Marks the sample as excluded if its age is missing or it has fewer than MIN_UTTERANCES usable utterances.
        Copies the child's sex from @ID into the sample (only the Garvey check uses it).

        Args:
            chat: The parsed CHAT file.
            utterances: The utterances read from the file.
            code: The child's speaker code.
            key: The child's identifying key within the corpus.
            age: The child's age in months, or None.
            measures: The measures to calculate.

        Returns:
            The completed Sample, including utterance and word counts, exclusion status, and calculated measure values.

        Raises:
            ValueError: If a measure returns a non-finite number, indicating a bug in the measure implementation.
        """
        s = Sample(self.name, key, chat.rel, age, 0)
        s.sex = chat.id_sex(code)                          # from @ID; the Garvey check needs the partner's sex
        utts = []                                          # the child's utterances used for the measures, in order
        for u in utterances:
            if u.speaker != code or not u.is_usable():    # another speaker (adults or the other child) or not usable
                continue
            if not u.mor:                                 # No %mor
                s.no_mor += 1
                continue
            items = [MorItem.parse(i) for i in u.mor_items()]   # Parse the morphological items
            s.bad_items += sum(w.bad for w in items)            # %mor items with no word type or root (e.g. 'noun|')
            if not any(w.is_word for w in items):               # Check whether the utterance contains any words
                s.no_words += 1
                continue
            utts.append(u)
        s.utterances = len(utts)
        s.words = sum(len(Measure.words(u)) for u in utts)      # words in the used utterances (NDW needs at least 100)
        if age is None:
            s.excluded = "no age"
        elif len(utts) < self.MIN_UTTERANCES:
            s.excluded = f"fewer than {self.MIN_UTTERANCES} usable utterances"
        for m in measures:
            value = m.compute(utts)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{self.name} {chat.rel} (child {key}): {m.name} = {value} is not a "
                                 f"finite number. This is a bug in the measure class {type(m).__name__}.")
            s.measures[m.name] = value
        return s
