# Init_Repetitions.py
"""How much do the children repeat, and how is it marked?

Run on your own computer; saves Results\\repetitions.xlsx. main-init.py runs the four Init programs one after the
other; this one alone: python init\\Init_Repetitions.py

In the grammatical measures and in MLU, a word or utterance that a child says again counts again. This program
shows how much of the data that is; it only describes the data and changes nothing in the analysis.

Counted for the target children, in the same utterances the analysis uses (usable, with a word on %mor):
- stutters, false starts and self-corrections marked on the main tier: [/] [//] [///] [/-] [/?]
- a word or group said several times in a row, marked with [x N] (e.g. no [x 3])
- a word said again right after itself with no mark at all (e.g. I I want, no no)
- an utterance that repeats the child's previous utterance, or an utterance the child already said earlier in the
  same sample (compared word by word on the main tier, without codes, punctuation and retraced words)
- imitation: utterances marked with a postcode such as [+ imit], and utterances that copy what the previous
  speaker just said (found by comparing the words, so it works in corpora that never mark imitation)
- the share of plurals and of MLU morphemes that come from repeated utterances, and MLU and the plural rate with
  and without the repeated utterances
- three checks of the %mor line: whether a word marked with [/] or [x N], or repeated with no mark, is tagged once
  or more than once.

Each sample is one target child in one file. The Samples sheet has every sample, with the reason when it is not
used; every other sheet uses only the samples the analysis uses.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

# The project folder = the folder above init\ (this file is in init\)
# Another folder can be given when running: python init\Init_Repetitions.py D:\some\other\folder
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))        # so that common\ is found when this file is run on its own

from common.ChatFile import ChatFile  # noqa: E402  (after the line above)
from common.ChildCodes import ChildCodes  # noqa: E402  (after the line above)
from common.Corpus import Corpus  # noqa: E402  (after the line above)
from common.ExcelBook import ExcelBook  # noqa: E402  (after the line above)
from common.Measures import Measure, MluMorphemes  # noqa: E402  (after the line above)
from common.Sample import Sample  # noqa: E402  (after the line above)
from common.Utterance import Utterance  # noqa: E402  (after the line above)


@dataclass
class MainTier:
    """The main tier of one utterance, read word by word: which words are spoken, which are retraced, and the codes.

    A retraced word is a word said and then repeated or corrected ([/], [//], ...): CHAT keeps it on the main tier,
    but it is not one of the words that count.
    """

    words: list[str] = field(default_factory=list)       # spoken words that count (no retraced words), small letters
    retraced: list[str] = field(default_factory=list)    # spoken words marked as retraced
    retrace_codes: list[str] = field(default_factory=list)   # every [/] [//] [///] [/-] [/?] in the utterance
    repeats: list[int] = field(default_factory=list)     # N of every [x N]
    postcodes: list[str] = field(default_factory=list)   # every [+ ...] code, in small letters
    unmarked: list[str] = field(default_factory=list)    # a word said again right after itself with no mark, once
                                                         # for every extra time (no no no gives ['no', 'no'])
    single_repeat: bool = False      # a single word marked [/] and said again right after it (e.g. the [/] the)
    single_x: bool = False           # a single word marked [x N] (e.g. no [x 3])

    TOKEN = re.compile(r"\[[^\]]*\]|<|>|[^\s<>\[\]]+")
    RETRACE = ("[/]", "[//]", "[///]", "[/-]", "[/?]")
    TIMES = re.compile(r"^\[x\s*(\d+)\]$", re.IGNORECASE)
    NOT_A_WORD = Utterance.NOT_A_WORD                    # fillers, sounds, omitted words, terminators
    PUNCTUATION = ".,;:!?\""

    @property
    def signature(self) -> str:
        """The words that count, as one text, used to find the same utterance said again.

        Returns:
            The counted words, joined with spaces.
        """
        return " ".join(self.words)

    @classmethod
    def read(cls, text: str) -> MainTier:
        """Read a main tier word by word.

        A code such as [/] or [x 3] belongs to the word just before it, or to the whole group in < > just before it.

        Args:
            text: The main-tier text after the speaker code.

        Returns:
            The MainTier with its words, retraced words and codes.
        """
        tier = cls()
        text = Utterance.BULLET.sub(" ", text)
        units: list[tuple[str, bool]] = []      # every word token in order: (word, retraced)
        group_starts: list[int] = []            # open < groups: index of their first word
        last = None                             # the unit just before a code: (first index, last index + 1)
        last_was_group = False
        repeat_at: list[int] = []               # index of every single word marked [/]
        for tok in cls.TOKEN.findall(text):
            if tok == "<":
                group_starts.append(len(units))
                continue
            if tok == ">":
                start = group_starts.pop() if group_starts else len(units)
                last, last_was_group = (start, len(units)), True
                continue
            if tok.startswith("["):
                code = tok.lower()
                if code in cls.RETRACE and last is not None:
                    tier.retrace_codes.append(code)
                    for i in range(*last):
                        units[i] = (units[i][0], True)
                    if code == "[/]" and not last_was_group and last[1] - last[0] == 1:
                        repeat_at.append(last[0])        # checked below, once the next word is known
                elif cls.TIMES.match(code) and last is not None:
                    tier.repeats.append(int(cls.TIMES.match(code).group(1)))
                    if not last_was_group and last[1] - last[0] == 1:
                        tier.single_x = True
                elif code.startswith("[+"):
                    tier.postcodes.append("[+ " + " ".join(code[2:-1].split()) + "]")   # [+imit] = [+ imit]
                continue
            units.append((tok, False))
            last, last_was_group = (len(units) - 1, len(units)), False
        spoken = [(cls._clean(w), r) for w, r in units if cls._is_spoken(w)]
        tier.words = [w for w, r in spoken if not r and w]
        tier.retraced = [w for w, r in spoken if r and w]
        # the same word twice in a row, neither of them retraced (fillers and pauses between them are skipped)
        tier.unmarked = [b for (a, ra), (b, rb) in zip(spoken, spoken[1:]) if a and a == b and not ra and not rb]
        for i in repeat_at:                               # is the [/] word said again right after it?
            if cls._is_spoken(units[i][0]):
                after = next((w for w, _ in units[i + 1:] if cls._is_spoken(w)), None)
                if after is not None and cls._clean(after) == cls._clean(units[i][0]):
                    tier.single_repeat = True
        return tier

    @classmethod
    def _is_spoken(cls, tok: str) -> bool:
        """Check whether a main-tier token is a spoken word.

        Args:
            tok: One token of the main tier (no codes in [ ]).

        Returns:
            True if the token has a letter and is not a filler, sound, omitted word or terminator; False otherwise.
        """
        return not tok.startswith(cls.NOT_A_WORD) and any(ch.isalpha() for ch in tok)

    @classmethod
    def _clean(cls, tok: str) -> str:
        """Make a word ready to compare with other words.

        Args:
            tok: One spoken word of the main tier.

        Returns:
            The word in small letters, without ( ) (so (be)cause is because) and without punctuation at either end.
        """
        return tok.lower().replace("(", "").replace(")", "").strip(cls.PUNCTUATION)


@dataclass
class SampleRepeats:
    """The repetition counts of one sample (one target child in one file)."""

    corpus: str
    child: str
    file: str
    age: float | None
    used: str                        # 'yes', or the reason the analysis does not use the sample
    utterances: int = 0              # usable utterances with a word on %mor (the ones the analysis uses)
    words: int = 0                   # words on %mor in them
    retrace: Counter = field(default_factory=Counter)   # code -> how many
    x_utterances: int = 0            # utterances with at least one [x N]
    unmarked_extra: int = 0          # extra times said: every word said again right after itself with no mark
    unmarked_words: Counter = field(default_factory=Counter)    # word -> how many times it was repeated with no mark
    repeat_previous: int = 0         # same words as the child's previous utterance
    repeat_earlier: int = 0          # same words as any earlier utterance of the child in this sample
    repeat_earlier_2: int = 0        # the same, utterances of 2 or more words
    imitation_marked: int = 0        # with a postcode containing 'imit'
    copy_previous: int = 0           # same words as the previous speaker's utterance
    copy_previous_2: int = 0         # the same, utterances of 2 or more words
    plurals: int = 0
    plurals_in_repeats: int = 0      # plurals in utterances that repeat an earlier one
    morphemes: int = 0
    morphemes_in_repeats: int = 0
    words_in_repeats: int = 0
    mlu_all: float | None = None
    mlu_without_repeats: float | None = None
    postcodes: Counter = field(default_factory=Counter)  # postcode -> utterances with it
    mor_check: Counter = field(default_factory=Counter)  # (code, 'checked' or 'repeated on %mor') -> utterances
    examples: dict = field(default_factory=dict)         # kind -> the first example: (line, utterance, earlier)


class RepetitionCheck:
    """Repetition counts for one corpus: run() reads the corpus, the row methods give the rows of each sheet."""

    EXAMPLES_PER_TYPE = 3            # examples per corpus and type, each from a different file
    UNMARKED_WORDS_SHOWN = 25        # Unmarked repeats sheet: the words repeated most often in each corpus
    MOR_CHECK_CODES = ("[/]", "[x N]", "unmarked")
    MLU = MluMorphemes()

    SUMMARY_HEADER = ["Corpus", "Samples used", "Utterances", "[/] per 100", "[//] per 100",
                      "Other retracing per 100", "Utterances with [x N] per 100", "Unmarked word repeats per 100",
                      "Repeats the child's previous utterance (%)", "Repeats an earlier utterance (%)",
                      "Repeats an earlier utterance, 2+ words (%)", "Marked imitation (%)",
                      "Copies the previous speaker (%)", "Copies the previous speaker, 2+ words (%)",
                      "Plurals in repeated utterances (%)", "Morphemes in repeated utterances (%)"]
    SAMPLE_HEADER = ["Corpus", "Child", "File", "Age (months)", "Used in the analysis", "Utterances", "Words",
                     "Retracing marks", "Utterances with [x N]", "Unmarked word repeats",
                     "Repeats previous (%)", "Repeats earlier (%)", "Copies previous speaker (%)",
                     "Marked imitation", "MLU all", "MLU without repeats",
                     "Plurals per 100 words, all", "Plurals per 100 words, without repeats"]

    # the notes of the About sheet, one note per row (the data folder is added when the file is saved)
    ABOUT = [
        "This file answers: how much do the children repeat, and how is it marked? It describes the data only; it "
        "changes nothing in the analysis.",
        "Utterances: only the target children's utterances that the analysis uses (usable, with a word on %mor). "
        "The Samples sheet has every sample; every other sheet uses only the samples the analysis uses.",
        "Retracing ([/] [//] [///] [/-] [/?]): marks on the main tier for a word or group said and then repeated "
        "([/]), corrected ([//]), reformulated ([///]) or abandoned ([/-]). Per 100 utterances. These marks show "
        "the transcribers' habits as well as the children's speech.",
        "[x N]: a word or group said N times in a row. 'Utterances with [x N]' per 100 utterances.",
        "Unmarked word repeats: a word said again right after itself with no mark (I I want, no no). Every extra "
        "time counts once (no no no = 2). Fillers and pauses between the two words are skipped, and retraced words "
        "do not count (the [/] the is a marked repeat). Only single words, not groups (go away go away is not "
        "counted). Per 100 utterances, so it can be compared with [/] per 100. Some of these are normal words "
        "(bye bye, no no): the Unmarked repeats sheet shows which words they are.",
        "Repeats: an utterance with the same words as the child's previous utterance, or as any earlier utterance "
        "of the child in the same sample. Words are compared on the main tier without codes, punctuation, fillers "
        "and retraced words. Short utterances (yes, no, mommy) repeat naturally, so the share for utterances of 2 "
        "or more words is shown too. Percent of utterances.",
        "Imitation: 'marked' = a postcode containing imit (e.g. [+ imit]). 'Copies the previous speaker' = the same "
        "words as the utterance just before, said by someone else (an adult; in Garvey usually the other child); "
        "found by comparing words, so it does not depend on marking. Percent of utterances.",
        "Plurals / morphemes in repeated utterances: the share of all plurals (counted as MLU counts a plural "
        "ending) and of all MLU morphemes that come from utterances repeating an earlier one.",
        "Samples sheet: MLU with all utterances and without the repeated ones (the first time an utterance is said "
        "is kept), and plurals per 100 words with and without them.",
        "Mor check: utterances with a single word marked [/] and said again right after it (the [/] the), with a "
        "single word marked [x N] (no [x 3]), or with an unmarked word repeat (I I want). 'Repeated on %mor' = "
        "the %mor line has the same word, or the same 2 or 3 words (it's = pron|it aux|be), twice in a row. "
        "Words are compared by their word root only, so intj|no adv|no counts as the same word twice; commas are "
        "skipped. A share near 0 means the word is tagged once (or the retraced word is not tagged), near 100 "
        "that every repeat is tagged. The check looks at the whole utterance, so the doubled word can also be "
        "another word of the same utterance.",
        "Unmarked repeats: the words repeated most often with no mark in each corpus (the first 25): how many "
        "times, their share of all the corpus's unmarked repeats, and how many children repeat them.",
        "Postcodes: every [+ ...] code on the target children's utterances, to see which corpora mark what.",
        "Examples: a few cases of each kind, each from a different file, to check by hand. 'Earlier utterance' "
        "is the utterance that was repeated or copied. They hold utterances and file names: a private working "
        "file.",
    ]

    def __init__(self, corpus: Corpus):
        """Set up the check of one corpus; run() fills in the samples.

        Args:
            corpus: The corpus to check.
        """
        self.corpus = corpus
        self.name = corpus.name
        self.samples: list[SampleRepeats] = []

    def run(self) -> RepetitionCheck:
        """Read every used file of the corpus and count the repetitions of each target child.

        The samples, their ages and whether the analysis uses them come from Corpus.samples(), so they are the same
        samples as in the analysis. Files that cannot be read or have no samples are skipped here (corpora_check.xlsx
        lists them).

        Returns:
            The same RepetitionCheck, now with its counts filled in.
        """
        samples, _ = self.corpus.samples([])
        ChildCodes.register(samples)
        by_key = {(s.file, s.child): s for s in samples}
        used_files, _ = self.corpus.files()
        for f in used_files:
            try:
                chat = ChatFile(f, self.corpus)
            except OSError:
                continue
            if chat.has_asr():
                continue
            utterances = list(chat.utterances())
            for code, key, _ in chat.target_children():
                s = by_key.get((chat.rel, key))
                if s is not None:
                    self.samples.append(self._check_child(chat, utterances, code, s))
        return self

    @staticmethod
    def _counts(u: Utterance) -> bool:
        """Check whether the analysis uses this utterance.

        Args:
            u: One utterance.

        Returns:
            True if the utterance is usable and has at least one word on %mor; False otherwise.
        """
        return u.is_usable() and bool(u.mor) and bool(Measure.words(u))

    def _plurals(self, u: Utterance) -> int:
        """Count the plurals the way MLU counts a plural ending: the plural nouns said with -s (not men or sheep).

        Args:
            u: The utterance.

        Returns:
            The number of plurals (see MluMorphemes.plural_ending_count()).
        """
        return self.MLU.plural_ending_count(u)

    @staticmethod
    def _twice_in_a_row(roots: list[str]) -> bool:
        """Check whether a %mor line has the same word, or the same 2 or 3 words, twice in a row.

        Words are compared by their word root only (intj|no adv|no is the same word twice). Two or three words
        cover words that are more than one item on %mor, e.g. it's = pron|it aux|be.

        Args:
            roots: The word roots of one utterance, in order (no punctuation or commas).

        Returns:
            True if the same words appear twice in a row; False otherwise.
        """
        for k in (1, 2, 3):
            for i in range(len(roots) - 2 * k + 1):
                if roots[i:i + k] == roots[i + k:i + 2 * k]:
                    return True
        return False

    @staticmethod
    def _show(u: Utterance) -> str:
        """Write an utterance with its line number, for the Examples sheet.

        Args:
            u: One utterance.

        Returns:
            The text 'line N: SPEAKER: main tier'.
        """
        return f"line {u.line}: {u.speaker}: {u.text.strip()}"

    def _check_child(self, chat: ChatFile, utterances: list[Utterance], code: str, s: Sample) -> SampleRepeats:
        """Count the repetitions of one target child in one file.

        Args:
            chat: The parsed CHAT file.
            utterances: All utterances of the file, in order.
            code: The child's speaker code.
            s: The child's Sample from Corpus.samples().

        Returns:
            The SampleRepeats of this sample.

        Raises:
            ValueError: If the utterances or words counted here are not the same as in Corpus.samples().
        """
        r = SampleRepeats(self.name, s.child, chat.rel, s.age, s.excluded or "yes")
        first_said: dict[str, Utterance] = {}            # words of an utterance -> where the child first said them
        previous_own: tuple[Utterance, str] | None = None   # the child's previous utterance with words, and its words
        kept: list[Utterance] = []                       # the utterances that do not repeat an earlier one
        used_utts: list[Utterance] = []                  # all the child's utterances that the analysis uses
        before: Utterance | None = None                  # the utterance just before, any speaker
        for u in utterances:
            previous_any, before = before, u
            if u.speaker != code or not self._counts(u):
                continue
            used_utts.append(u)
            tier = MainTier.read(u.text)
            words = Measure.words(u)
            r.utterances += 1
            r.words += len(words)
            morphemes = self.MLU.utterance_morphemes(u)
            plurals = self._plurals(u)
            r.morphemes += morphemes
            r.plurals += plurals

            # ---- marked on the main tier: retracing and [x N] ----
            for c in tier.retrace_codes:
                r.retrace[c] += 1
                if c in ("[/]", "[//]"):
                    self._example(r, c, u)
            if tier.repeats:
                r.x_utterances += 1
                self._example(r, "[x N]", u)

            # ---- not marked: the same word twice in a row ----
            if tier.unmarked:
                r.unmarked_extra += len(tier.unmarked)
                r.unmarked_words.update(tier.unmarked)
                self._example(r, "unmarked word repeat", u)

            # ---- is the repeated word on %mor once or twice? ----
            twice_on_mor = self._twice_in_a_row([w.lemma for w in words])
            for check, found in (("[/]", tier.single_repeat), ("[x N]", tier.single_x),
                                 ("unmarked", bool(tier.unmarked))):
                if found:
                    r.mor_check[(check, "checked")] += 1
                    r.mor_check[(check, "repeated on %mor")] += int(twice_on_mor)

            # ---- postcodes and marked imitation ----
            for p in set(tier.postcodes):
                r.postcodes[p] += 1
            if any("imit" in p for p in tier.postcodes):
                r.imitation_marked += 1
                self._example(r, "marked imitation", u)

            # ---- the same words as an earlier utterance of the child ----
            sig = tier.signature
            if sig and previous_own is not None and sig == previous_own[1]:
                r.repeat_previous += 1
                self._example(r, "repeats the child's previous utterance", u, self._show(previous_own[0]))
            if sig and sig in first_said:
                r.repeat_earlier += 1
                r.plurals_in_repeats += plurals
                r.morphemes_in_repeats += morphemes
                r.words_in_repeats += len(words)
                if len(tier.words) >= 2:
                    r.repeat_earlier_2 += 1
                    self._example(r, "repeats an earlier utterance (2+ words)", u, self._show(first_said[sig]))
            else:
                kept.append(u)
            if sig:
                first_said.setdefault(sig, u)
                previous_own = (u, sig)

            # ---- the same words as the previous speaker ----
            if previous_any is not None and previous_any.speaker != code:
                if sig and sig == MainTier.read(previous_any.text).signature:
                    r.copy_previous += 1
                    if len(tier.words) >= 2:
                        r.copy_previous_2 += 1
                        self._example(r, "copies the previous speaker (2+ words)", u, self._show(previous_any))
        if (r.utterances, r.words) != (s.utterances, s.words):
            raise ValueError(f"{self.name} {chat.rel} (child {s.child}): {r.utterances} utterances and {r.words} "
                             f"words here, but {s.utterances} and {s.words} in Corpus.samples().")
        r.mlu_all = self.MLU.compute(used_utts)
        r.mlu_without_repeats = self.MLU.compute(kept)
        return r

    @staticmethod
    def _example(r: SampleRepeats, kind: str, u: Utterance, earlier: str = "") -> None:
        """Keep the first example of one kind in this sample.

        Args:
            r: The sample's counts.
            kind: The kind of example, e.g. '[/]' or 'marked imitation'.
            u: The utterance.
            earlier: The utterance that was repeated or copied, if there is one.
        """
        r.examples.setdefault(kind, (u.line, f"{u.speaker}: {u.text.strip()}", earlier))

    # ---- rows for each sheet ----
    @property
    def used(self) -> list[SampleRepeats]:
        """The samples the analysis uses.

        Returns:
            A list of the samples marked as used ('yes').
        """
        return [r for r in self.samples if r.used == "yes"]

    @staticmethod
    def _share(part: int, whole: int) -> float | None:
        """Give part as a percentage of whole.

        Args:
            part: The part.
            whole: The whole.

        Returns:
            100 * part / whole rounded to 2 decimals, or None if whole is 0.
        """
        return round(100 * part / whole, 2) if whole else None

    def summary_row(self) -> tuple:
        """Make the row of this corpus for the Summary sheet, from the samples the analysis uses.

        Returns:
            A tuple with one value for each column in SUMMARY_HEADER, in the same order.
        """
        used = self.used
        n = sum(r.utterances for r in used)
        retrace = Counter()
        for r in used:
            retrace.update(r.retrace)
        other_retrace = sum(v for k, v in retrace.items() if k not in ("[/]", "[//]"))
        sh = self._share
        return (self.name, len(used), n,
                sh(retrace["[/]"], n), sh(retrace["[//]"], n), sh(other_retrace, n),
                sh(sum(r.x_utterances for r in used), n),
                sh(sum(r.unmarked_extra for r in used), n),
                sh(sum(r.repeat_previous for r in used), n),
                sh(sum(r.repeat_earlier for r in used), n),
                sh(sum(r.repeat_earlier_2 for r in used), n),
                sh(sum(r.imitation_marked for r in used), n),
                sh(sum(r.copy_previous for r in used), n),
                sh(sum(r.copy_previous_2 for r in used), n),
                sh(sum(r.plurals_in_repeats for r in used), sum(r.plurals for r in used)),
                sh(sum(r.morphemes_in_repeats for r in used), sum(r.morphemes for r in used)))

    def console_line(self) -> str:
        """Make a short summary line of this corpus for the console.

        Returns:
            One line of text with the main numbers of the Summary sheet.
        """
        row = dict(zip(self.SUMMARY_HEADER, self.summary_row()))
        return (f"{self.name:<11} samples used {row['Samples used']:>4}, utterances {row['Utterances']:>6}, "
                f"[/] per 100 {row['[/] per 100']}, unmarked repeats per 100 {row['Unmarked word repeats per 100']}, "
                f"repeats earlier {row['Repeats an earlier utterance (%)']}%, "
                f"copies previous speaker {row['Copies the previous speaker (%)']}%, "
                f"plurals in repeats {row['Plurals in repeated utterances (%)']}%")

    def sample_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Samples sheet.

        Returns:
            A list containing one row per sample, used or not, with one value for each column in SAMPLE_HEADER.
        """
        rows = []
        for r in self.samples:
            n = r.utterances
            rate_all = round(100 * r.plurals / r.words, 2) if r.words else None
            rest_words = r.words - r.words_in_repeats
            rate_kept = round(100 * (r.plurals - r.plurals_in_repeats) / rest_words, 2) if rest_words else None
            rows.append((r.corpus, r.child, r.file, round(r.age, 2) if r.age is not None else None, r.used, n,
                         r.words, sum(r.retrace.values()), r.x_utterances, r.unmarked_extra,
                         self._share(r.repeat_previous, n), self._share(r.repeat_earlier, n),
                         self._share(r.copy_previous, n), r.imitation_marked,
                         round(r.mlu_all, 3) if r.mlu_all is not None else None,
                         round(r.mlu_without_repeats, 3) if r.mlu_without_repeats is not None else None,
                         rate_all, rate_kept))
        return rows

    def unmarked_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Unmarked repeats sheet, from the samples the analysis uses.

        Returns:
            A list containing one row per word, the UNMARKED_WORDS_SHOWN words repeated most often: corpus name,
            word, times repeated with no mark, share of all the corpus's unmarked repeats in percent, and number
            of children who repeat it.
        """
        times = Counter()
        children: dict[str, set] = {}
        for r in self.used:
            times.update(r.unmarked_words)
            for word in r.unmarked_words:
                children.setdefault(word, set()).add(r.child)
        total = sum(times.values())
        return [(self.name, word, n, self._share(n, total), len(children[word]))
                for word, n in times.most_common(self.UNMARKED_WORDS_SHOWN)]

    def postcode_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Postcodes sheet, from the samples the analysis uses.

        Returns:
            A list containing one row per postcode, the most frequent first: corpus name, postcode, number of child
            utterances with it and number of files.
        """
        counts = Counter()
        files: dict[str, set] = {}
        for r in self.used:
            counts.update(r.postcodes)
            for p in r.postcodes:
                files.setdefault(p, set()).add(r.file)
        return [(self.name, p, n, len(files[p])) for p, n in counts.most_common()]

    def mor_check_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Mor check sheet, from the samples the analysis uses.

        Returns:
            A list containing one row per check ([/], [x N] and unmarked): corpus name, check, utterances checked,
            utterances whose %mor has the same items twice in a row, and that share in percent.
        """
        total = Counter()
        for r in self.used:
            total.update(r.mor_check)
        rows = []
        for check in self.MOR_CHECK_CODES:
            checked = total[(check, "checked")]
            twice = total[(check, "repeated on %mor")]
            rows.append((self.name, check, checked, twice, self._share(twice, checked)))
        return rows

    def example_rows(self) -> list[tuple]:
        """Make the rows of this corpus for the Examples sheet, from the samples the analysis uses.

        Returns:
            A list containing at most EXAMPLES_PER_TYPE rows per kind, each from a different file: corpus name,
            kind, file, line, utterance and the earlier utterance (for repeats and copies).
        """
        rows = []
        files: dict[str, set] = {}
        for r in self.used:
            for kind, (line, text, earlier) in r.examples.items():
                taken = files.setdefault(kind, set())
                if len(taken) < self.EXAMPLES_PER_TYPE and r.file not in taken:
                    taken.add(r.file)
                    rows.append((self.name, kind, r.file, line, text, earlier))
        return rows

    @classmethod
    def save_excel(cls, checks: list[RepetitionCheck], data_folder: Path, path: Path) -> None:
        """Write repetitions.xlsx: one sheet per topic, with the rows of every corpus in the order they were read.

        Args:
            checks: The checked corpora, one RepetitionCheck each.
            data_folder: The TrainingData folder, shown on the About sheet.
            path: Where to save the Excel file.
        """
        book = ExcelBook()
        book.add_sheet("Summary", cls.SUMMARY_HEADER, [c.summary_row() for c in checks], max_width=16)
        book.add_sheet("Samples", cls.SAMPLE_HEADER, [r for c in checks for r in c.sample_rows()], max_width=16)
        book.add_sheet("Mor check", ["Corpus", "Check", "Utterances checked", "Repeated on %mor",
                                     "Repeated on %mor (%)"],
                       [r for c in checks for r in c.mor_check_rows()])
        book.add_sheet("Unmarked repeats",
                       ["Corpus", "Word", "Times repeated", "Share of the corpus's unmarked repeats (%)", "Children"],
                       [r for c in checks for r in c.unmarked_rows()], max_width=20)
        book.add_sheet("Postcodes", ["Corpus", "Postcode", "Child utterances", "Files"],
                       [r for c in checks for r in c.postcode_rows()])
        book.add_sheet("Examples", ["Corpus", "Kind", "File", "Line", "Utterance", "Earlier utterance"],
                       [e for c in checks for e in c.example_rows()], max_width=70)
        book.add_sheet("About", ["Note"], [(t,) for t in cls.ABOUT] + [(f"Data folder: {data_folder}",)],
                       max_width=130)
        book.save(path)


def main(base: Path = BASE) -> None:
    """Read every corpus in TrainingData and save repetitions.xlsx in the Results folder.

    Prints one line per corpus.

    Args:
        base: The project folder: the folder above init\\, unless another folder is given when running.
    """
    root = base / "TrainingData"
    results = base / "Results"                  # all program results go here
    out = results / "repetitions.xlsx"
    if not root.is_dir():
        sys.exit(f"Data folder not found: {root}")

    folders, skipped = Corpus.folders(root)
    if skipped:
        print(f"Not used (left out of the project): {', '.join(skipped)}")

    ChildCodes.start(base)                      # no child names in Results: codes (key in Private\child_codes.xlsx)
    checks = []
    for folder in folders:
        check = RepetitionCheck(Corpus(folder)).run()
        print(check.console_line())
        checks.append(check)

    results.mkdir(exist_ok=True)
    try:
        RepetitionCheck.save_excel(checks, root, out)
        ChildCodes.save()
    except PermissionError as e:
        sys.exit(f"Could not save {e.filename}. Close it in Excel and run again.")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else BASE)
