# ChatFile.py
"""One .cha transcript, with continuation lines already joined."""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from common.Age import Age
from common.Utterance import Utterance

if TYPE_CHECKING:          # only for the type hint: Corpus.py imports this file, to prevent triggering the circular import
    from common.Corpus import Corpus


class ChatFile:
    """One .cha transcript, with continuation lines already joined."""

    # machine transcription: batchalign3 writes "asr: ...", older Batchalign writes "ASR Engine rev"
    ASR = re.compile(r"\basr\b", re.I)  # re.I makes the matching case-insensitive
    # @Comment lines that name the tool that made %mor (Batchalign) or an older MOR program
    TAGGER = re.compile(r"batchalign|morphotag|\bMOR\b", re.I)
    # the run date and time zone in a tool comment, e.g. 2026-09-09T21:20:17Z or 2026-05-07T06:55:50-04:00.
    # It is left out so that files tagged in the same run with the same tool are grouped together.
    TIMESTAMP = re.compile(r"\d{4}-\d\d-\d\dT[\d:]+(?:Z|[+-]\d\d:\d\d)?")

    def __init__(self, path: Path, corpus: Corpus):
        """Read one .cha file and join its continuation lines.

        Args:
            path: The path of the .cha file.
            corpus: The corpus the file belongs to.
        """
        self.path = path
        self.corpus = corpus
        self.rel = str(path.relative_to(corpus.folder))
        # may raise OSError; the caller catches it and lists the file under File problems
        text, self.bad_places = self.read_text(path)
        self.lines, self.line_numbers = self.logical_lines(text)

    @staticmethod
    def read_text(path: Path) -> tuple[str, int]:
        """Read a CHAT file as UTF-8 text.
        Reads the file strictly first. If decoding fails, reads it again with replacement characters and counts the invalid UTF-8 places.
        Args:
            path: Path to the CHAT file.
        Returns:
            A tuple containing the decoded file text and the number of invalid UTF-8 places found.
            The count is zero if decoding succeeds without errors.
        Raises:
            OSError: If the file cannot be read.
        """
        raw = path.read_bytes()
        try:
            return raw.decode("utf-8"), 0
        except UnicodeDecodeError:
            replaced = raw.decode("utf-8", errors="replace")
            dropped = raw.decode("utf-8", errors="ignore")          # same text without the bad places
            return replaced, replaced.count("\ufffd") - dropped.count("\ufffd") # replacement character is ufffd

    @staticmethod
    def logical_lines(text: str) -> tuple[list[str], list[int]]:
        """Join CHAT continuation lines onto the lines they continue.
        Continuation lines start with a tab. Each continuation line is joined to the preceding logical line with a space.
        Also gives the line number in the file where each joined line starts (1 = first line).
        Args:
            text: Complete text of the CHAT file.
        Returns:
            A tuple containing:
                - A list of logical lines after continuation lines are joined.
                - A list of original file line numbers where each logical line starts, using 1 as the first line number.
        """
        out: list[str] = []
        numbers: list[int] = []
        for number, line in enumerate(text.splitlines(), 1):
            if line.startswith("\t") and out:
                out[-1] += " " + line.strip()
            else:
                out.append(line)
                numbers.append(number)
        return out, numbers

    def has_mor(self) -> bool:
        """Check whether the transcript contains a %mor tier.
        Returns:
            True if at least one logical line starts with '%mor:', otherwise False.
        """
        return any(line.startswith("%mor:") for line in self.lines)

    def has_asr(self) -> bool:
        """True if a @Comment says the file was made by speech recognition (machine transcription).
        Returns:
            True if a @Comment line contains an ASR marker, otherwise False.
        """
        return any(line.startswith("@Comment:") and self.ASR.search(line) for line in self.lines)

    def mor_tokens(self):
        """Yield the %mor tokens of all speakers; items joined by '~' are split apart.

        Yields:
            One token at a time, e.g. 'pron|it', 'aux|be', 'adj|big', '.' from '%mor: pron|it~aux|be adj|big .'.
        """
        for line in self.lines:
            if line.startswith("%mor:"):
                for tok in line[5:].split():
                    yield from tok.split("~")

    def utterances(self):
        """Yield utterances in the order they appear in the transcript.
        Each main tier starts a new utterance.
        Its %mor and %gra tiers are attached to that utterance.
        Header lines beginning with '@' end the current utterance.
        Yields:
            Utterance objects containing the speaker code, main-tier text,
            original line number, and the %mor and %gra tiers when available.
        Example output:
            CHI   I want a cookie.    pron|I verb|want det|a noun|cookie .
            MOT   You want a cookie?  pron|you verb|want det|a noun|cookie ?
            CHI   yes                 intj|yes
        """
        current = None
        for line, number in zip(self.lines, self.line_numbers):
            if line.startswith("*"):                       # a * starts a new utterance
                if current is not None:
                    yield current
                code, _, text = line[1:].partition(":")     # example *CHI:
                current = Utterance(code, text, number)
            elif line.startswith("%mor:") and current is not None:
                current.mor = line[5:]                     # the %mor tier belongs to the main tier above it
            elif line.startswith("%gra:") and current is not None:
                current.gra = line[5:]                     # so does the %gra tier
            elif line.startswith("@") and current is not None:
                yield current                              # a header line (@G, @Situation ...) ends the utterance
                current = None
        if current is not None:
            yield current

    def target_children(self) -> list[tuple[str, str, float | None]]:
        """Identify target children and their ages in the transcript.
        Reads @ID lines, identifies speakers marked as Target_Child,
        and determines each child's key and age.
        If a speaker has multiple Target_Child @ID lines, only the first is used.
        If the age is missing or invalid, the corpus folder age (Champaign only) is used when available.
        Returns:
            A list of tuples, each containing:
                - Speaker code (str).
                - Child key used to identify the child within the corpus (str).
                - Age in months (float), or None if unavailable.
        Example output (a Garvey file, amyann.cha, with two target children; the second code and both ages
        are made up):
            [
            ("CHI", "AMY", 40.0),
            ("ANN", "ANN", 41.5)
            ]
        """
        out = []
        seen = set()
        for line in self.lines:
            if not line.startswith("@ID:"):                                     # Keep only @ID: lines
                continue
            fld = [x.strip() for x in line[4:].split("|")]                      # Split the ID line into fields
            if len(fld) < 8 or "Target_Child" not in fld[7] or fld[2] in seen:
                continue
            code, age = fld[2], Age.months(fld[3])                              # Extract the speaker code and convert the age
            seen.add(code)
            key = self.corpus.child_key(self.path, code)                        # Determine the child's key
            if age is None:
                age = self.corpus.folder_age(self.path)
            out.append((code, key, age))
        return out

    def id_age_text(self, code: str) -> str | None:
        """Retrieve the original age field from a target child's @ID line.
        Returns the age exactly as written in the file, without converting it to months.
        Use three conditions:
            - There are at least eight fields.
            - The participant is marked as Target_Child.
            - The speaker code matches the given code (e.g. "CHI").
        Args:
            code: Speaker code of the target child.
        Returns:
            The original age field as a string, or None if no matching
            @ID line is found.
        """
        for line in self.lines:
            if line.startswith("@ID:"):
                fld = [x.strip() for x in line[4:].split("|")]
                if len(fld) >= 8 and "Target_Child" in fld[7] and fld[2] == code:
                    return fld[3]
        return None

    def id_sex(self, code: str) -> str:
        """Retrieve the sex field of a target child's @ID line (the fifth field, e.g. 'female').
        Uses the same three conditions as id_age_text().

        Args:
            code: Speaker code of the target child.

        Returns:
            The sex field in small letters, or '' if it is empty or no matching @ID line is found.
        """
        for line in self.lines:
            if line.startswith("@ID:"):
                fld = [x.strip() for x in line[4:].split("|")]
                if len(fld) >= 8 and "Target_Child" in fld[7] and fld[2] == code:
                    return fld[4].lower()
        return ""

    def tagging_tool(self) -> str | None:
        """Find the newest tagging tool named in this file's @Comment lines: the one with the latest run date.

        A file that was tagged again keeps the comments of its earlier runs, so only the newest comment says how its
        %mor and %gra were made. A comment with no run date counts as older than any comment with one; if no comment
        has a date, the first one in the file is taken.

        Returns:
            The tool without its run date (first 90 characters), e.g.
            'batchalign3 8e6fa18 | morphosyntax: stanza:1.12.2:noretok:native-mwt9', or None if no @Comment line
            names a tagging tool.
        """
        newest, newest_time = None, None
        for line in self.lines:
            if line.startswith("@Comment:") and self.TAGGER.search(line):
                tool = self.TIMESTAMP.sub("", line[9:]).strip()
                tool = re.sub(r"\s*\|\s*(\]?)$", r"\1", tool)[:90]   # drop the empty "| " left where the date was
                time = self.run_time(line)
                if newest is None or (time is not None and (newest_time is None or time > newest_time)):
                    newest, newest_time = tool, time
        return newest

    @classmethod
    def run_time(cls, line: str) -> datetime | None:
        """Read the run date and time in a tool comment, so that comments from different time zones can be compared.

        Args:
            line: One @Comment line.

        Returns:
            The run date and time in UTC, or None if the line has no run date or it is not a valid date.
        """
        found = cls.TIMESTAMP.search(line)
        if not found:
            return None
        try:
            time = datetime.fromisoformat(found.group().replace("Z", "+00:00"))
        except ValueError:                                  # e.g. a month 13: treat it as no date
            return None
        return time.astimezone(timezone.utc) if time.tzinfo else time.replace(tzinfo=timezone.utc)
