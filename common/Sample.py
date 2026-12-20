# Sample.py
"""One sample = one target child in one file, with its measures."""
from __future__ import annotations

from dataclasses import dataclass, field


# A data class (a record): it only stores one sample's values. Corpus.samples() fills it; other classes only read it.
@dataclass
class Sample:
    """One target child in one file. Garvey files have two target children, so one file gives two samples."""

    corpus: str
    child: str                  # child key from Corpus.child_key (unique inside the corpus)
    file: str                   # file path inside the corpus folder, e.g. Anne\011007.cha
    age: float | None      # age in months (see Age.py)
    utterances: int             # usable utterances with at least one word on %mor (see Corpus.samples)
    measures: dict = field(default_factory=dict)   # measure name -> value, e.g. {'MLU': 2.31, 'NDW': 61.0}
    words: int = 0              # words (on %mor) in all usable utterances; NDW needs at least 100
    excluded: str = ""          # why the sample is left out of RQ1 ('' = used)
    # data quality counts, shown in Excel, sheet Samples:
    no_mor: int = 0             # usable utterances with NO %mor tier: not in the sample
    no_words: int = 0           # usable utterances whose %mor has no word (only punctuation): not in the sample
    bad_items: int = 0          # %mor items with a | but no word type or no root (e.g. 'noun|'): not counted as words
    sex: str = ""  # the child's sex as written in @ID, in small letters ('female', 'male'; '' if not given)

    @property
    def child_id(self) -> str:
        """Corpus + child, so that Manchester John and Gleason john stay two children.

        Returns:
            'corpus:child', e.g. 'Gleason:john'.
        """
        return f"{self.corpus}:{self.child}"

    @property
    def folder(self) -> str:
        """The folder the file is in, e.g. Mother or Father in Gleason ('' if the file is at the top).

        Returns:
            The folder name, or '' if the file is at the top of the corpus folder.
        """
        parts = self.file.replace("/", "\\").split("\\")
        return parts[-2] if len(parts) > 1 else ""
