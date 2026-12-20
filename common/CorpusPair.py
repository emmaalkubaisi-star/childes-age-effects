# CorpusPair.py
"""One RQ2 comparison: two corpora, the ages they share, and how many children and samples they have there."""
from __future__ import annotations

from common.Age import Age
from common.Sample import Sample


class CorpusPair:
    """Two corpora that differ in one or two named factors, compared only at the ages they share (RQ2).

    It also says how many children and samples remain in each comparison and how they are spread over the ages.

    Which samples count: the included ones, with the same rule as RQ1 (Corpus.samples(): at least 50 usable
    utterances and a known age; known wrong ages already corrected). A sample is one child in one file, so a Garvey
    file gives two.

    Shared ages: the overlap of the two corpora's age ranges, from the older of their youngest ages
    to the younger of their oldest ages. Every included sample inside it is used; nothing is trimmed.
    """

    # (name, first corpus, second corpus, the factor they differ in): the three pairs of the proposal
    PAIRS = (("A", "Manchester", "Wells", "recording situation"),
             ("B", "Gleason", "Garvey", "conversation partner"),
             ("C", "Manchester", "Champaign", "country and place"))
    BAND = 6              # months per age band: half a year (2;06+ = 2;06 to 2;11)

    def __init__(self, name: str, first: str, second: str, factor: str, samples: dict[str, list[Sample]]):
        """One pair of corpora, with the included samples of the two and their shared ages.

        Args:
            name: The pair's letter, e.g. A.
            first: The first corpus name.
            second: The second corpus name.
            factor: The factor the two corpora differ in.
            samples: All samples grouped by corpus name.
        """
        self.name = name
        self.corpora = (first, second)
        self.factor = factor
        # the included samples of the two corpora only
        self.samples = {c: [s for s in samples.get(c, []) if not s.excluded and s.age is not None]
                        for c in self.corpora}
        self.low, self.high = self._overlap()            # the shared ages in months (None, None if there are none)

    @classmethod
    def all(cls, samples: dict[str, list[Sample]]) -> list[CorpusPair]:
        """Create all three predefined corpus comparisons.

        Args:
            samples: All samples grouped by corpus name.

        Returns:
            A list of CorpusPair objects for comparisons A, B and C.
        """
        return [cls(name, first, second, factor, samples) for name, first, second, factor in cls.PAIRS]

    # ---- the shared ages ----
    def _overlap(self) -> tuple[float | None, float | None]:
        """Find the age range shared by the two corpora.

        The lower limit is the older of the two youngest ages, and the upper limit is the younger of the two
        oldest ages.

        Returns:
            A tuple containing the lower and upper ages in months,
            or (None, None) if either corpus has no included samples or their age ranges do not overlap.
        """
        if any(not self.samples[c] for c in self.corpora):
            return None, None                            # a corpus with no included samples: nothing is shared
        low = max(min(s.age for s in self.samples[c]) for c in self.corpora)
        high = min(max(s.age for s in self.samples[c]) for c in self.corpora)
        return (low, high) if low <= high else (None, None)

    @classmethod
    def band_of(cls, age: float) -> int:
        """Find the first month of the six-month age band containing an age.

        Args:
            age: The child's age in months.

        Returns:
            The first month of the age band (e.g. 31.4 months belongs to the band starting at 30 months).
        """
        return int(age) // cls.BAND * cls.BAND

    def bands(self) -> list[int]:
        """The six-month age bands of the shared ages (the first and last band can reach past them).

        Returns:
            The first month of each band; an empty list if there are no shared ages.
        """
        if self.low is None:
            return []
        return list(range(self.band_of(self.low), self.band_of(self.high) + 1, self.BAND))

    def used(self, corpus: str, band: int | None = None) -> list[Sample]:
        """The included samples of one corpus inside the shared ages, or only those in one age band.

        Args:
            corpus: One of the two corpora of the pair.
            band: The first month of an age band, or None for all the shared ages.

        Returns:
            The samples (an empty list if there are no shared ages).
        """
        if self.low is None:
            return []
        return [s for s in self.samples[corpus] if self.low <= s.age <= self.high
                and (band is None or self.band_of(s.age) == band)]

    def children(self, corpus: str, band: int | None = None) -> int:
        """Count the children of one corpus inside the shared ages, or only those in one age band.

        Args:
            corpus: One of the two corpora of the pair.
            band: The first month of an age band, or None for all the shared ages.

        Returns:
            The number of children.
        """
        return len({s.child for s in self.used(corpus, band)})

    @property
    def range_text(self) -> str:
        """Format the shared age range as y;mm–y;mm using whole months rounded down.

        Returns:
            The shared age range as text, or 'no shared ages' if the corpora have no overlapping age range.
        """
        return "no shared ages" if self.low is None else f"{Age.fmt(self.low)}–{Age.fmt(self.high)}"

    # ---- rows for the Excel file and the console ----
    def summary_rows(self) -> list[tuple]:
        """Create summary rows showing the children and samples of each corpus within the shared age range.

        Returns:
            A list containing one row per corpus, with the comparison identifier, factor, corpus name,
            shared age range, number of children and number of samples.
        """
        return [(self.name, self.factor, c, self.range_text, self.children(c), len(self.used(c)))
                for c in self.corpora]

    def band_rows(self) -> list[tuple]:
        """Create rows showing the children and samples in each shared six-month age band.

        Returns:
            A list containing one row per age band, with the comparison identifier, age band, band start month,
            and for each of the two corpora its name and its child and sample counts.
        """
        first, second = self.corpora
        return [(self.name, f"{Age.fmt(band)}+", band, first, self.children(first, band), len(self.used(first, band)),
                 second, self.children(second, band), len(self.used(second, band)))
                for band in self.bands()]

    def console_line(self) -> str:
        """Format the comparison summary for display in the console.

        Returns:
            A text line showing the comparison identifier, both corpus names, shared age range,
            and number of children and samples in each corpus.
        """
        parts = [f"{c} {self.children(c)} children / {len(self.used(c))} samples" for c in self.corpora]
        return f"Pair {self.name} ({' vs '.join(self.corpora)}): shared ages {self.range_text}, {', '.join(parts)}"
