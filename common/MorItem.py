# MorItem.py
"""One %mor item split into its parts: word type, word root (lemma) and features."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MorItem:
    """One %mor item, e.g. 'verb|walk-fin-ind-past-s3' -> pos 'verb', lemma 'walk', features {'fin', 'ind', 'past', 's3'}.

    Items come from Utterance.mor_items(), so they are already in small letters.
    Clitics (it's = pron|it ~ aux|be) were already split into separate items there.
    """

    NOT_WORDS = {"cm", "beg", "end"}     # word types that are not words: cm = comma, beg and end = tag marks ‡ and „

    pos: str                     # word type, e.g. noun, verb, aux, pron ('' for punctuation like . or ?)
    lemma: str                   # word root, e.g. walk for 'walked'
    features: frozenset          # grammar features after the dashes, e.g. past, plur, s3, irr
    bad: bool = False            # True if the item has a | but no word type or no word root (e.g. 'noun|')

    @classmethod
    def parse(cls, item: str) -> MorItem:
        """Split a %mor item into its word type, lemma and grammatical features.
        Items without | are treated as punctuation or terminators.
        Items with | are split into the word type, lemma and features.
        The word type keeps only the part before ':' (pro:sub -> pro).
        An item is marked as bad if its word type or lemma is missing.

        Args:
            item: A lowercase %mor item from Utterance.mor_items().

        Returns:
            A MorItem containing the word type, lemma, grammatical features
            and an indicator of whether the item is malformed.
        """
        if "|" not in item:                          # punctuation and terminators: . ? ! +...
            return cls("", item, frozenset())
        pos, rest = item.split("|", 1)
        lemma, *features = rest.split("-")
        pos = pos.split(":", 1)[0]
        return cls(pos, lemma, frozenset(features), bad=not pos or not lemma)

    @property
    def is_word(self) -> bool:
        """True for a real word; False for punctuation, terminators, commas and bad items (e.g. 'noun|').

        Returns:
            True if the item is a word; False otherwise.
        """
        return bool(self.pos) and self.pos not in self.NOT_WORDS and not self.bad

    def has(self, *features: str) -> bool:
        """True if the item carries all the given features, e.g. has('part', 'pres').

        Args:
            *features: The feature labels to check for.

        Returns:
            True if every requested feature is present; False otherwise.
        """
        return all(f in self.features for f in features)
