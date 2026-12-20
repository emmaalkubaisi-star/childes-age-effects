# Utterance.py
"""One utterance in a .cha file: who said it, the main-tier text, where it is in the file, its %mor and %gra tiers."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Utterance:
    """One main-tier line (e.g. *CHI: ...) together with its %mor and %gra tiers, if it has them."""

    # these four are rules, not fields (no type annotation, so the dataclass leaves them out)
    # unintelligible or untranscribed: leave these out. Any case (XXX too).
    UNCLEAR = re.compile(r"\b(xxx|yyy|www)\b", re.IGNORECASE)
    BRACKETS = re.compile(r"\[[^\]]*\]")            # [: dad], [*], [/], [=! cries] ...
    BULLET = re.compile(r"\x15[^\x15]*\x15")        # media time codes
    NOT_A_WORD = ("&", "0", "+")                    # fillers/sounds/fragments, no speech or omitted word, terminators

    speaker: str                 # speaker code without * and :, e.g. CHI
    text: str                    # main-tier text after the speaker code
    line: int                    # line number in the .cha file (1 = first line), so it can be found by hand
    mor: str | None = None       # the %mor tier text (after "%mor:"), None if the utterance has no %mor
    gra: str | None = None       # the %gra tier text (after "%gra:"), None if the utterance has no %gra

    def is_usable(self) -> bool:
        """True if the utterance contains at least one spoken word and no unclear speech.
        Excludes utterances containing xxx, yyy or www, regardless of case.
        Ignores bracketed CHAT codes and media time codes when checking for spoken words.
        Fillers, sounds, fragments, omitted words, and punctuation alone do not count as spoken words.

        Returns:
            True if the utterance is usable; False otherwise.
        """
        if self.UNCLEAR.search(self.text):
            return False
        text = self.BULLET.sub(" ", self.BRACKETS.sub(" ", self.text))
        for tok in text.split():
            tok = tok.lstrip("<")
            if not tok.startswith(self.NOT_A_WORD) and any(ch.isalpha() for ch in tok):
                return True
        return False

    def mor_items(self) -> list[str]:
        """Get the morphological items from the %mor tier.
        Splits items joined by ~ into separate items and converts all items to lowercase.
        The word type before | is preserved, so different word types remain distinguishable.

        Returns:
            A list of lowercase morphological items, or an empty list if the utterance has no %mor tier.
        """
        if not self.mor:
            return []
        return [part.lower() for tok in self.mor.split() for part in tok.split("~")]

    def gra_relations(self) -> list[str]:
        """The grammatical relation of each %gra item (3|2|NSUBJ gives 'nsubj'), in small letters, with ':' written as
        '-' (AUX:PASS and AUX-PASS are both aux-pass).

        Returns:
            One relation per %gra item, in the order of mor_items(); an empty list if the utterance has no %gra tier.
        """
        if not self.gra:
            return []
        return [item.split("|")[-1].lower().replace(":", "-") for item in self.gra.split()]

    def main_words(self) -> list[str]:
        """Get the words from the main tier, excluding bracketed CHAT codes and tokens starting with &.

        Returns:
            The main-tier tokens (words, but also punctuation and terminators such as '.' or '+...').
        """
        return [tok for tok in self.BRACKETS.sub(" ", self.text).split() if not tok.startswith("&")]
