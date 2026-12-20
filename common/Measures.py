# Measures.py
"""The measures: Measure is the parent class, and each measure is one small class that inherits from it."""
from __future__ import annotations

from common.MainTierWords import MainTierWords
from common.MorItem import MorItem
from common.Utterance import Utterance


class Measure:
    """One child language measure, computed from one sample (one child in one file).

    A new measure is a new small class that inherits from Measure and fills in name, label and compute(); then it
    is added to MEASURES in main-rq1.py. MLU and NDW are in this file; the 8 grammatical forms are in
    GrammaticalMeasures.py, next to this file.
    """

    name = ""            # short name used in Excel columns, e.g. MLU
    label = ""           # longer name for plots and tables

    def compute(self, utterances: list[Utterance]) -> float | None:
        """Compute the measure for one sample. Every measure must override this.

        Args:
            utterances: The child's usable utterances that have %mor, in order.

        Returns:
            The value, or None if it cannot be computed for this sample.
        """
        raise NotImplementedError

    @staticmethod
    def words(utt: Utterance) -> list[MorItem]:
        """The real words of one utterance from its %mor tier.

        Args:
            utt: The utterance.

        Returns:
            Its words as MorItems (no punctuation, terminators, commas or bad items).
        """
        return [w for w in (MorItem.parse(i) for i in utt.mor_items()) if w.is_word]


class MluMorphemes(Measure):
    """MLU in morphemes from %mor = all morphemes / number of utterances (a plain morpheme count, not Brown's MLU
    and not SALT's MLU).

    Every usable utterance of the sample counts (see Utterance.is_usable), including repeated ones.

    How morphemes are counted, the usual way (as CLAN's MLU does):
    the word itself is 1, and each REGULAR ending that the child said adds 1. Irregular forms count as 1 (went,
    children, feet, better), because the ending is not a separate piece of the word. Clitics (it's, don't,
    daddy's) are separate %mor items, so they already add 1 each.
    An ending counts only when the child said it, so the tag on %mor is not enough: the spoken word on the main tier
    must have the ending (see MainTierWords.has_ending()). A sound in ( ) was not said: dog(s), walk(ed), run(s),
    go(ing) and big(ger) are 1 morpheme. A part of the ending is enough: goin(g) has the -ing. A word with a
    replacement is looked at as said: 'he walk [: walked]' is 2 morphemes. gonna (%mor: going to) has no -ing.
    Rules on the %mor features (the tagger's labels) and the spoken word:
      +1 plural -s        noun or propn with plur, when the child said the word with -s (dogs, mans; not men,
                          pence, sheep, dog(s)). Never for NOT_PLURAL (upstairs).
      +1 past -ed         verb or aux with past and NOT irr (covers walked as past and as participle), said with
                          the -d: walked, walk(e)d; not walk(ed), need(ed), learnt
      +1 3rd person -s    verb (not aux) with fin + pres + s3, except be/have/do (is, has, does are irregular),
                          said with the -s: runs; not run(s)
      +1 -ing             verb or aux with part + pres (progressive), or a verb with ger, said with the -ing: running,
                          goin(g); not go(ing), sing(ing), gonna. Not on nouns: the tagger adds ger to any noun ending
                          in -ing (thing, ceiling).
      +1 -er / -est       adj with cmp or sup, unless the root is in IRREGULAR_DEGREE (better, worse, more ...), said
                          with the -er or -est: bigger, biggest, bigges(t); not big(ger)
    If the spoken words cannot be paired with %mor (very rare), the tags decide alone, and a plural noun gets the
    ending unless its root is in NO_PLURAL_ENDING.
    Not counted: derivational endings (-ly, -ness), because %mor does not mark them.
    """

    name = "MLU"
    label = "MLU (morphemes)"

    # words the tagger marks as plural nouns that are not plurals at all: never a plural ending
    NOT_PLURAL = {"upstairs", "downstairs"}
    # zero plurals (sheep), irregular plurals (children, feet) and nouns the tagger wrongly marks plural;
    # used only when the spoken words cannot be paired with %mor (see words_and_spoken())
    NO_PLURAL_ENDING = {"sheep", "fish", "deer", "moose", "child", "man", "woman", "person", "people",
                        "foot", "tooth", "mouse", "goose", "ox", "louse", "die", "upstairs", "downstairs"}
    # comparatives and superlatives with no -er / -est ending: better, worse ... come with the root of the plain form
    # (good, bad ...); more, most, less and least come with their own root and the cmp or sup feature
    IRREGULAR_DEGREE = {"good", "bad", "well", "far", "much", "many", "little", "ill", "more", "most", "less", "least"}
    NO_S3_ENDING = {"be", "have", "do"}               # is, has, does: irregular, so 1 morpheme
    # how each ending is written at the end of the spoken word (see MainTierWords.has_ending()); bigges(t): the t is
    # not said but the rest of -est is
    SAID = {"past": ("d",), "s3": ("s",), "ing": ("ing",), "cmp": ("r",), "sup": ("st", "es")}

    def compute(self, utterances: list[Utterance]) -> float | None:
        """Calculate MLU in morphemes for one sample.
        Utterances with no words on %mor are skipped.

        Args:
            utterances: The child's usable utterances with %mor, in order.

        Returns:
            MLU in morphemes as a float, or None if no utterances contain words.
        """
        lengths = [self.utterance_morphemes(u) for u in utterances]
        lengths = [n for n in lengths if n > 0]           # an utterance with no words on %mor is skipped
        return sum(lengths) / len(lengths) if lengths else None

    def utterance_morphemes(self, u: Utterance) -> int:
        """Count the morphemes of one utterance: the sum of morphemes() over its words on %mor.

        Args:
            u: The utterance.

        Returns:
            The number of morphemes in the utterance (0 if it has no words on %mor).
        """
        return sum(self.morphemes(w, spoken) for w, spoken in self.words_and_spoken(u))

    def plural_ending_count(self, u: Utterance) -> int:
        """Count the plural endings of one utterance, the way MLU counts them (dogs yes; men, sheep no).

        Args:
            u: The utterance.

        Returns:
            The number of plural nouns that get a plural ending (+1 morpheme).
        """
        return sum(1 for w, spoken in self.words_and_spoken(u) if self.plural_ending(w, spoken))

    def words_and_spoken(self, u: Utterance) -> list[tuple[MorItem, str | None]]:
        """Pair each word on %mor with the word the child said (see MainTierWords.items()).

        Args:
            u: The utterance.

        Returns:
            A list of (word on %mor, spoken word without CHAT marks), in %mor order. The spoken word is None for every
            word if the spoken words cannot be paired with %mor.
        """
        words = self.words(u)
        items = MainTierWords.items(u)
        if items is None or [w for _, w in items] != words:   # the same %mor items, so a mismatch cannot happen,
            return [(w, None) for w in words]                 # but never guess
        return [(w, spoken) for spoken, w in items]

    def plural_ending(self, w: MorItem, spoken: str | None) -> bool:
        """Whether a word gets the plural ending (+1 morpheme).

        For a word with ' (children's, dogs') the part before ' is looked at, so the possessive 's is not taken for a
        plural.

        Args:
            w: One word on %mor.
            spoken: The word the child said; None if not known (then NO_PLURAL_ENDING decides).

        Returns:
            True for a plural noun with the ending; never for NOT_PLURAL; False otherwise.
        """
        if not self.is_plural(w) or w.lemma in self.NOT_PLURAL:
            return False
        if spoken is None:
            return w.lemma not in self.NO_PLURAL_ENDING
        return spoken.split("'")[0].endswith("s")

    @staticmethod
    def is_plural(w: MorItem) -> bool:
        """Check whether a %mor word is a noun or proper noun tagged plural.

        Args:
            w: One word on %mor.

        Returns:
            True for a noun or propn with plur; False otherwise.
        """
        return w.pos in ("noun", "propn") and w.has("plur")

    def said(self, ending: str, w: MorItem, spoken: str | None) -> bool:
        """Whether the child said an ending that the tag on %mor shows (see SAID and MainTierWords.has_ending()).

        Args:
            ending: The ending, a key of SAID, e.g. 'past'.
            w: One word on %mor.
            spoken: The word the child said; None if not known (then the tag decides alone).

        Returns:
            True if the ending was said, or if spoken is None; False otherwise.
        """
        return spoken is None or MainTierWords.has_ending(spoken, w.lemma, *self.SAID[ending])

    def morphemes(self, w: MorItem, spoken: str | None = None) -> int:
        """Count the morphemes in one word using its %mor features and the word the child said.
        Starts with one morpheme and adds one for each regular ending that the child said:
        plural -s, past -ed, third-person singular -s, -ing, or comparative -er and superlative -est.
        Irregular forms and roots listed in the exception sets do not receive the corresponding extra morpheme.

        Args:
            w: A MorItem representing a word, with its word type, lemma and grammatical features.
            spoken: The word the child said, without CHAT marks (see words_and_spoken()); None if not known, then the
                tags decide alone and the root decides for plurals (NO_PLURAL_ENDING).

        Returns:
            The number of morphemes in the word.
        """
        n = 1
        if self.plural_ending(w, spoken):
            n += 1                                                     # dog-s
        if w.pos in ("verb", "aux") and w.has("past") and not w.has("irr") and self.said("past", w, spoken):
            n += 1                                                     # walk-ed
        if (w.pos == "verb" and w.has("fin", "pres", "s3") and w.lemma not in self.NO_S3_ENDING
                and self.said("s3", w, spoken)):
            n += 1                                                     # run-s
        if (((w.pos in ("verb", "aux") and w.has("part", "pres")) or (w.pos == "verb" and w.has("ger")))
                and self.said("ing", w, spoken)):
            n += 1                                                     # run-ing
        if w.pos == "adj" and w.lemma not in self.IRREGULAR_DEGREE and (
                (w.has("cmp") and self.said("cmp", w, spoken)) or (w.has("sup") and self.said("sup", w, spoken))):
            n += 1                                                     # big-er, big-est
        return n


class Ndw(Measure):
    """NDW: number of different word roots in the first FIRST_N words of the sample.

    Words are taken in order from all the child's usable utterances, until FIRST_N words are reached
    (the last utterance may be cut in the middle). Word = a word on the %mor tier, so a clitic counts as
    its own word (it's = it + 's). Word root = the lemma, so dog and dogs, or play and played, are one
    word, and the word type is ignored (play as a noun and as a verb is one word).
    A sample with fewer than FIRST_N words gets no NDW (None).
    """

    name = "NDW"
    label = "NDW (different words, first 100 words)"
    # the same number of words for every sample
    FIRST_N = 100

    def compute(self, utterances: list[Utterance]) -> float | None:
        """Calculate the number of different word roots among the first FIRST_N words.

        Words are collected in utterance order, and only the first FIRST_N words are counted.

        Args:
            utterances: The child's usable utterances with %mor, in order.

        Returns:
            The number of different word roots as a float, or None if the sample contains fewer than FIRST_N words.
        """
        roots: list[str] = []
        for u in utterances:
            roots += [w.lemma for w in self.words(u)]
            if len(roots) >= self.FIRST_N:
                return float(len(set(roots[:self.FIRST_N])))
        return None                                       # fewer than FIRST_N words in the whole sample
