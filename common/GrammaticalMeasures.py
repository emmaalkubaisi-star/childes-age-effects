# GrammaticalMeasures.py
"""The 8 grammatical forms: how often the child uses each form, per 100 words (and one form for a check only)."""
from __future__ import annotations

from common.MainTierWords import MainTierWords
from common.Measures import Measure, MluMorphemes, Ndw
from common.MorItem import MorItem
from common.Utterance import Utterance


class GrammaticalForm(Measure):
    """Parent class of the 8 grammatical forms. Each form is a small class that fills in name, label and uses().

    The value of a sample = all uses of the form ÷ all words of the sample × 100, so uses per 100 words.
    Words = the words on %mor of the sample's usable utterances, the same words as NDW. A sample with
    fewer than MIN_WORDS words gets no value (None), as for NDW, so the forms use exactly the same samples as NDW.
    Every use counts, also a word or an utterance said again.
    A form measures whether the child uses the form, not which form: regular and irregular past forms both count.
    The plural is plural -s only (dogs, not men), as KIDEVAL's -PL.
    """

    MIN_WORDS = Ndw.FIRST_N              # 100 words, as for NDW

    def compute(self, utterances: list[Utterance]) -> float | None:
        """Calculate how often the child uses the form in one sample.

        Args:
            utterances: The child's usable utterances with %mor, in order.

        Returns:
            Uses per 100 words, or None if the sample has fewer than MIN_WORDS words.
        """
        uses = words = 0
        for u in utterances:
            items = self.words(u)
            words += len(items)
            uses += self.uses(u, items)
        if words < self.MIN_WORDS:
            return None
        return 100 * uses / words

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the uses of the form in one utterance. Every form must override this.

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of uses of the form in the utterance.
        """
        raise NotImplementedError

    @staticmethod
    def all() -> list[GrammaticalForm]:
        """Make one of each of the 8 forms.

        Returns:
            A list with the 8 forms, in the order of the proposal.
        """
        return [Plural(), Possessive(), Progressive(), PastTense(), ThirdPersonS(), Articles(), Copula(), Auxiliary()]

    @classmethod
    def names(cls) -> set[str]:
        """Get the names of the 8 forms.

        Returns:
            The names, e.g. 'Plural' (the Excel column names).
        """
        return {form.name for form in cls.all()}

    @staticmethod
    def checks() -> list[GrammaticalForm]:
        """Make one of each form that is counted only for a check, not as one of the 8 forms of RQ1.

        Returns:
            A list with the check forms: PossessiveWithPronouns (the possessive check in RQ1Analysis).
        """
        return [PossessiveWithPronouns()]

    @classmethod
    def rate_names(cls) -> set[str]:
        """Get the names of every measure that is a rate per 100 words: the 8 forms and the check forms.

        Returns:
            The names, e.g. 'Plural' and 'Possessive + pronouns'.
        """
        return cls.names() | {form.name for form in cls.checks()}

    @staticmethod
    def with_relations(u: Utterance) -> list[tuple[MorItem, str]] | None:
        """Pair each word on %mor with its grammatical relation on %gra.

        Args:
            u: The utterance.

        Returns:
            A list of (word, relation) for the words of the utterance (no punctuation, no commas), e.g.
            (aux|be, 'cop'); or None if the utterance has no %gra tier or %gra does not have one item for each
            %mor item.
        """
        items = [MorItem.parse(i) for i in u.mor_items()]
        relations = u.gra_relations()
        if len(relations) != len(items):
            return None
        return [(w, r) for w, r in zip(items, relations) if w.is_word]


class Plural(GrammaticalForm):
    """Plural -s: a noun or proper noun tagged plural that the child said with -s (dogs, boxes, mans [: men]).

    The same rule as the plural ending in MLU (MluMorphemes.plural_ending_count()) and as KIDEVAL's -PL, the regular
    plural. An irregular plural (men, feet, pence, children) or a zero plural (sheep) is tagged plural on %mor like
    dogs, but the child does not say an -s, so it is not counted. For a word with ' (dogs', children's) the part
    before ' is looked at, so the possessive 's is not taken for a plural.
    Not counted: MluMorphemes.NOT_PLURAL, words the tagger marks as plural nouns that are not plurals (upstairs,
    downstairs). If the spoken words do not match the %mor items (very rare), the word root decides: every plural
    noun counts unless its root is in MluMorphemes.NO_PLURAL_ENDING (sheep, man, foot ...).
    """

    name = "Plural"
    label = "Plural -s (uses per 100 words)"
    MLU = MluMorphemes()                 # its plural rule is used, so Plural and MLU always agree on what a plural is

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the plural -s nouns of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words() (MLU's rule reads the same words itself).

        Returns:
            The number of plural nouns said with -s in the utterance.
        """
        return self.MLU.plural_ending_count(u)


class Possessive(GrammaticalForm):
    """Possessive 's: the clitic part|s, as in Mummy's (noun|mummy~part|s).

    A possessive said without 's (Mummy shoe) cannot be found on %mor, and possessive pronouns (my, mine) are not
    counted: the form is Brown's possessive 's. The possessive check counts them (PossessiveWithPronouns).
    """

    name = "Possessive"
    label = "Possessive 's (uses per 100 words)"

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the possessive 's of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of possessive 's in the utterance.
        """
        return sum(1 for w in words if w.pos == "part" and w.lemma == "s")


class PossessiveWithPronouns(Possessive):
    """For the possessive check only, not one of the 8 forms: the possessive 's (as in Possessive) plus the possessive
    pronouns.

    The tagger gives a possessive pronoun the root of the my-form and marks the case:
      before a noun: my, your, his, her, its, our, their = the root with gen (my toy: pron|my-prs-gen-s1)
      standing alone: mine, yours, his, hers, ours, theirs = the same roots with no case at all (it's mine:
                      pron|my-prs-s1)
    Not counted: her as an object (see her: pron|her-prs-acc-s3), whose, a possessive said without 's (Mummy
    shoe), and me said for my (me shoe).
    """

    name = "Possessive + pronouns"
    label = "Possessive 's + possessive pronouns (uses per 100 words)"

    BEFORE_NOUN = {"my", "your", "his", "her", "its", "it", "our", "their"}   # with gen ('its' as root its or it)
    STANDING_ALONE = {"my", "your", "his", "her", "our", "their"}            # with no case: mine, yours, hers ...
    CASES = {"nom", "acc", "gen"}

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the possessive 's and the possessive pronouns of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of possessive 's and possessive pronouns in the utterance; mine's (a child's error, tagged
            mine + 's) is one possessive, not two.
        """
        n = 0
        for i, w in enumerate(words):
            if self.is_possessive_pronoun(w):
                n += 1
            elif w.pos == "part" and w.lemma == "s" and not (i > 0 and self.is_possessive_pronoun(words[i - 1])):
                n += 1                                                 # the 's, as in Possessive
        return n

    def is_possessive_pronoun(self, w: MorItem) -> bool:
        """Check whether a word on %mor is a possessive pronoun (my, mine, your, yours ...).

        Args:
            w: One word on %mor.

        Returns:
            True for a pronoun with one of the roots and gen (before a noun) or with no case (standing alone);
            False otherwise.
        """
        if w.pos != "pron":
            return False
        if w.has("gen"):
            return w.lemma in self.BEFORE_NOUN
        return w.lemma in self.STANDING_ALONE and not (w.features & self.CASES)


class Progressive(GrammaticalForm):
    """Progressive -ing: a verb (or auxiliary) tagged as a present participle whose spoken word has the -ing.

    The same rule as the -ing in MLU (MluMorphemes.SAID and MainTierWords.has_ending()).
    Counted: running, being, going (also going to + verb), goin(g) (the -ing said as -in, written with the (g); see
    MainTierWords.plain()). Not counted: gonna, which %mor tags as going to but the child does not say -ing; go(ing)
    and sing(ing), where the -ing is in ( ), so not said; goin written without the (g); nouns the tagger marks with
    -ing (thing, ceiling, swing); gerunds (verb ... ger).
    If the spoken words do not match the %mor items (very rare), every present participle on %mor is counted.
    """

    name = "Progressive"
    label = "Progressive -ing (uses per 100 words)"

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the -ing participles of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of -ing participles in the utterance.
        """
        pairs = MainTierWords.items(u)
        if pairs is None:
            return sum(1 for w in words if self._participle(w))
        return sum(1 for spoken, w in pairs
                   if self._participle(w) and MainTierWords.has_ending(spoken, w.lemma, *MluMorphemes.SAID["ing"]))

    @staticmethod
    def _participle(w: MorItem) -> bool:
        """Check whether a %mor word is a verb or auxiliary tagged as a present participle.

        Args:
            w: One word on %mor.

        Returns:
            True for a verb or auxiliary with part and pres; False otherwise.
        """
        return w.pos in ("verb", "aux") and w.has("part", "pres")


class PastTense(GrammaticalForm):
    """Past tense: a verb or auxiliary tagged as finite past, regular and irregular (walked, went, was, did).

    A regular past (not irr on %mor) counts only when the child said more than the root: walked, walk(e)d, learnt.
    Not counted: walk(ed) and need(ed), where the ending is in ( ), so not said, and 'he walk [: walked]', where the
    child said walk (see MainTierWords.host()). An irregular past (irr on %mor) always counts.
    Not counted: past participles (have broken, was taken), which are tagged part, not fin.
    If the spoken words do not match the %mor items (very rare), every finite past on %mor is counted.
    """

    name = "Past tense"
    label = "Past tense (uses per 100 words)"

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the finite past verbs of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of finite past verbs in the utterance.
        """
        pairs = MainTierWords.items(u)
        if pairs is None:
            return sum(1 for w in words if self._past(w))
        return sum(1 for spoken, w in pairs
                   if self._past(w) and (w.has("irr") or MainTierWords.host(spoken) != w.lemma))

    @staticmethod
    def _past(w: MorItem) -> bool:
        """Check whether a %mor word is a verb or auxiliary tagged as finite past.

        Args:
            w: One word on %mor.

        Returns:
            True for a verb or auxiliary with fin and past; False otherwise.
        """
        return w.pos in ("verb", "aux") and w.has("fin", "past")


class ThirdPersonS(GrammaticalForm):
    """3rd person -s: a present-tense verb tagged 3rd person singular whose spoken word has the -s.

    Counted: runs, goes, haves, has, does, hasn't, doesn't, he's (= he has). The spoken word is needed because %mor
    can give a bare do or have the same tag as does or has ('he don't walk', 'don't know').
    Not counted: forms of be (is, 's), which belong to the copula and the auxiliaries, and bare
    forms (he do, he don't).
    If the spoken words do not match the %mor items (very rare), only the lexical verbs of the utterance are counted
    from %mor alone (their tag only has S3 when the word has the -s), not have and do.
    """

    name = "3rd person -s"
    label = "3rd person -s (uses per 100 words)"
    TAG_NOT_ENOUGH = ("have", "do")       # %mor alone cannot tell has from have, or does from do

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the 3rd person -s forms of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of 3rd person -s forms in the utterance.
        """
        pairs = MainTierWords.items(u)
        if pairs is None:
            return sum(1 for w in words if self._third_person(w) and w.lemma not in self.TAG_NOT_ENOUGH)
        return sum(1 for spoken, w in pairs if self._third_person(w) and self._has_s(spoken))

    @staticmethod
    def _third_person(w: MorItem) -> bool:
        """Check whether a %mor word is a present-tense verb tagged 3rd person singular, not a form of be.

        Args:
            w: One word on %mor.

        Returns:
            True for a verb or auxiliary with pres and s3 that is not be; False otherwise.
        """
        return w.pos in ("verb", "aux") and w.has("pres", "s3") and w.lemma != "be"

    @staticmethod
    def _has_s(spoken: str) -> bool:
        """Check whether a spoken word ends in -s, leaving out n't (doesn't = does + n't).

        Args:
            spoken: The spoken word in small letters, without CHAT marks (MainTierWords.plain()), e.g. "doesn't".

        Returns:
            True if the word ends in s; False otherwise.
        """
        word = spoken
        if word.endswith("n't"):
            word = word[:-3]
        return word.endswith("s")


class Articles(GrammaticalForm):
    """Articles: a, an and the (determiners tagged art)."""

    name = "Articles"
    label = "Articles (uses per 100 words)"

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the articles of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of articles in the utterance.
        """
        return sum(1 for w in words if w.pos == "det" and w.has("art"))


class Copula(GrammaticalForm):
    """Copula: be used as the main verb, not to help another verb.

    Counted: be whose %gra relation is not HELPING or UNCLEAR: be that links (it is big: COP), be standing alone
    (yes it is, there it is: ROOT and the other head relations), and be as a main verb (there is a
    dog). Not counted: be as an auxiliary (is running, was taken), and be that the tagger marks as a disfluent copy
    (REPARANDUM), which cannot be told apart.
    An utterance whose %gra does not match its %mor gives no copula (very rare).
    """

    name = "Copula"
    label = "Copula be (uses per 100 words)"
    HELPING = ("aux", "aux-pass")          # %gra relations of be as an auxiliary
    UNCLEAR = ("reparandum",)

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the copula be of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of copula be (0 if the utterance has no usable %gra tier) in the utterance.
        """
        pairs = self.with_relations(u)
        if pairs is None:
            return 0
        return sum(1 for w, r in pairs if w.lemma == "be" and w.pos in ("aux", "verb")
                   and r not in self.HELPING + self.UNCLEAR)


class Auxiliary(GrammaticalForm):
    """Auxiliaries: every auxiliary on %mor: be helping another verb, have, do and the modals (can, will, would ...).

    be counts only when %gra says it helps another verb (Copula.HELPING: is running, was taken); other be is the
    copula. have, do and the modals count also when they stand alone (yes I do, I can).
    Not counted: NOT_AUXILIARY, words the tagger marks as auxiliaries that are a verb + to (wanna = want to,
    hafta = have to, needta = need to, useta = used to). If %gra does not match %mor (very rare), be is not counted
    in that utterance.
    """

    name = "Auxiliary"
    label = "Auxiliaries (uses per 100 words)"
    NOT_AUXILIARY = {"wanna", "gonna", "gotta", "hafta", "hasta", "hadta", "hadt", "getta", "needta", "needa",
                     "useta", "want"}

    def uses(self, u: Utterance, words: list[MorItem]) -> int:
        """Count the auxiliaries of one utterance (see GrammaticalForm.uses).

        Args:
            u: The utterance.
            words: Its words on %mor, from Measure.words().

        Returns:
            The number of auxiliaries in the utterance.
        """
        pairs = self.with_relations(u)
        if pairs is None:
            pairs = [(w, "") for w in words if w.lemma != "be"]
        n = 0
        for w, r in pairs:
            if w.pos != "aux" or w.lemma in self.NOT_AUXILIARY:
                continue
            if w.lemma != "be" or r in Copula.HELPING:
                n += 1
        return n
