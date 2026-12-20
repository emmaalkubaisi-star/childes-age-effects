# MainTierWords.py
"""The words of a main tier as the child said them, paired with their %mor items."""
from __future__ import annotations

import re

from common.MorItem import MorItem
from common.Utterance import Utterance


class MainTierWords:
    """The spoken words of a main tier, paired with the %mor items they were tagged as.

    The endings that MLU counts (plural -s, past -ed, 3rd person -s, -ing, -er, -est) and the forms Plural, Progressive,
    Past tense and 3rd person -s look at the spoken word: an ending counts only when the child said it.
    The spoken words are the words that %mor tags: not retraced words, fillers (&-um), sounds (&=laughs), fragments
    (&+b), omitted words (0is), pauses or punctuation. A word with a replacement (gonna [: going to]) is tagged as
    its replacement, so it is paired with %mor by its replacement words, but the word the child said is kept: in
    'he do [: does] it' the child said do, not does.
    """

    TOKEN = re.compile(r"\[[^\]]*\]|<|>|[^\s<>\[\]]+")                  # a code in [ ], < or >, or a word
    RETRACE = ("[/]", "[//]", "[///]", "[/-]", "[/?]")
    NOT_SPOKEN = ("&", "0", "+")                                        # fillers, sounds, omitted words, terminators
    NOT_ON_MAIN_TIER = {"cm", "beg", "end"}                             # %mor items for commas and tag marks

    @classmethod
    def words(cls, text: str) -> list[str]:
        """Get the words of a main tier that %mor tags, each as the child said it, in order.

        A word with a replacement gives one entry per replacement word, each with the word the child said
        (gonna [: going to] gives 'gonna' twice, for the two %mor items of going to).

        Args:
            text: The main-tier text after the speaker code.

        Returns:
            The words in small letters, e.g. ['he', "doesn't", 'know'].
        """
        text = Utterance.BULLET.sub(" ", text)
        units: list[list] = []                # [word as said, retraced]
        group_starts: list[int] = []
        last = None                           # the word or <group> just before a code: (first index, last index + 1)
        for tok in cls.TOKEN.findall(text):
            if tok == "<":
                group_starts.append(len(units))
            elif tok == ">":
                last = (group_starts.pop() if group_starts else len(units), len(units))
            elif tok.startswith("[:") and not tok.startswith("[::") and last is not None:
                said = " ".join(units[i][0] for i in range(*last))
                replacement = [[said, False] for _ in tok[2:-1].split()]
                units[last[0]:last[1]] = replacement
                last = (last[0], last[0] + len(replacement))
            elif tok.startswith("["):
                if tok in cls.RETRACE and last is not None:
                    for i in range(*last):
                        units[i][1] = True
            else:
                units.append([tok, False])
                last = (len(units) - 1, len(units))
        return [w.lower().strip('.,;:!?"') for w, retraced in units
                if not retraced and not w.startswith(cls.NOT_SPOKEN) and any(ch.isalpha() for ch in w)]

    LEFT_OUT = re.compile(r"\([^)]*\)")                                  # sounds the child did not say: (do)es, dog(s)
    IN_FORM = re.compile(r"in\(g\)$")                                    # goin(g): the -ing said as -in

    @classmethod
    def plain(cls, spoken: str) -> str:
        """A spoken word without CHAT marks, to see its ending: sounds in ( ) are taken out, but a final -in(g) is -ing.

        Args:
            spoken: A spoken word, e.g. '(do)es', 'goin(g)', 'dog(s)' or 'doggie@c'.

        Returns:
            The word, e.g. 'es', 'going', 'dog', 'doggie'.
        """
        word = spoken.split("@")[0]
        return cls.LEFT_OUT.sub("", cls.IN_FORM.sub("ing", word))

    @staticmethod
    def host(spoken: str) -> str:
        """The part of a spoken word that carries its own endings: without n't, and without a clitic after '.

        Args:
            spoken: A spoken word without CHAT marks (see plain()), e.g. "doesn't", "dog's" or "he'd".

        Returns:
            The word, e.g. 'does', 'dog' or 'he'.
        """
        word = spoken[:-3] if spoken.endswith("n't") else spoken
        return word.split("'")[0]

    @classmethod
    def has_ending(cls, spoken: str, lemma: str, *endings: str) -> bool:
        """Check whether the child said a word with its ending: more than the bare root, and ending in one of endings.

        A sound in ( ) was not said, so dog(s), walk(ed) and go(ing) have no ending; goin(g) has the -ing (see plain()).
        A word said with a replacement is looked at as said: in 'he walk [: walked]' the child said walk.

        Args:
            spoken: A spoken word without CHAT marks (see plain()), e.g. 'going'.
            lemma: The word root on %mor, e.g. 'go'.
            *endings: The written endings to look for, e.g. 'ing'.

        Returns:
            True if host(spoken) is not the root and ends in one of endings; False otherwise.
        """
        word = cls.host(spoken)
        return word != lemma and word.endswith(endings)

    @classmethod
    def pairs(cls, u: Utterance) -> list[tuple[str, str]] | None:
        """Pair each spoken word with its %mor item.

        Args:
            u: The utterance.

        Returns:
            A list of (spoken word, %mor item in small letters), e.g. [("he's", 'pron|he~aux|have-fin-ind-pres-s3')];
            or None if the spoken words and the %mor items do not match one to one.
        """
        tokens = [t.lower() for t in (u.mor or "").split()
                  if "|" in t and t.split("|", 1)[0].lower() not in cls.NOT_ON_MAIN_TIER]
        spoken = cls.words(u.text)
        if len(spoken) != len(tokens):
            return None
        return list(zip(spoken, tokens))

    @classmethod
    def items(cls, u: Utterance) -> list[tuple[str, MorItem]] | None:
        """Pair each word on %mor with the word the child said, without CHAT marks (see plain()).

        Args:
            u: The utterance.

        Returns:
            A list of (spoken word, word on %mor) in the order of %mor; a spoken word with two %mor items
            (he's = pron|he~aux|have) is paired with both. None if the spoken words and the %mor items do not match
            one to one.
        """
        pairs = cls.pairs(u)
        if pairs is None:
            return None
        out = []
        for spoken, item in pairs:
            for part in item.split("~"):
                w = MorItem.parse(part)
                if w.is_word:
                    out.append((cls.plain(spoken), w))
        return out
