"""Read the operator separately from the task it scopes over."""
import re

from .. import QUOTED
from . import utter


def separate(uk, text, speaker):
    """The addressee can be implicit, a pronoun, or the named subject."""
    tokens = utter.words(utter.without(text, uk.reader.phrases).rstrip(" .?!"))
    if not tokens or QUOTED.search(text):
        return
    readings = [uk.reader.word(w, i == 0) for i, w in enumerate(tokens)]
    named = {i for i, forms in enumerate(readings) if speaker.roles.get(tokens[i].casefold()) == "@self"
             and any(str(p) == "?" or p == "NOUN" and "nomn" in tags for _, p, tags, _ in forms)}
    person = "3per" if named else "2per"
    body, predicates = [], []
    for i, (word, forms) in enumerate(zip(tokens, readings)):
        if i in named or word == "," or word.lower() in speaker.address or (not body and word.lower() == "чи"):
            continue
        if not named and any(k == "ти" and "nomn" in tags for k, _, tags, _ in forms):
            continue
        finite = {k for k, pos, tags, _ in forms if pos == "VERB" and person in tags
                  and "impr" not in tags and (not named or "sing" in tags)}
        if finite:
            predicates.append(frozenset(finite))
        else:
            body.append(word)
    if len(predicates) == 1 and body:
        return predicates[0], body


def imperative(words):
    """The same verb governs the same roles under an infinitive or an imperative."""
    return tuple(tuple((k, ("VERB", "impr", tag[2]) if tag[:2] == ("VERB", "") else tag, cost)
                       for k, tag, cost in word) for word in words)


def task_shape(words):
    """Mask the verb, keeping all other arguments and grammatical marks."""
    for word in words:
        verbs = tuple((None, tag, cost) for _, tag, cost in word if tag[:2] == ("VERB", "impr"))
        yield verbs or word


def predicates(reader, phrase):
    """Read the infinitive and its direct object, without assuming a bound."""
    words = utter.words(phrase)
    for i, word in enumerate(words):
        if any("infn" in tags for _, _, tags, _ in reader.word(word, False)):
            yield word
            noun = reader.noun(words, i + 1) if i + 1 < len(words) else None
            if noun and noun != "other" and reader.mention(noun[0], ("accs",)):
                yield " ".join(words[i:noun[1]])


def numerals(reader, words):
    def number(k, tag, cost):
        pos, _, prep = tag
        if pos == "NUMR" and k in reader.num:
            return str(reader.num[k]), ("NUMR", "", prep), cost
        if isinstance(k, str) and k.isdecimal():
            return k, ("NUMR", "", prep), cost
    return tuple(tuple(n for v in w if (n := number(*v))) or w for w in words)


def figures(text):
    """A number written in figures with its ending is the number itself: 10-ти."""
    return re.sub(r"(\d+)-[а-яіїєґ]{1,3}\b", r"\1", text)


def task_words(uk, text):
    """Infinitives can be embedded in a request with an unknown operator."""
    if QUOTED.search(text):
        return ()
    if any("infn" in tags for i, token in enumerate(utter.words(text))
           for _, pos, tags, _ in uk.reader.word(token, i == 0) if pos == "VERB"):
        return imperative(uk.encode(text))
    return ()
