"""Who, what, how many and where in a simple sentence about a counted thing.

Only grammar is here: cases, numerals, pronouns and the closed class of the
verbs of motion with their prefixes. What a verb does to a number is learned
from lessons (teacher/stories.py). A word without a place in the sentence
leaves the whole sentence unread.
"""
from typing import NamedTuple

from lang.uk import utter

BOTH = {"обидва": 2, "обидві": 2}
MOTION = ("йти", "іти", "їхати", "бігти", "летіти", "плисти", "пливти", "повзти", "лізти", "брести",
          "нести", "везти", "вести", "гнати", "котитися", "котити")
PREFIXES = ("при", "під", "піді", "від", "віді", "ви", "у", "в", "по", "за", "пере", "про", "роз", "з", "на")
SAME = {"піді": "під", "віді": "від", "у": "в"}      # one prefix before different sounds
FROM = frozenset({"з", "із", "зі", "від"})
CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")


class Thing(NamedTuple):
    names: tuple            # what it can be called in the dictionary, the likeliest first
    cases: frozenset
    prep: str = ""
    plural: bool = False
    mention: dict | None = None


class Sentence(NamedTuple):
    verbs: frozenset
    past: bool
    count: int | None       # None: a number was not said
    thing: Thing | None     # None: it is left out, "прилетіла ще одна"
    agent: Thing | None
    to: Thing | None
    places: tuple
    marks: frozenset        # words that are neither, such as "ще" or "всього"
    asks: bool
    denied: bool = False


def motion(verb):
    """The prefix of a verb of motion, or None."""
    bare = verb.replace("'", "").replace("’", "")
    return next((SAME.get(p, p) for p in PREFIXES for stem in MOTION if bare == p + stem), None)


def twin(verb):
    """"утекти" and "втекти" are one word."""
    return {"у": "в", "в": "у"}.get(verb[:1], verb[:1]) + verb[1:]


def number(reader, token):
    if token.isdigit():
        return int(token) if len(token) < 4 else None
    low = token.lower()
    if low in BOTH:
        return BOTH[low]
    found = {reader.num[k] for k, pos, _, _ in reader.word(token, False) if pos == "NUMR" and k in reader.num}
    return found.pop() if len(found) == 1 else None


def numbered(reader, text):
    return any(number(reader, t) is not None for t in utter.words(text) if t[0].isalnum())


def nominal(uk, tokens, i, prep, named=False, asked=False):
    reader = uk.reader
    forms = uk.forms(tokens[i], prep, i == 0)
    pronouns = [(k, tag) for k, tag, _ in forms if tag[0] == "NOUN" and k.startswith("@")]
    if pronouns:
        return Thing((pronouns[0][0],), frozenset(t[1] for _, t in pronouns), prep, "plur" in pronouns[0][0]), i + 1
    # "ведмедів" is also "whose": after "скільки" it is several bears.
    several = [r for r in reader.m_all(tokens[i]) if r[1] == "NOUN" and {"gent", "plur"} <= r[2]] if asked else []
    parsed = None if several else reader.noun(tokens, i)
    if parsed == "other":
        return None
    if not parsed:
        # "Скільки сорок": a numeral hides the noun. After a number or "скільки" the noun is meant.
        heads = several or ([r for r in reader.m_all(tokens[i]) if r[1] == "NOUN"] if named else [])
        if not heads:
            return None
        parsed = {"how": "noun", "heads": heads, "said": tokens[i], "mods": [], "mine": False, "cap": False, "pps": []}, i + 1
    group, end = parsed
    mention = reader.mention(group, None)
    heads = [tags for _, _, tags, _ in group["heads"]]
    names = tuple(dict.fromkeys((mention["label"].lower(), *(n.lower() for n in mention["names"]))))
    return Thing(names, frozenset(c for tags in heads for c in CASES if c in tags), prep,
                 all("plur" in tags for tags in heads), mention), end


def read(uk, text):
    """The parts of the sentence, or None if some word of it has no part."""
    reader = uk.reader
    tokens = [t for t in utter.words(text) if t not in ".!…"]
    asks = bool(tokens) and tokens[-1] == "?"
    tokens = tokens[:-1] if asks else tokens
    if not tokens or any(not (t[0].isalnum()) for t in tokens):
        return None
    # "Марко не з'їв сливу" denies the verb itself. Any other negation has a scope of its own.
    no = [i for i, t in enumerate(tokens) if t.lower() in reader.g["deny"] or t.lower() in reader.g.get("absent", ())]
    if len(no) > 1 or no and (asks or tokens[no[0]].lower() != "не" or no[0] + 1 == len(tokens)
                              or not any(tag[0] == "VERB" and tag[1] == "past" for _, tag, _ in uk.forms(tokens[no[0] + 1], "", False))):
        return None
    tokens = [t for i, t in enumerate(tokens) if i not in no]
    count, thing, verbs, past = None, None, None, False
    loose, places, marks, prep = [], [], set(), ""
    after_number, asked, i = False, False, 0
    while i < len(tokens):
        t = tokens[i]
        forms = uk.forms(t, prep, i == 0)
        counted, after_number = after_number, False
        prefix = next((v for v, tag, _ in forms if tag[0] == "PREP"), "")
        if prefix and not prep and i + 1 < len(tokens):
            prep, i = prefix, i + 1
            continue
        n = number(reader, t)
        if n is not None and not counted and not asked:
            if count is not None or prep:
                return None
            count, after_number, i = n, True, i + 1
            continue
        if asks and any(k == "скільки" for k, _, _ in forms):
            asked, i = True, i + 1
            continue
        acts = [(k, tag) for k, tag, _ in forms if tag[0] == "VERB"]
        # "Скільки лебедів": what is asked about is named by a genitive.
        meant = asked and not loose and any("gent" in tags and "plur" in tags for _, pos, tags, _ in reader.m_all(t) if pos == "NOUN")
        if acts and not counted and not prep and not meant:
            finite = [(k, tag) for k, tag in acts if tag[1] in ("past", "pres")]
            if verbs is not None or not finite:
                return None
            verbs, past, i = frozenset(k for k, _ in finite), finite[0][1][1] == "past", i + 1
            continue
        got = nominal(uk, tokens, i, prep, counted or asked, asked and not loose) if any(tag[0] in ("NOUN", "ADJF") or counted or asked for _, tag, _ in forms) else None
        adverb = any(tag[0] not in ("NOUN", "ADJF", "VERB") for _, tag, _ in forms if not (asked and tag[0] == "NUMR")) and not counted and not prep
        if got and not adverb or got and got[0].names[0].startswith("@"):
            part, i = got
            if prep:
                places.append(part)
            elif counted:
                thing = part
            else:
                loose.append(part)
            prep = ""
            continue
        if prep:
            return None
        marks.add(t.lower())
        i += 1
    if prep or asks and not asked:
        return None
    return arrange(Sentence(verbs or frozenset(), past, count, thing, None, None, tuple(places), frozenset(marks), asks, bool(no)), loose)


def arrange(s, loose):
    """The nouns without a preposition: the counted one, who acts, and who is given to."""
    agent = to = None
    thing = s.thing
    if s.asks:
        found = [x for x in loose if "gent" in x.cases and not x.names[0].startswith("@")]
        if len(loose) > 1 or len(found) != len(loose):
            return None
        return s._replace(thing=found[0] if found else None)
    alone = []
    for x in loose:
        pronoun = x.names[0].startswith("@")
        if "nomn" in x.cases and (pronoun or not agent) and (thing or s.count is not None or pronoun or x.plural is False):
            alone.append(x)
        elif "datv" in x.cases and to is None:
            to = x
        elif "accs" in x.cases and thing is None and s.count is None and not x.plural:
            thing, s = x, s._replace(count=1)
        else:
            return None
    if s.count is None and thing is None:
        # "Марко з'їв сливу" and "Прилетіла пташка": one, named in the singular.
        objects = [x for x in alone if "accs" in x.cases and not x.names[0].startswith("@")]
        thing = objects[-1] if len(alone) == 2 and objects else alone[0] if len(alone) == 1 else None
        if thing is None or thing.names[0].startswith("@") or thing.plural:
            return None
        alone.remove(thing)
        s = s._replace(count=1)
    if len(alone) == 2 and to is None:
        given = next((x for x in alone if "datv" in x.cases and not x.names[0].startswith("@")), None)
        if given:
            alone.remove(given)
            to = given
    if len(alone) > 1:
        return None
    return s._replace(thing=thing, agent=alone[0] if alone else None, to=to)


def segments(uk, text):
    """The sentence whole, then cut in two at every comma or coordinating conjunction."""
    tokens = utter.words(text)
    end = tokens[-1] if tokens and tokens[-1] in ".!?" else "."
    body = tokens[:-1] if tokens and tokens[-1] in ".!?" else tokens
    for i, t in enumerate(body):
        if t != "," and not any(pos == "CONJ" and "coord" in tags for _, pos, tags, _ in uk.reader.word(t, False)):
            continue
        left, right = body[:i], body[i + 1:]
        if left and left[-1] == ",":
            left = left[:-1]
        if right and t == "," and any(pos == "CONJ" and "coord" in tags for _, pos, tags, _ in uk.reader.word(right[0], False)):
            right = right[1:]
        if left and right:
            yield " ".join(left) + ".", " ".join(right) + (end if end == "?" else ".")
