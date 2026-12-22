"""Distribute a shared predicate over a coordinated or quantified noun phrase."""
from operator import and_, sub
from typing import NamedTuple

from lang.uk import utter


class Part(NamedTuple):
    text: str
    names: frozenset = frozenset()
    units: int | None = None
    sign: int = 1
    phrase: str = ""

    def accepts(self, subject):
        return not self.names or subject.lower() in self.names


def plural(reader, subject, mentions):
    """A plural form alone does not establish a cardinality. A noun
    with no singular form can still name an individual object."""
    for key, mention in mentions:
        if key == subject and mention.get("said"):
            forms = [tags for base, pos, tags, _ in reader.word(mention["said"], True)
                     if pos == "NOUN" and base in mention["names"] and "nomn" in tags]
            if forms and all("plur" in t and "Pltm" not in t for t in forms):
                return subject, None, mention["said"]
    return ()


def single(reader, subject, mentions):
    """A noun said in the singular names one, whatever its case."""
    for key, mention in mentions:
        if key == subject and mention.get("said"):
            forms = [tags for base, pos, tags, _ in reader.word(mention["said"], True)
                     if pos == "NOUN" and base in mention["names"]]
            if forms and all("plur" not in t for t in forms):
                return True
    return False


class Span(NamedTuple):
    first: int
    head: int
    end: int
    noun: dict
    units: int | None


def subjects(starts, groups, absent):
    """Yield eligible constituents with offsets in the original utterance."""
    for i, g in enumerate(groups):
        if g[0] != "np" or starts[i] in absent or g[1]["how"] != "noun":
            continue
        # The dative bearer of an age and an instrumental adjunct cannot
        # supply the counted or coordinated role of a direct observation.
        if not any(tags & {"nomn", "accs", "gent"} for _, _, tags, _ in g[1]["heads"]):
            continue
        first = i - 1 if i and groups[i - 1][0] == "num" else i
        if first and groups[first - 1][0] == "x" and groups[first - 1][2] == "PREP":
            continue
        units = groups[first][1] if first != i else None
        yield Span(starts[first], starts[i], g[1]["end"], g[1], units)


def coordinated(reader, tokens, starts, groups, nouns, operators):
    """Maximal runs joined by the same operation. Fail on incomplete lists."""
    runs = []
    for noun in nouns:
        if runs:
            gap = tokens[runs[-1][-1].end:noun.first]
            if gap and all(t == "," or operators.get((True, t.lower())) is and_ for t in gap):
                runs[-1].append(noun)
                continue
            if any(operators.get((True, t.lower())) for t in gap):
                return None
        runs.append([noun])
    # Only a coordinating conjunction can leave an incomplete list. A
    # following verb can coordinate predicates instead of participants.
    ends = {run[-1].end for run in runs}
    for i, (p, g) in enumerate(zip(starts, groups)):
        if p not in ends or g[0] != "x" or g[2] != "CONJ":
            continue
        if not any("coord" in tags for _, _, tags, _ in reader.word(tokens[p], False)):
            continue
        if (i + 1 == len(groups) or groups[i + 1][0] != "verb"
                or not reader.m.word_is_known(tokens[starts[i + 1]])):
            return None
    return [run for run in runs if len(run) > 1 or run[0].units is not None]


def project(reader, tokens, run, negative):
    """Substitute each head in the shared clause and restore governed cases."""
    prefix = [t for i, t in enumerate(tokens[:run[0].first]) if i not in negative]
    suffix = [t for i, t in enumerate(tokens) if i >= run[-1].end and i not in negative]
    out, described = [], set()
    for first, head, end, group, units in run:
        mention = reader.mention(group, None)
        label = mention["label"].lower()
        if label in described:
            return ()  # repetition or distinct objects with indistinguishable names
        described.add(label)
        phrase = tokens[head:end]
        if negative or not any(tags & {"nomn", "accs"} for _, _, tags, _ in group["heads"]):
            if not any("gent" in tags for _, _, tags, _ in group["heads"]):
                return ()
            # A negative existential or a higher numeral governs the
            # genitive. After removing it, restore the head's citation form.
            phrase = utter.words(mention["label"])
        names = frozenset([*mention["names"], label])
        out.append(Part(" ".join(prefix + phrase + suffix), names, units,
                        -1 if negative or units == 0 else 1, " ".join(tokens[first:end])))
    return tuple(out)


def observations(reader, text, operators):
    """None leaves an ordinary clause intact. () means the scope is unresolved.

    Only a conjunction licenses a separate assertion for each conjunct. A
    numeral must bind the subject of the resulting fact, never its destination.
    Keep the original sentence as the source of all projected readings.
    """
    if "?" in text:
        return None
    tokens = utter.words(text)
    if any(t.lower() in reader.g["subordinators"] and (True, t.lower()) not in operators
           for t in tokens):
        return None
    starts = []
    groups, _ = reader.groups(tokens, (False,) * len(tokens), starts)
    if any(g[0] == "instead" for g in groups):
        return None  # already resolved by the reader's contrastive construction
    absent = {i for i, t in enumerate(tokens) if t.lower() in reader.g.get("absent", ())}
    negative = absent | {p for p, g in zip(starts, groups)
                         if g[0] == "deny" and operators.get((False, g[1])) is sub}
    # A prohibition has its own complete reading in the learned grammar.
    if any(p + 1 < len(tokens) and any("impr" in tags for _, _, tags, _ in
            reader.word(tokens[p + 1], False)) for p in negative - absent):
        return None
    nouns = list(subjects(starts, groups, absent))
    bound = coordinated(reader, tokens, starts, groups, nouns, operators)
    if bound is None:
        return ()
    if not negative and not bound:
        return None
    if bound and all(g[0] == "np" for g in groups):
        return None  # apposition, without a shared predicate
    if len(bound) > 1 or len(negative) > 1 or negative and bound:
        return ()
    if negative and any(g[0] == "num" for g in groups):
        return ()
    if not bound and not absent:
        return (Part(" ".join(t for i, t in enumerate(tokens) if i not in negative), sign=-1),)
    if absent and len(nouns) != 1:
        return ()

    return project(reader, tokens, bound[0] if bound else nouns, negative)
