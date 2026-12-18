"""Grammatical projections of a definition, used only by the course compiler."""
from typing import NamedTuple

from . import utter


class Phrase(NamedTuple):
    start: int
    end: int
    lemma: str
    text: str


JOIN = {",", "і", "й", "та", "або", "чи"}


def phrase(reader, tokens, start, case):
    group = reader.noun(tokens, start)
    if not isinstance(group, tuple):
        return
    noun, end = group
    if noun["how"] != "noun" or not all(reader.m.word_is_known(t) for t in tokens[start:end]):
        return
    heads = {key for key, _, tags, proper in noun["heads"] if case in tags and not proper}
    if len(heads) != 1:
        return
    for t in tokens[start:end-1]:
        if not any(pos == "ADJF" and case in tags for _, pos, tags, _ in reader.word(t, False)):
            return
    return Phrase(start, end, heads.pop(), " ".join(tokens[start:end]))


def coordinated(reader, tokens, start, case):
    group = phrase(reader, tokens, start, case)
    while group:
        yield group
        i = group.end
        if i >= len(tokens) or tokens[i] not in JOIN:
            break
        group = phrase(reader, tokens, i + 1, case)


def compound(reader, text):
    """One nominative noun modified by an adjective in either order."""
    tokens = utter.words(text)
    if len(tokens) != 2 or not all(reader.m.word_is_known(t) for t in tokens):
        return
    pairs = set()
    for noun, adj in (tokens, tokens[::-1]):
        for key, pos, tags, proper in reader.word(noun, True):
            if pos == "NOUN" and not proper and "nomn" in tags:
                agreement = tags & {"nomn", "masc", "femn", "neut", "plur"}
                pairs.update((key, k) for k, p, g, _ in reader.word(adj, False)
                             if p == "ADJF" and agreement <= g)
    if len(pairs) == 1:
        return pairs.pop()


def purposes(reader, tokens, start, actions):
    """Parse the whole list before accepting an action and its complements."""
    values = []
    while start < len(tokens):
        action = phrase(reader, tokens, start, "gent")
        if not action or action.lemma not in actions:
            return ()
        end = action.end
        for obj in coordinated(reader, tokens, end, "gent"):
            if obj.start > action.end and obj.lemma in actions:
                break
            end = obj.end
        if end < len(tokens) and any(pos == "PREP" for _, pos, _, _ in reader.word(tokens[end], False)):
            group = reader.noun(tokens, end + 1)
            if not isinstance(group, tuple) or group[0]["how"] != "noun":
                return ()
            end = group[1]
        nominative = [action.lemma] if action.end == start + 1 else tokens[start:action.end]
        values.append((action.lemma, " ".join([*nominative, *tokens[action.end:end]]).replace(" ,", ",")))
        if end == len(tokens) or tokens[end] == "тощо":
            return values
        if tokens[end] not in JOIN or end + 1 == len(tokens):
            return ()
        if tokens[end] == "," and any(pos in ("NPRO", "CONJ") for _, pos, _, _ in reader.word(tokens[end+1], False)):
            return values
        start = end + 1
    return ()


def instrument(reader, tokens, head, start):
    """Instrumental relative pronoun, impersonal plural verb, accusative object."""
    if not head or start + 2 >= len(tokens):
        return
    if not any(k == "який" and "ablt" in tags for k, _, tags, _ in reader.word(tokens[start], False)):
        return
    # This span only establishes attachment. Its nouns are not arguments
    # of the action, so they need no unique lemma. A preposition or another
    # predicate could instead introduce an entirely different instrument.
    for token in tokens[head.end:start-1]:
        if token not in JOIN and not any(pos in ("NOUN", "ADJF") for _, pos, _, _ in reader.word(token, False)):
            return
    verbs = {k for k, pos, tags, _ in reader.word(tokens[start+1], False)
             if pos == "VERB" and {"3per", "plur"} <= tags and "accs" in reader.gov.get(k, ())}
    rest = tokens[start+2:]
    if len(verbs) != 1 or not phrase(reader, rest, len(rest)-1, "accs"):
        return
    for t in rest[:-1]:
        if not any(pos == "CONJ" or (pos == "ADJF" and "accs" in tags)
                   for _, pos, tags, _ in reader.word(t, False)):
            return
    return " ".join([verbs.pop(), *rest])


def attached(reader, tokens, head, verb):
    """A direct predicate or an immediately following relative clause."""
    if not head:
        return False
    gap = tokens[head.end:verb]
    return not gap or (len(gap) == 2 and gap[0] == ","
                       and any(pos == "NPRO" for _, pos, _, _ in reader.word(gap[1], False)))


def extract(reader, text, actions):
    """A productive construction licenses a candidate, never a guessed synonym."""
    tokens = utter.words(text.casefold().rstrip("."))
    if not tokens or "не" in tokens:
        return
    head = phrase(reader, tokens, 0, "nomn")
    if head:
        dependent = phrase(reader, tokens, head.end, "gent")
        if head.lemma in ("вид", "рід") and dependent:
            yield "kind", dependent.lemma, "genus", ""
        elif not dependent and (head.end == len(tokens) or tokens[head.end] in ("для", "з", "із", "зі", "у", "в")
                                or head.end > 1 and tokens[head.end] == ","):
            yield "kind", head.text, "head", ""
    for i, t in enumerate(tokens[:-1]):
        if t == "для":
            for lemma, purpose in purposes(reader, tokens, i + 1, actions):
                yield "purpose", purpose, "action", lemma
        if t == ",":
            purpose = instrument(reader, tokens, head, i + 1)
            if purpose:
                yield "purpose", purpose, "instrument", ""
        if i and utter.PREP.get(t, t) == "з":
            # A bare preposition is ambiguous. Require an independently
            # recorded relation downstream, except for an explicit decomposition.
            before = reader.word(tokens[i-1], False)
            composition = any(k == "складатися" and pos == "VERB" for k, pos, _, _ in before)
            # A relative clause after another noun may describe that noun,
            # not the subject of the entry. Only attach it to an adjacent head.
            if composition and not attached(reader, tokens, head, i-1):
                continue
            for obj in coordinated(reader, tokens, i + 1, "gent"):
                if composition:
                    yield "part", obj.lemma, "composition", ""
                elif obj.end == obj.start + 1:
                    yield "material", obj.lemma, "source", ""
            for obj in coordinated(reader, tokens, i + 1, "ablt"):
                yield "part", obj.lemma, "attribute", ""
