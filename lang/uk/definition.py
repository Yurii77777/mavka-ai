"""Grammatical projections of a definition, used only by the course compiler."""
from typing import NamedTuple

from . import utter


class Phrase(NamedTuple):
    start: int
    end: int
    lemma: str
    text: str


JOIN = {",", "і", "й", "та", "або", "чи"}


def affirmative(text):
    tokens = utter.words(text.casefold().rstrip("."))
    return [] if "не" in tokens else tokens


def phrase(reader, tokens, start, case):
    group = reader.noun(tokens, start)
    if not isinstance(group, tuple):
        return
    noun, end = group
    if noun["how"] != "noun" or not all(reader.m.word_is_known(t) for t in tokens[start:end]):
        return
    heads = {key for key, _, tags, proper in noun["heads"] if case in tags and not proper}
    if len(heads) > 1:
        # The analyser also tries spelling substitutions. A literal inflection
        # can disambiguate these, but not two readings of the same spelling.
        word = tokens[end-1].lower()
        heads.intersection_update(p.normal_form for p in reader.m.parse(word)
                                  if p.word == word and p.tag.POS == "NOUN" and case in p.tag)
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


def owners(reader, text):
    """Only genitives governed directly by a part term. A later mention is insufficient."""
    tokens = affirmative(text)
    head = phrase(reader, tokens, 0, "nomn") if tokens else None
    if not head or head.lemma not in {"частина", "деталь"}:
        return
    for item in coordinated(reader, tokens, head.end, "gent"):
        if item.end != len(tokens) and tokens[item.end] not in JOIN:
            return
        if item.end == item.start + 1:
            yield item.lemma


def noun_forms(reader, text):
    """The literal common-noun readings of each token, before semantic disambiguation."""
    for token in affirmative(text):
        forms = {k for k, p, _, proper in reader.word(token, False) if p == "NOUN" and not proper}
        if forms and reader.m.word_is_known(token):
            forms.intersection_update(p.normal_form for p in reader.m.parse(token)
                                      if p.word == token and p.tag.POS == "NOUN")
            if forms:
                yield tuple(sorted(forms))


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
    tokens = affirmative(text)
    if not tokens:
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


def nominal_end(reader, tokens, head):
    """End of a nominal including its genitive and coordinated complements."""
    end = head.end
    for obj in coordinated(reader, tokens, end, "gent"):
        end = obj.end
    return end


def nominal(reader, tokens, start, case):
    """Allow coordinated modifiers of one noun without inventing another object."""
    pos = start
    while pos+2 < len(tokens) and tokens[pos+1] in JOIN - {","}:
        if not any(p == "ADJF" and case in g for _, p, g, _ in reader.word(tokens[pos], False)):
            break
        pos += 2
    if pos != start and any(p == "NPRO" and case in g for _, p, g, _ in reader.word(tokens[pos], False)):
        pos += 1
    if noun := phrase(reader, tokens, pos, case):
        return noun._replace(start=start, text=" ".join(tokens[start:noun.end]))


def subject(reader, tokens, head):
    """An entire nominal phrase, possibly a coordination, before the predicate."""
    end = nominal_end(reader, tokens, head)
    while end < len(tokens) and tokens[end] in JOIN:
        other = phrase(reader, tokens, end + 1, "nomn")
        if not other:
            break
        end = nominal_end(reader, tokens, other)
    return head._replace(end=end)


def joint_action(reader, tokens, start, actions):
    """Preserve a shared complement once. Each conjunct must be a known action."""
    groups = list(coordinated(reader, tokens, start, "gent"))
    if len(groups) < 2 or any(g.lemma not in actions for g in groups):
        return
    pos = groups[-1].end
    if pos < len(tokens) and any(p == "PREP" for _, p, *_ in reader.word(tokens[pos], False)):
        obj = reader.noun(tokens, pos+1)
        if not isinstance(obj, tuple) or obj[0]["how"] != "noun":
            return
        pos = obj[1]
    tail = nominal(reader, tokens, pos, "gent")
    if tail and tail.end == len(tokens):
        labels = tuple(g.lemma for g in groups)
        text = " ".join((labels[0], *tokens[groups[0].end:])).replace(" ,", ",")
        return "purpose", text, "joint", labels


def direct_purpose(reader, tokens, head, actions):
    """A head directly qualified by an action can have a long trailing clause.

    Keep the licensed action and its genitive objects. Do not continue into
    another subject, or turn an unanalysed object into an action.
    """
    if "для" not in tokens:
        return
    i = tokens.index("для")
    if head and i < head.end:
        return
    prefix = tokens[head.end:i] if head else tokens[:i]
    if prefix:
        predicate = prefix[-1]
        if not any(k in {"призначений", "створений", "застосовуватися", "використовуватися"}
                   for k, *_ in reader.word(predicate, False)):
            return
        if head and not attached(reader, tokens, head, i - 1) and prefix != [",", predicate]:
            return
        if not head and i != 1:
            return
    elif not head:
        return
    action = phrase(reader, tokens, i + 1, "gent")
    if not action:
        return
    if group := joint_action(reader, tokens, i + 1, actions):
        yield group
        return
    full = purposes(reader, tokens, i + 1, actions)
    if full and action.end == action.start + 1:
        for link, value in full:
            yield "purpose", value, "action", link
        return
    # An unrecognised member of a coordination cannot license its neighbour.
    # Only retain a separately recognised action with its own argument.
    if action.lemma not in actions:
        if action.end >= len(tokens) or tokens[action.end] not in JOIN - {","}:
            return
        action = phrase(reader, tokens, action.end + 1, "gent")
        if not action or action.lemma not in actions or not phrase(reader, tokens, action.end, "gent"):
            return
    end = action.end
    if end < len(tokens) and any(p == "NUMR" and "gent" in g for _, p, g, _ in reader.word(tokens[end], False)):
        if not phrase(reader, tokens, end + 1, "gent"):
            return
        end += 1
    for obj in coordinated(reader, tokens, end, "gent"):
        if obj.lemma in actions:
            break
        end = obj.end
    while obj := phrase(reader, tokens, end, "gent"):
        end = obj.end
    if end < len(tokens):
        if tokens[end] in JOIN and end + 1 == len(tokens):
            return
        if end == action.end and (tokens[end] in JOIN or
                                  any(p == "PREP" for _, p, *_ in reader.word(tokens[end], False))):
            return
    value = " ".join([action.lemma, *tokens[action.end:end]]).replace(" ,", ",")
    yield "purpose", value, "action-head", action.lemma


def decomposition(reader, tokens, head):
    """Accept a complete list only. An intervening noun can change its owner."""
    for i, t in enumerate(tokens[:-1]):
        if utter.PREP.get(t, t) != "з" or not i:
            continue
        if head and not attached(reader, tokens, head, i - 1):
            continue
        if not head and i != 1:
            continue
        if not any(k == "складатися" for k, *_ in reader.word(tokens[i-1], False)):
            continue
        items = list(coordinated(reader, tokens, i + 1, "gent"))
        if items and items[-1].end == len(tokens):
            for item in items:
                yield "part", item.lemma, "composition", ""


def usual_material(reader, tokens, head, verbs):
    """A statement about typical manufacture never establishes a categorical fact."""
    for i, t in enumerate(tokens[:-1]):
        if utter.PREP.get(t, t) != "з" or not i:
            continue
        if tokens[i-1] not in {"зазвичай", "переважно", "здебільшого"}:
            continue
        if head:
            if tokens[head.end:i-1] not in ([], [","]):
                continue
            method = "usual-source"
        else:
            if not verbs.intersection({"виготовляти", "виготовлятися", "робити", "робитися"}):
                continue
            if any(not any(p == "NPRO" for _, p, *_ in reader.word(x, False)) for x in tokens[1:i-1]):
                continue
            method = "usual-production"
        items = list(coordinated(reader, tokens, i + 1, "gent"))
        if not items:
            continue
        end = items[-1].end
        if end < len(tokens) and tokens[end] in JOIN - {","}:
            continue
        for obj in items:
            yield "material", obj.lemma, method, obj.lemma if head else ""


def container_use(reader, tokens, head):
    """Require a matching relative, implicit agent and complete series of objects."""
    for i in range(head.end, len(tokens) - 4):
        if tokens[i] != "," or utter.PREP.get(tokens[i+1], tokens[i+1]) != "з":
            continue
        if i > head.end and not list(usual_material(reader, tokens[:i], head, set())):
            continue
        agreement = {"femn", "masc", "neut", "plur"}
        owner = {frozenset(g & agreement) for k, p, g, _ in reader.word(tokens[head.end-1], False)
                 if k == head.lemma and p == "NOUN" and "nomn" in g}
        if not any(k == "який" and "gent" in g and (g & agreement) in owner
                   for k, _, g, _ in reader.word(tokens[i+2], False)):
            continue
        verbs = {k for k, p, g, _ in reader.word(tokens[i+3], False)
                 if p == "VERB" and {"3per", "plur"} <= g and "accs" in reader.gov.get(k, ())}
        if len(verbs) != 1:
            continue
        pos = i + 4
        while pos < len(tokens):
            if any(p == "NPRO" and "accs" in g for _, p, g, _ in reader.word(tokens[pos], False)):
                pos += 1
            obj = phrase(reader, tokens, pos, "accs")
            if not obj:
                break
            if obj.end == len(tokens):
                yield "purpose", " ".join([verbs.pop(), *tokens[i+4:]]).replace(" ,", ","), "usual-use", head.lemma
                return
            if tokens[obj.end] not in JOIN:
                break
            pos = obj.end + 1


def modifiers(reader, text):
    """Attributive adjectives of the main noun, including a nominal apposition."""
    for chunk in text.split(" — ")[:2]:
        tokens = utter.words(chunk)
        start = 0
        adjectives = []
        while start < len(tokens):
            forms = {k for k, p, tags, _ in reader.word(tokens[start], False) if p == "ADJF" and "nomn" in tags}
            if len(forms) != 1:
                break
            adjectives.append(forms.pop())
            start += 1
            if start < len(tokens) and tokens[start] in ("чи", "або"):
                start += 1
        if phrase(reader, tokens, start, "nomn"):
            yield from adjectives


def fillings(reader, tokens):
    """Instrumental complements of an explicit filling participle."""
    for i, token in enumerate(tokens):
        if any(k in {"наповнений", "набитий"} and "pssv" in tags
               for k, _, tags, _ in reader.word(token, False)):
            yield from (x.lemma for x in coordinated(reader, tokens, i+1, "ablt"))


def supplement(reader, text, actions, *, continuation=False):
    """Candidates in a definition or its following subjectless predicate.

    Non-specific prepositions and nominal modifiers still need a second
    lexical constraint from the compiler.
    """
    tokens = affirmative(text)
    if not tokens:
        return
    head = nominal(reader, tokens, 0, "nomn")
    verbs = {k for k, p, *_ in reader.word(tokens[0], True) if p == "VERB"}
    if continuation:
        # Never transfer a subsequent sentence's new subject to the entry.
        if not verbs or head:
            return
    elif (len(tokens) > 2 and utter.PREP.get(tokens[1], tokens[1]) == "з"
          and any(k in {"виготовлений", "зроблений"} and {"nomn", "pssv"} <= tags
                  for k, _, tags, _ in reader.word(tokens[0], False))):
        for obj in coordinated(reader, tokens, 2, "gent"):
            yield "material", obj.lemma, "usual-production", ""
        return
    elif not head:
        return
    if head:
        parts = extract(reader, text, actions)
        yield from (p for p in parts if p[2] in {"genus", "head", "instrument"})
        yield from container_use(reader, tokens, head)
        dependents = list(coordinated(reader, tokens, head.end, "gent"))
        for dependent in dependents:
            method = "usual-partitive" if len(dependents) > 1 else "partitive"
            yield "material", dependent.lemma, method, head.lemma
        if head.end < len(tokens) and utter.PREP.get(tokens[head.end], tokens[head.end]) == "з":
            for item in coordinated(reader, tokens, head.end + 1, "ablt"):
                yield "part", item.lemma, "attribute", item.lemma
    owner = subject(reader, tokens, head) if head else None
    yield from direct_purpose(reader, tokens, owner, actions)
    yield from decomposition(reader, tokens, head)
    yield from usual_material(reader, tokens, head, verbs)
