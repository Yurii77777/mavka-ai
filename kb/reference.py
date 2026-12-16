"""Fit question readings from a small, independently sourced graph.

Lessons give a question and an observed answer, never a predicate. First
ground direct questions, then look for a common path explaining observations
of the same question on other subjects. Names are independent of coverage.
"""
from collections import defaultdict
import json
from types import MappingProxyType
from typing import NamedTuple

from alignment import Alignment
import pour
import typed


class Statement(NamedTuple):
    id: str
    target: str
    label: str
    origin: tuple
    basis: str
    subject: str = ""
    concept: str = ""

    @property
    def strength(self):
        return typed.BASES.index(self.basis)

    def report(self):
        return {"id": self.id, "target": self.target, "value": self.label,
                "origin": dict(self.origin), "basis": self.basis,
                "subject": self.subject, "concept": self.concept}


class Reading(NamedTuple):
    status: str
    subject: str = ""
    concept: str = ""
    lessons: tuple = ()
    claims: tuple = ()
    term: str = ""
    basis: str = ""
    alternatives: tuple = ()
    premises: tuple = ()

    @property
    def evidence(self):
        return self.premises + self.claims

    @property
    def values(self):
        return tuple(dict.fromkeys(c.label for c in self.claims))


def select(sid, rel, lessons, term, facts):
    """Take the strongest basis per target and the weakest across the answer.

    Compatible values do not compete for votes. Repetition changes neither
    bound. Bare assertions remain inspectable outside the public key.
    """
    if not facts:
        return Reading("missing", sid, rel, lessons, term=term)
    strengths = {}
    for c in facts:
        if c.basis != "assertion":
            strengths[c.target] = max(strengths.get(c.target, 0), c.strength)
    claims = tuple(c for c in facts if c.target in strengths)
    other = tuple(c for c in facts if c.target not in strengths)
    basis = typed.BASES[min(strengths.values(), default=0)]
    status = {"assertion": "unverified", "context": "tentative"}.get(basis, "answer")
    return Reading(status, sid, rel, lessons, claims, term, basis, other)


def chains(cells, observations):
    """Intersect explanations. One answer repeated cannot license transfer.

    Only follow single-valued, documented steps. A missing or conflicting
    link, a cycle, or two equally good explanations leave the goal open.
    """
    edges = defaultdict(dict)
    for (sid, relation), facts in cells.items():
        if len({c.target for c in facts}) == 1:
            best = max(facts, key=lambda c: c.strength)
            if best.basis in ("citation", "definition"):
                edges[sid][relation] = best

    def paths(sid, seen=()):
        for edge in edges.get(sid, {}).values():
            if edge.target in seen or edge.target == sid:
                continue
            yield (edge,)
            if len(seen) + 1 < typed.DEEP:
                for tail in paths(edge.target, seen + (sid,)):
                    yield (edge, *tail)

    groups = defaultdict(list)
    for rel, sid, label, lesson in observations:
        plans = {tuple(c.concept for c in path) for path in paths(sid)
                 if len(path) > 1 and path[-1].label == label}
        if plans:
            groups[rel].append((sid, label, lesson, plans))
    for rel, rows in groups.items():
        common = set.intersection(*(p for _, _, _, p in rows))
        if len(common) != 1 or len({s for s, *_ in rows}) < 2 or len({x for _, x, *_ in rows}) < 2:
            continue
        plan, = common
        by = tuple(k for _, _, k, _ in rows)
        for sid in edges:
            path, seen = [], {sid}
            at = sid
            for step in plan:
                edge = edges.get(at, {}).get(step)
                if edge is None or edge.target in seen:
                    break
                path.append(edge)
                at = edge.target
                seen.add(at)
            else:
                yield (sid, rel), (by, tuple(path))


def role(sid):
    return ((sid, ("term",), 0),)


def transfer(parser, lessons, questions):
    """Join two courses by a shared full reading, never by topic names.

    Short forms need two unambiguous links: cue -> topic -> predicate.
    No facts or answers from the other course enter the graph.
    """
    topics, predicates = defaultdict(set), defaultdict(dict)
    examples = {}
    for key, topic, cue, words, slot in questions:
        topics[cue].add(topic)
        if slot is None:
            continue
        examples.setdefault((topic, cue), key)
        masked = words[:slot] + (role("@subject"),) + words[slot+1:]
        for match in parser.read(masked):
            predicates[topic][match.frame[1]] = (*lessons[match.lesson], key)
    for (topic, cue), key in examples.items():
        if len(topics[cue]) == len(predicates[topic]) == 1:
            (rel, by), = predicates[topic].items()
            yield tuple(dict.fromkeys((*by, key))), (cue + (role("@subject"),), ("get", rel, "@subject", "?"))


class Reference:
    """An immutable snapshot shared by conversations. Only named subjects
    participate. Being the object of a claim does not introduce a new topic.
    """
    def __init__(self, paths, encode, stage, questions=()):
        self.encode = encode
        names, predicates, cells = defaultdict(list), defaultdict(set), defaultdict(list)
        with pour.classroom(paths, {"thing", "names", "concept", "witness", "claim", "lesson", "field"}) as school:
            for name, sid in school.c.execute("select distinct name,thing from alias order by name,thing"):
                parts = tuple(keys for keys, _ in encode(name))
                if not parts:
                    raise ValueError("empty reference name")
                term = " ".join(keys[0] for keys in parts)
                pattern = tuple(map(frozenset, parts))
                for key in parts[0]:
                    names[key].append((term, sid, pattern))
            # Uninterpreted fields are retained in the course but cannot train a
            # question or serve as an unconditional assertion.
            bases = {w: json.loads(body).get("basis", "assertion")
                     for w, body in school.c.execute("select name,body from witness")}
            rows = school.c.execute("""
                select c.ev, c.thing, c.concept, c.obj, t.label, k.many, c.sign, c.valid_from, c.valid_to, c.witness
                from claim c join concept k on k.name=c.concept left join thing t on t.sid=c.obj
                order by c.ev""")
            for ev, sid, rel, obj, label, many, sign, start, end, witness in rows:
                if not obj or sign != 1 or start or end:
                    raise ValueError("reference edges must be positive, undated links")
                key, origin = school.origin(ev)
                group = cells[sid, rel]
                if not many and group and group[0].target != obj:
                    raise ValueError(f"conflicting reference values for {sid}.{rel}")
                basis = bases.get(witness, "assertion")
                group.append(Statement(key, obj, label, tuple(origin.items()), basis, sid, rel))
                if basis != "assertion":
                    predicates[sid, label].add(rel)
            lessons = [(school.origin(ev)[0], json.loads(body)) for ev, body in
                       school.c.execute("select ev,body from other where type='lesson' order by ev")]
        self.names = MappingProxyType({k: tuple(v) for k, v in names.items()})
        self.cells = MappingProxyType({k: tuple(v) for k, v in cells.items()})
        sources, examples, indirect = [], [], []
        for key, row in lessons:
            if row["stage"] != stage or "key" not in row:
                continue
            # The key alone is never evidence. Recompute the candidates
            # after every replacement or withdrawal in the input batch.
            matches = {(words, ("get", rel, sid, "?"))
                       for sid, _, words in self.bindings(row["question"])
                       for rel in predicates.get((sid, row["key"]), ())}
            if len(matches) == 1:
                sources.append((key,))
                examples.extend(matches)
            elif not matches:
                indirect.append((key, row))
        direct = Alignment(examples, reorder=True, transfer=False)
        for by, example in transfer(direct, sources, questions):
            sources.append(by)
            examples.append(example)
        self.lessons = tuple(sources)
        self.parser = Alignment(examples, reorder=True, transfer=False)
        self.inferred = MappingProxyType(dict(chains(self.cells, self.observations(indirect))))

    def observations(self, lessons):
        for key, row in lessons:
            answer = self.direct(row["question"])
            if answer and answer.status == "missing":
                yield answer.concept, answer.subject, row["key"], key

    def bindings(self, text, *, any_case=False):
        """Collapse exactly one complete name. Keep every other word."""
        tokens = self.encode(text, any_case=any_case)
        words = tuple(forms for _, forms in tokens)
        for i, (keys, _) in enumerate(tokens):
            options = dict.fromkeys(entry for k in keys for entry in self.names.get(k, ()))
            for term, sid, parts in options:
                j = i + len(parts)
                if j <= len(tokens) and all(not w.isdisjoint(tokens[n][0]) for n, w in enumerate(parts, i)):
                    yield sid, term, words[:i] + (role(sid),) + words[j:]

    def direct(self, text):
        candidates = {}
        for _, term, words in self.bindings(text):
            for match in self.parser.read(words):
                candidates.setdefault(match.frame, (term, match.lesson))
        if not candidates:
            return None
        if len(candidates) != 1:
            return Reading("ambiguous")
        (_, rel, sid, _), (term, lesson) = next(iter(candidates.items()))
        claims = self.cells.get((sid, rel), ())
        return select(sid, rel, self.lessons[lesson], term, claims)

    def read(self, text):
        answer = self.direct(text)
        if not answer or answer.status not in ("missing", "unverified"):
            return answer
        chain = self.inferred.get((answer.subject, answer.concept))
        if not chain:
            return answer
        by, path = chain
        return answer._replace(status="answer", lessons=answer.lessons + by, claims=path[-1:],
                               premises=path[:-1], basis=min(path, key=lambda c: c.strength).basis)

    def unresolved(self, text):
        """An oblique mention can signal a gap, never authorize a claim."""
        subjects = {sid: term for sid, term, _ in self.bindings(text, any_case=True)}
        if len(subjects) == 1:
            sid, term = subjects.popitem()
            return Reading("unread", sid, term=term)
        if subjects:
            return Reading("ambiguous")
        return None
