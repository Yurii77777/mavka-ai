"""Fit question readings from a small, independently sourced graph.

Lessons give a question and an observed answer, never a predicate. First
ground direct questions, then look for a common path explaining observations
of the same question on other subjects. Names are independent of coverage.
"""
from collections import defaultdict
import json
from types import MappingProxyType
from typing import NamedTuple

from alignment import Alignment, contrasts
import pour
import proof
import typed


class Statement(NamedTuple):
    id: str
    target: str
    label: str
    origin: tuple
    basis: str
    subject: str = ""
    concept: str = ""
    witness: str = ""

    @property
    def strength(self):
        return typed.BASES.index(self.basis)

    def report(self):
        return {"id": self.id, "target": self.target, "value": self.label,
                "origin": dict(self.origin), "basis": self.basis,
                "subject": self.subject, "concept": self.concept, "witness": self.witness}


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
    proposed: str = ""
    counter: Statement | None = None

    @property
    def evidence(self):
        return self.premises + self.claims + ((self.counter,) if self.counter else ())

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


def vocabulary(rows, encode):
    index = defaultdict(list)
    for name, sid in rows:
        parts = tuple(keys for keys, _ in encode(name))
        if not parts:
            raise ValueError("empty reference name")
        term = " ".join(keys[0] for keys in parts)
        pattern = tuple(map(frozenset, parts))
        for key in parts[0]:
            index[key].append((term, sid, pattern))
    return MappingProxyType({k: tuple(v) for k, v in index.items()})


def mentions(index, tokens):
    for i, (keys, _) in enumerate(tokens):
        options = dict.fromkeys(entry for k in keys for entry in index.get(k, ()))
        for term, sid, parts in options:
            j = i + len(parts)
            if j <= len(tokens) and all(not w.isdisjoint(tokens[n][0]) for n, w in enumerate(parts, i)):
                yield i, j, sid, term


def edits(parser):
    """Learn one reversible substitution or one optional modifier per reading.

    Require a short reading and two different expansions before treating
    a shared grammatical feature as optional. Repetitions add no evidence.
    """
    learned = defaultdict(dict)
    patterns = (item for bucket in parser.patterns.values() for item in bucket)
    for goal, symbol, other, pair in contrasts(patterns):
        learned[symbol].setdefault((goal, other), pair)
    expansions = defaultdict(dict)
    for n, (words, frame) in enumerate(parser.lessons):
        for i, word in enumerate(words):
            shorter = parser.read(words[:i] + words[i+1:])
            if len(shorter) != 1 or shorter[0].frame != frame:
                continue
            forms = frozenset((key, tag) for key, tag, _ in word)
            for symbol in forms:
                expansions[shorter[0].lesson, symbol].setdefault(forms, n)
    for (short, symbol), variants in expansions.items():
        if len(variants) > 1:
            goal = parser.lessons[short][1][:2]
            learned[symbol].setdefault((goal, None), (short, *variants.values()))
    return {k: tuple(v.items()) for k, v in learned.items()}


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
        predicates, cells = defaultdict(set), defaultdict(list)
        with pour.classroom(paths, {"thing", "names", "concept", "witness", "claim", "lesson", "field"}) as school:
            aliases = list(school.c.execute("select distinct name,thing from alias order by name,thing"))
            # Uninterpreted fields are retained in the course but cannot train a
            # question or serve as an unconditional assertion.
            single = {r for r, in school.c.execute("select name from concept where not many")}
            bases, partitions = {}, {}
            for w, body, ev in school.c.execute("select name,body,ev from witness"):
                descriptor = json.loads(body)
                bases[w] = descriptor.get("basis", "assertion")
                ranks = descriptor.get("partitions")
                if ranks:
                    _, source = school.origin(ev)
                    if not source.get("rev") or not ranks.keys() <= single:
                        raise ValueError("a partition requires a version and single-valued ranks")
                    tables = MappingProxyType({k: MappingProxyType(v) for k, v in ranks.items()})
                    partitions[w] = source["source"], source["rev"], tables
            self.partitions = MappingProxyType(partitions)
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
                group.append(Statement(key, obj, label, tuple(origin.items()), basis, sid, rel, witness))
                if basis != "assertion":
                    predicates[sid, label].add((rel, obj))
            lessons = [(school.origin(ev)[0], json.loads(body)) for ev, body in
                       school.c.execute("select ev,body from other where type='lesson' order by ev")]
        self.names = vocabulary(aliases, encode)
        labels = {(c.label, c.target) for facts in cells.values() for c in facts}
        self.targets = vocabulary(sorted(labels.union(aliases)), encode)
        self.cells = MappingProxyType({k: tuple(v) for k, v in cells.items()})
        sources, examples, indirect = [], [], []
        for key, row in lessons:
            if row["stage"] != stage or "key" not in row:
                continue
            # The key alone is never evidence. Recompute the candidates
            # after every replacement or withdrawal in the input batch.
            matches = {(words, ("get" if value == "?" else "check", rel, sid, value))
                       for sid, _, value, words in self.bindings(row["question"])
                       for rel, obj in predicates.get((sid, row["key"]), ())
                       if value == "?" or value == ("target", obj)}
            # If the answer occurs in the question, bind it as an argument.
            # It must not become a fixed word in an open question.
            matches = {m for m in matches if m[1][0] == "check"} or matches
            if len(matches) == 1:
                sources.append((key,))
                examples.extend(matches)
            elif not matches:
                indirect.append((key, row))
        direct = Alignment(examples, reorder=True, transfer=False)
        self.edits = MappingProxyType(edits(direct))
        for by, example in transfer(direct, sources, questions):
            sources.append(by)
            examples.append(example)
        self.lessons = tuple(sources)
        self.parser = Alignment(examples, reorder=True, transfer=False)
        # At most two names collapse to roles, and one modifier can be extra.
        # Skip impossible lengths before forming a product of mentions.
        spans = (max((len(p) for rows in index.values() for _, _, p in rows), default=1)
                 for index in (self.names, self.targets))
        self.limit = max(self.parser.patterns, default=0) + sum(spans) - 1
        self.inferred = MappingProxyType(dict(chains(self.cells, self.observations(indirect))))

    def observations(self, lessons):
        for key, row in lessons:
            answer = self.direct(row["question"])
            if answer and answer.status == "missing":
                yield answer.concept, answer.subject, row["key"], key

    def bindings(self, text, limit=None):
        """Try one subject and, in an explicit question, one disjoint proposed value."""
        tokens = self.encode(text, any_case=True)
        if limit is not None and len(tokens) > limit:
            return
        words = tuple(forms for _, forms in tokens)
        targets = None
        for i, j, sid, term in mentions(self.names, tokens):
            yield sid, term, "?", words[:i] + (role(sid),) + words[j:]
            if targets is None:
                targets = tuple(mentions(self.targets, tokens)) if text.rstrip().endswith("?") else ()
            for start, end, obj, _ in targets:
                if start < j and end > i:
                    continue
                value = ("target", obj)
                first, last = sorted(((i, j, sid), (start, end, value)))
                yield sid, term, value, (words[:first[0]] + (role(first[2]),) + words[first[1]:last[0]]
                                         + (role(last[2]),) + words[last[1]:])

    def align(self, words):
        direct = self.parser.read(words, by_lesson=True)
        if direct:
            for match in direct:
                yield match, self.lessons[match.lesson]
            return
        for i, word in enumerate(words):
            for key, tag, cost in word:
                for (shape, other), pair in self.edits.get((key, tag), ()):
                    if other is None and any(k == key for j, w in enumerate(words) if j != i for k, _, _ in w):
                        continue
                    replacement = () if other is None else (((other, tag, cost),),)
                    for match in self.parser.read(words[:i] + replacement + words[i+1:], by_lesson=True):
                        if match.frame[:2] == shape:
                            by = dict.fromkeys(k for n in (match.lesson, *pair) for k in self.lessons[n])
                            yield match, tuple(by)

    def direct(self, text):
        candidates = {}
        for sid, term, value, words in self.bindings(text, self.limit):
            for match, by in self.align(words):
                if match.frame[2:] == (sid, value):
                    # Equally good demonstrations justify one interpretation.
                    # Preserve their IDs without multiplying the factual evidence.
                    _, support = candidates.setdefault(match.frame, (term, {}))
                    support.update(dict.fromkeys(by))
        if not candidates:
            return None
        if len(candidates) != 1:
            return Reading("ambiguous")
        (mode, rel, sid, value), (term, by) = next(iter(candidates.items()))
        claims = self.cells.get((sid, rel), ())
        proposed = value[1] if mode == "check" else ""
        if proposed:
            claims = tuple(c for c in claims if c.target == proposed)
        return select(sid, rel, tuple(by), term, claims)._replace(proposed=proposed)

    def read(self, text):
        answer = self.direct(text)
        if not answer:
            return answer
        chain = self.inferred.get((answer.subject, answer.concept))
        if not chain:
            return answer
        by, path = chain
        if answer.proposed:
            rule = proof.partition(self, answer.concept, path)
            if rule and answer.proposed in rule["rank_ids"]:
                task = proof.Task("check", answer.subject, answer.concept, answer.proposed, 1)
                result = proof.resolve(self, task, rule)
                if result.state == "no":
                    return answer._replace(status="answer", lessons=answer.lessons + by,
                                           premises=path, counter=result.facts[-1],
                                           basis=min(result.facts, key=lambda c: c.strength).basis)
                if result.state == "?" and answer.status != "unverified":
                    return answer._replace(status="missing", claims=(), basis="")
        if answer.status not in ("missing", "unverified"):
            return answer
        if answer.proposed and path[-1].target != answer.proposed:
            return answer
        return answer._replace(status="answer", lessons=answer.lessons + by, claims=path[-1:],
                               premises=path[:-1], basis=min(path, key=lambda c: c.strength).basis)

    def distinction(self, reading):
        actual, proposed = reading.premises[-1], reading.counter
        source, rev, tables = self.partitions[actual.witness]
        ids = tables[actual.concept]
        return {"source": source, "rev": rev, "rank": actual.concept,
                "actual": ids[actual.target], "proposed": ids[proposed.target]}

    def unresolved(self, text):
        """A mention alone can signal a gap, never authorize a claim."""
        subjects = {sid: term for _, _, sid, term in mentions(self.names, self.encode(text, any_case=True))}
        if len(subjects) == 1:
            sid, term = subjects.popitem()
            return Reading("unread", sid, term=term)
        if subjects:
            return Reading("ambiguous")
        return None
