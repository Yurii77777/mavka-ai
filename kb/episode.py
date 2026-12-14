"""A finite relational scene with a proof for each live value and an event history."""
from collections import defaultdict
from dataclasses import dataclass, field
from typing import NamedTuple
from dynamics import table


class Reply(NamedTuple):
    status: str
    values: tuple = ()
    by: tuple = ()
    frame: tuple = ()
    incomplete: bool = False


class Scale:
    """Read small groups with a trained observer. Compare by a taught strict order."""
    def __init__(self, observer, smaller):
        self.observer = observer
        order = set(map(tuple, smaller))
        while True:
            extra = {(a, c) for a, b in order for v, c in order if v == b}
            if extra <= order:
                break
            order.update(extra)
        if any(a == b for a, b in order):
            raise ValueError("inconsistent order")
        self.order = order

    def measure(self, rows):
        return self.observer.read(rows).word

    def compare(self, a, b):
        if a is None or b is None:
            return None
        if a == b:
            return 0
        if (a, b) in self.order:
            return -1
        if (b, a) in self.order:
            return 1
        return None


class Step(NamedTuple):
    event: tuple
    by: tuple
    source: object


@dataclass
class Scene:
    facts: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    history: list = field(default_factory=list)

    departed: dict = field(default_factory=dict)

    def copy(self):
        return Scene(self.facts.copy(), self.sources.copy(), self.history.copy(), self.departed.copy())

    def known(self, value):
        return any(value in step.event[1:] for step in self.history)

    def evidence(self, keys):
        return tuple(sorted({i for key in keys for i in self.sources.get(key, ())}))

    def record(self, event, writes, reads=(), invalidates=(), source=None):
        patch = table(writes)
        proof = (*self.evidence(reads), len(self.history))
        self.history.append(Step(event, proof, source))
        for key in (*patch, *invalidates):
            if key in self.facts and self.facts[key] != patch.get(key):
                rel, subject = key
                self.departed[rel, self.facts.pop(key), subject] = tuple(
                    sorted(set(proof) | set(self.sources[key])))
            self.sources[key] = proof
        for (rel, subject), value in patch.items():
            self.departed.pop((rel, value, subject), None)
        self.facts.update(patch)
        return proof

    def walk(self, relation, entity):
        """Follow a functional relation until an endpoint, a gap, or a cycle."""
        seen, by = set(), set()
        while (relation, entity) in self.facts:
            if entity in seen:
                return Reply("cycle")
            seen.add(entity)
            by.update(self.sources[relation, entity])
            entity = self.facts[relation, entity]
        if (relation, entity) in self.sources or not seen:
            by.update(self.sources.get((relation, entity), ()))
            return Reply("missing", by=tuple(sorted(by)))
        return Reply("answer", (entity,), tuple(sorted(by)))

    def rows(self, rel):
        for (r, subject), value in self.facts.items():
            if rel == r:
                yield (subject, value), self.sources[r, subject]

    def project(self, rel, args, latest=False):
        """Return distinct matches and retain only the evidence that yielded them."""
        index = args.index("?")
        rows = (self.rows(rel) if not latest else
                ((s.event[1:], s.by) for s in reversed(self.history) if s.event[0] == rel))
        hits, proof = [], set()
        for values, by in rows:
            if len(values) == len(args) and all(a in ("?", "_") or a == b
                                                for a, b in zip(args, values)):
                if values[index] == "?":
                    return Reply("missing", by=by)
                hits.append(values[index])
                proof.update(by)
                if latest:
                    break
        if not hits:
            return Reply("missing")
        return Reply("answer", tuple(dict.fromkeys(hits)), tuple(sorted(proof)))

    def group(self, rel):
        groups, by = defaultdict(list), set()
        for (x, y), evidence in self.rows(rel):
            groups[y].append(x)
            by.update(evidence)
        if not groups:
            return Reply("missing")
        return Reply("groups", tuple((v, tuple(xs)) for v, xs in groups.items()), tuple(sorted(by)))

    def inventory(self, relation, group):
        # Closed inventory of the play session, and only for introduced groups.
        if not self.known(group):
            return Reply("missing")
        result = self.project(relation, ("?", group))
        by = set(result.by)
        for (rel, old, _), proof in self.departed.items():
            if (rel, old) == (relation, group):
                by.update(proof)
        return Reply("answer" if result.values else "empty", result.values, tuple(sorted(by)))

    def quantity(self, scale, relation, group):
        result = self.inventory(relation, group)
        if result.status == "missing":
            return result
        word = scale.measure(tuple((x, group, relation) for x in result.values))
        if word is None:
            return Reply("outside")
        return Reply("answer", (word,), result.by)

    def compare(self, scale, relation, left, right):
        a, b = (self.quantity(scale, relation, group) for group in (left, right))
        for result in (a, b):
            if result.status != "answer":
                return result
        sign = scale.compare(a.values[0], b.values[0])
        if sign is None:
            return Reply("unknown")
        by = tuple(sorted(set(a.by) | set(b.by)))
        return Reply("comparison", (left, right, sign, a.values[0], b.values[0]), by)
