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

    def measure(self, rows, units=None):
        if units:
            # One distinct observation per member, regardless of how often
            # its group was reported. Never expand an unbounded input numeral.
            limit = max((len(s) for s, _ in self.observer.lessons), default=0)
            if sum(units.get(x, 1) for x, *_ in rows) > limit:
                return None
            rows = tuple(((x, i), *features) for x, *features in rows
                         for i in range(units.get(x, 1)))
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
    units: dict = field(default_factory=dict)

    def copy(self):
        return Scene(self.facts.copy(), self.sources.copy(), self.history.copy(), self.departed.copy(),
                     self.units.copy())

    def deny(self, row, reads=(), source=None):
        """Exclude a particular value. No alternative value follows from this."""
        relation, subject, value = row
        key = relation, subject
        lost = (key,) if self.facts.get(key) == value else ()
        proof = self.record(("deny", *row), (), reads, lost, source)
        self.departed.setdefault((relation, value, subject), proof)
        return proof

    def known(self, value):
        return any(step.event[0] != "deny" and value in step.event[1:] for step in self.history)

    def evidence(self, keys):
        return tuple(sorted({i for key in keys for i in self.sources.get(key, ())}))

    def record(self, event, writes, reads=(), invalidates=(), source=None, *, size=1):
        patch = table(writes)
        proof = (*self.evidence(reads), len(self.history))
        self.history.append(Step(event, proof, source))
        for key in (*patch, *invalidates):
            # Cardinality belongs to the observation, not to the word.
            self.units.pop(key, None)
            if key in self.facts and self.facts[key] != patch.get(key):
                rel, subject = key
                self.departed[rel, self.facts.pop(key), subject] = tuple(
                    sorted(set(proof) | set(self.sources[key])))
            self.sources[key] = proof
        for (rel, subject), value in patch.items():
            self.departed.pop((rel, value, subject), None)
            if size != 1:
                self.units[rel, subject] = size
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

    def inventory(self, relation, group, which="?"):
        members, by = [], set()
        for (x, value), proof in self.rows(relation):
            if value == group and which in ("?", x):
                members.append(x)
                by.update(proof)
        for (rel, old, x), proof in self.departed.items():
            if (rel, old) == (relation, group) and which in ("?", x):
                by.update(proof)
        # Excluding one member does not establish an empty container.
        # It supports a question restricted to that member alone.
        if not self.known(group) and (which == "?" or not by):
            return Reply("missing", by=tuple(sorted(by)))
        return Reply("answer" if members else "empty", tuple(members), tuple(sorted(by)))

    def quantity(self, scale, relation, group, which="?"):
        result = self.inventory(relation, group, which)
        if result.status == "missing":
            return result
        if which != "?" and not result.by and not self.known(which):
            return Reply("missing")
        sizes = {x: self.units[relation, x] for x in result.values if (relation, x) in self.units}
        if None in sizes.values():
            return Reply("missing", by=result.by)
        rows = tuple((x, group, relation) for x in result.values)
        word = scale.measure(rows, sizes)
        if word is None:
            return Reply("outside", by=result.by)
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
