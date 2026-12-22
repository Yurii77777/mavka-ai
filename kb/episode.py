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
    unheard: tuple = ()  # the sentences of the turn that were not read


def kind(key):
    """A part taken from a counted group has a key of its own. What it is stays before the mark."""
    return key.partition("#")[0] if type(key) is str else key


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
        lost = tuple((relation, x) for x in self.members(relation, subject) if self.facts[relation, x] == value)
        proof = self.record(("deny", *row), (), reads, lost, source)
        self.departed.setdefault((relation, value, subject), proof)
        return proof

    def members(self, relation, subject):
        """The things of one name that are held apart: a counted group and the parts taken from it."""
        return [x for r, x in self.facts if r == relation and kind(x) == subject]

    def grouped(self, relation, subject):
        found = self.members(relation, subject)
        return bool(found) and (found != [subject] or (relation, subject) in self.units)

    def doubt(self, subject):
        """Something was said of a counted thing and not understood: how many there are is not known any more."""
        for relation, x in list(self.facts):
            if kind(x) == subject and self.grouped(relation, subject):
                self.units[relation, x] = None

    def observe(self, event, size, reads=(), source=None):
        """So many of a thing are seen at a place, when a group of them is known already."""
        relation, subject, value = event
        found = self.members(relation, subject)
        here = next((x for x in found if self.facts[relation, x] == value), None)
        moved = here is None and (size is None or [self.units.get((relation, x), 1) for x in found] == [size])
        others = [x for x in found if x != here]
        key = here or (subject if moved else f"{subject}#{len(self.history)}")
        lost = tuple((relation, x) for x in others if x != key) if moved else ()
        proof = self.record(event, ((relation, key, value),), reads, lost, source, size=size)
        if here is None and not moved:
            # They may have come from the group or not: how many are left there was not said.
            for x in others:
                self.units[relation, x] = None
        return proof

    def part(self, event, relation, whole, value, count, reads=(), source=None):
        """Move so many of a group to another place. The rest stays, and equal things met there join."""
        size = self.units.get((relation, whole), 1)
        rest = None if size is None else size - count
        there = next((x for x in self.members(relation, kind(whole)) if x != whole and self.facts[relation, x] == value), None)
        moved = there or (whole if rest == 0 else f"{kind(whole)}#{len(self.history)}")
        joined = self.units.get((relation, there), 1) if there else 0
        total = None if joined is None else joined + count
        writes, sizes = [(relation, moved, value)], {moved: total}
        if moved != whole and rest != 0:
            writes.append((relation, whole, self.facts[relation, whole]))
            sizes[whole] = rest
        gone = ((relation, whole),) if moved != whole and rest == 0 else ()
        proof = self.record(event, writes, (*reads, (relation, whole), (relation, moved)), gone, source)
        for x, n in sizes.items():
            if n != 1:
                self.units[relation, x] = n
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
        found = self.members(relation, entity)
        if len(found) > 1 or found and found != [entity]:
            ends = [self.walk(relation, x) if x != entity else self._walk(relation, x) for x in found]
            by = tuple(sorted({i for r in ends for i in r.by}))
            if any(r.status != "answer" for r in ends):
                return next(r for r in ends if r.status != "answer")
            return Reply("answer", tuple(dict.fromkeys(v for r in ends for v in r.values)), by)
        return self._walk(relation, entity)

    def _walk(self, relation, entity):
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
            if len(values) == len(args) and all(a in ("?", "_") or a in (b, kind(b))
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
            if value == group and which in ("?", x, kind(x)):
                members.append(x)
                by.update(proof)
        for (rel, old, x), proof in self.departed.items():
            if (rel, old) == (relation, group) and which in ("?", x, kind(x)):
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
