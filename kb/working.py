"""One unfinished question. All choices and labels come from its live context."""
from dataclasses import dataclass, replace
from itertools import product
from operator import and_, or_, sub


def replace_set(previous, evidence):
    return evidence


def matches(objects, clauses):
    """Conjunction of terms, disjunction of lexical readings of one term."""
    return tuple(frozenset(k for k, marks in objects.items() if all(t & marks for t in terms))
                 for terms in clauses)


def evaluate(ops, pool, live, evidence):
    # For each possible prior membership, try both possible evidence bits.
    # Their union is the domain of the whole reply, including after a correction.
    first = ops[0]
    domain = first(live, pool) | first(live, frozenset())
    result = live
    for op, group in zip(ops, evidence, strict=True):
        result = op(result, group)
    return result & domain, domain


def learn(objects, lessons):
    """Infer set operations from before/after selections, with no operation labels.

    Only demonstrations introduce operators. A live reply can neither teach
    a shared rule nor branch the search over unknown symbols.
    """
    pool = frozenset(objects)
    models = [{}]
    for before, parts, after in lessons:
        cues, clauses = zip(*parts)
        groups = matches(objects, clauses)
        if not all(groups) or not pool.issuperset(before) or not pool.issuperset(after):
            raise ValueError("ungrounded demonstration")
        new = tuple(dict.fromkeys(c for c in cues if c not in models[0]))
        kept = []
        for m in models:
            for ops in product((and_, sub, or_, replace_set), repeat=len(new)):
                candidate = m | dict(zip(new, ops))
                rules = tuple(candidate[c] for c in cues)
                result, _ = evaluate(rules, pool, frozenset(before), groups)
                if result == frozenset(after):
                    kept.append(candidate)
        if not kept:
            raise ValueError("inconsistent demonstrations")
        models = kept
    return tuple(models)


@dataclass(frozen=True, slots=True)
class Hint:
    clauses: tuple
    readings: frozenset
    follow: bool = False
    standalone: bool = False

    @classmethod
    def read(cls, models, parts, **flags):
        cues, clauses = zip(*parts)
        if all(c in models[0] for c in cues):
            return cls(clauses, frozenset(tuple(m[c] for c in cues) for m in models), **flags)


@dataclass(frozen=True, slots=True)
class Question:
    goal: tuple                 # one open role, represented by None
    pool: tuple                 # original alternatives, in presentation order
    live: tuple                 # still compatible with the dialogue
    used: frozenset = frozenset()   # positive descriptions that narrowed it
    common: frozenset = frozenset() # constraints already imposed by the goal
    issue: str = ""             # feedback for this turn only

    @classmethod
    def open(cls, goal, alternatives, *, common=()):
        pool = tuple(dict.fromkeys(alternatives))
        return cls(goal, pool, pool, common=frozenset(common))

    @classmethod
    def between(cls, frames):
        """A choice of referent must not also choose an action or relation."""
        if not frames or len({len(f) for f in frames}) != 1:
            return None
        changes = [i for i, col in enumerate(zip(*frames)) if len(set(col)) > 1]
        if len(changes) != 1 or changes[0] < 2:
            return None
        i = changes[0]
        goal = (*frames[0][:i], None, *frames[0][i+1:])
        return cls.open(goal, (f[i] for f in frames))

    def fill(self, key):
        if key in self.live:
            return tuple(key if x is None else x for x in self.goal)

    @property
    def resolved(self):
        return len(self.live) == 1

    def split(self, features):
        """Find two disjoint, exhaustive descriptions. Minimize the larger branch."""
        if len(self.live) <= 2:
            return ()
        groups = {}
        for i, key in enumerate(self.live):
            for feature in features(key):
                if feature in self.common:
                    continue
                groups[feature] = groups.get(feature, 0) | (1 << i)
        # Index by coverage so each complement takes one lookup.
        names = {groups[k]: k for k in sorted(groups, reverse=True)}
        all_bits = (1 << len(self.live)) - 1
        choices = ((max(m.bit_count(), len(self.live) - m.bit_count()), name, names[m ^ all_bits])
                   for m, name in names.items() if m ^ all_bits in names)
        return min(choices, default=())[1:]

    def refine(self, hint, describe):
        """Apply only evidence whose surviving interpretations agree."""
        if not hint or self.resolved and not hint.follow:
            return None
        objects = {k: describe(k) | self.common for k in self.pool}
        evidence = matches(objects, hint.clauses)
        if not all(evidence):
            return None if hint.standalone or self.resolved else replace(self, issue="unmatched")
        pool = frozenset(objects)
        live = pool if self.resolved else frozenset(self.live)
        outcomes = {evaluate(ops, pool, live, evidence) for ops in hint.readings}
        # No precedence between different connectives has been demonstrated.
        if len(outcomes) != 1 or any(len(set(ops[1:])) > 1 for ops in hint.readings):
            pending = replace(self, live=self.pool, used=frozenset()) if self.resolved else self
            return replace(pending, issue="ambiguous")
        keep, domain = outcomes.pop()
        if not keep:
            return replace(self, live=self.pool, used=frozenset(), issue="incompatible")
        used = self.used if not self.resolved and domain == live else frozenset()
        support = (term & objects[k] for terms, group in zip(hint.clauses, evidence)
                   for k in keep & group for term in terms)
        return replace(self, live=tuple(k for k in self.pool if k in keep),
                       used=used.union(*support) - self.common, issue="")
