"""Induce deterministic state changes and their conditions from demonstrations.

An event is an opaque symbol followed by its participants. A state maps
(relation, subject) to a value. A demonstration shows a state, an event,
and the observed writes, or None if the attempt was refused. No labels
in this file name particular entities, properties or actions.
"""
from collections import defaultdict
from itertools import combinations
from typing import NamedTuple


class Example(NamedTuple):
    event: tuple
    before: tuple
    writes: tuple | None

    @classmethod
    def of(cls, event, before, writes):
        if len(event) < 2:
            raise ValueError("each event needs participants")
        return cls(tuple(event), tuple(map(tuple, before)),
                   None if writes is None else tuple(map(tuple, writes)))


class Result(NamedTuple):
    status: str
    writes: tuple = ()
    reads: tuple = ()
    missing: tuple = ()
    invalidates: tuple = ()


def table(rows):
    state = {}
    for rel, entity, value in rows:
        if state.setdefault((rel, entity), value) != value:
            raise ValueError("incompatible values in one state")
    return state


def _features(args, state):
    """Atoms testing existence or equality to another participant."""
    for (rel, subject), value in state.items():
        for i, arg in enumerate(args):
            if subject == arg:
                yield rel, i, None
                for j, other in enumerate(args):
                    if value == other:
                        yield rel, i, j


def _conditions(yes, no):
    """All smallest conjunctions separating successes from refusals."""
    if not no:
        return (frozenset(),)
    present = set.intersection(*yes)
    absent = set.union(*no) - set.union(*yes)
    literals = [(a, True) for a in present] + [(a, False) for a in absent]
    covers = {lit: {i for i, row in enumerate(no) if (lit[0] in row) != lit[1]}
              for lit in literals}
    useful = [lit for lit in covers if covers[lit]]
    for size in range(1, min(len(useful), len(no)) + 1):
        choices = tuple(frozenset(c) for c in combinations(useful, size)
                        if len(set.union(*(covers[x] for x in c))) == len(no))
        if choices:
            return choices
    return ()


def _expressions(args, state, writes):
    """A value may be copied from a role or looked up via a role."""
    values = defaultdict(set)
    for i, arg in enumerate(args):
        values[arg].add((i, None))
        for (rel, subject), value in state.items():
            if arg == subject:
                values[value].add((i, rel))
    for rel, subject, value in writes:
        yield {(rel, i, j, ref) for i, x in enumerate(args) if x == subject
               for j, ref in values[value]}


class Rule:
    def __init__(self, examples):
        successes, refusals, effects = [], [], []
        for event, before, writes in examples:
            args, state = event[1:], table(before)
            features = set(_features(args, state))
            if writes is None:
                refusals.append(features)
            else:
                successes.append(features)
                table(writes)
                # No accidental dependence on the order of property reports.
                if len({r for r, _, _ in writes}) != len(writes):
                    raise ValueError("expected one write per relation")
                effects.append(tuple(_expressions(args, state, sorted(writes, key=lambda t: repr(t[0])))))
        self.guards = _conditions(successes, refusals) if successes else ()
        self.effects = ()
        if effects and len({len(row) for row in effects}) == 1:
            self.effects = tuple(set.intersection(*c) for c in zip(*effects))

    def predict(self, args, state, check):
        if not self.guards or not self.effects or not all(self.effects):
            return Result("conflict")
        if check:
            features = set(_features(args, state))
            unmet = [{(a, val) for a, val in guard if (a in features) != val}
                     for guard in self.guards]
            if any(unmet):
                if not all(unmet):
                    return Result("ambiguous")
                shared = set.intersection(*unmet)
                evidence = {(r, args[i]) for (r, i, _), _ in shared
                            if (r, args[i]) in state}
                if evidence:
                    return Result("blocked", reads=tuple(sorted(evidence, key=repr)))
                gaps = {(r, args[i]) for (r, i, _), val in shared
                        if val and (r, args[i]) not in state}
                return Result("blocked", missing=tuple(sorted(gaps, key=repr)))
        patch, reads, missing, invalidates = {}, set(), set(), set()
        if check:
            reads.update((r, args[i]) for guard in self.guards
                         for (r, i, _), val in guard if val)
        for choices in self.effects:
            targets = {(rel, args[i]) for rel, i, _, _ in choices}
            if len(targets) != 1:
                return Result("ambiguous")
            target = targets.pop()
            outcomes, gaps = set(), set()
            for rel, i, j, via in choices:
                value = args[j]
                if via is not None:
                    key = via, value
                    if key not in state:
                        gaps.add(key)
                        continue
                    reads.add(key)
                    value = state[key]
                outcomes.add(value)
            if len(outcomes) > 1:
                return Result("ambiguous")
            if gaps:
                # An observed change supersedes the old value, even when its
                # replacement depends on an unobserved fact. Never execute it.
                missing.update(gaps)
                invalidates.add(target)
            else:
                patch[target] = outcomes.pop()
        return Result("missing" if missing else "ok",
                      tuple((r, x, v) for (r, x), v in patch.items()),
                      tuple(sorted(reads, key=repr)), tuple(sorted(missing, key=repr)),
                      tuple(sorted(invalidates, key=repr)))


class Dynamics:
    def __init__(self, examples, *, changes=None):
        # Optional demonstrations at the level of an effect. The first role
        # of an action is its agent in a course with this convention.
        self.changes = changes
        groups = defaultdict(set)
        for row in examples:
            groups[row.event[0], len(row.event)].add(row)
        self.rules = {k: Rule(rows) for k, rows in groups.items()}

    def predict(self, state, event, *, check=True):
        rule = self.rules.get((event[0], len(event)))
        result = rule.predict(event[1:], state, check) if rule else Result("unknown")
        if not check or not self.changes or result.status != "ok":
            return result
        reads = set(result.reads)
        for rel, subject, value in result.writes:
            step = (rel, event[1], subject, value)
            if (rel, len(step)) not in self.changes.rules:
                continue
            permit = self.changes.predict(state, step)
            if permit.status != "ok":
                return permit._replace(writes=(), invalidates=())
            if permit.writes != ((rel, subject, value),):
                return Result("conflict")
            reads.update(permit.reads)
        return result._replace(reads=tuple(sorted(reads, key=repr)))

    def fields(self, event):
        rule = self.rules.get((event[0], len(event)))
        return {r for effect in rule.effects for r, *_ in effect} if rule else set()

    def plans(self, state, goal, options, limit=2):
        """All shortest ways to enable and perform goal, using only offered steps."""
        pool = tuple(dict.fromkeys(options))
        queue = [(state, ())]
        for depth in range(limit):
            found = [path + (goal,) for scene, path in queue
                     if self.predict(scene, goal).status == "ok"]
            if found:
                return tuple(found)
            if depth + 1 == limit or not queue:
                break
            after = []
            for scene, path in queue:
                for step in pool:
                    r = self.predict(scene, step)
                    if r.status == "ok":
                        changed = scene | table(r.writes)
                        if changed != scene:
                            after.append((changed, path + (step,)))
            queue = after
        return ()
