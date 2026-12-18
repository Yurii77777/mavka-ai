"""Infer a read's omitted participant and time from contrastive demonstrations."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

from alignment import Alignment, Pattern, covered, edges
from episode import Scene

BEFORE, NOW = range(2)


def fits(goal, row):
    return len(row) + 1 == len(goal) and all(
        x in ("?", "_", None) or x == v for x, v in zip(goal[1:], row))


@dataclass(frozen=True)
class Scope:
    """Last relevant goal and changed rows on either side of one transaction.

    Game copies the live scene on every turn, so its predecessor is read-only.
    No scope holds an older scope.
    """
    goal: tuple = ()
    earlier: Scene | None = None
    sides: tuple = ((), ())
    moment: int = NOW

    def advance(self, before, after):
        if before.parent is not after.parent:
            return Scope()
        a, b = before.scene, after.scene
        if len(a.history) == len(b.history):
            return self
        keys = [k for k, proof in b.sources.items() if a.sources.get(k) != proof]
        sides = tuple(tuple((*k, s.facts[k]) for k in keys if k in s.facts) for s in (a, b))
        related = any(fits(self.goal, row) for side in sides for row in side)
        return Scope(after.previous or (self.goal if related else ()), a, sides)

    def bindings(self, frame, directions):
        """An established topic takes precedence over incidental participants."""
        k = frame.index(None)
        if self.goal:
            masked = (*self.goal[2:k], None, *self.goal[k+1:])
            if len(frame) == len(self.goal) and frame[2:] == masked and self.goal[k] not in (None, "?", "_"):
                yield self.goal[k]
            return
        for side in sorted(directions):
            for row in self.sides[side]:
                if fits(frame, row):
                    yield row[k-1]


def project(p):
    """Remove one spoken participant, preserving the position of the answer."""
    roles = [i for i, slot in enumerate(p.slots) if slot is not None]
    if len(roles) == 1 and "?" in p.frame:
        pos, = roles
        k = p.slots[pos]
        words = p.words[:pos] + p.words[pos+1:]
        return Pattern((*p.frame[:k], None, *p.frame[k+1:]), (None,) * len(words), words)


def symbol(word):
    return frozenset((v, tag) for v, tag, _ in word)


def includes(words, p, alternatives):
    return covered(list(edges(p, words, True, alternatives)))


def residuals(stem, words):
    """Only training enumerates subsets of a demonstrated question."""
    for kept in combinations(range(len(words)), len(stem.words)):
        if includes(tuple(words[i] for i in kept), stem, {}):
            yield frozenset(symbol(w) for i, w in enumerate(words) if i not in kept)


def learn(stems, episodes):
    """Intersect the supported (answer time, side supplying the role) pairs."""
    rules = {}
    for index, words, goal, sides, values, expected in episodes:
        cues = {c for p in stems[index] for c in residuals(p, words)}
        if len(cues) != 1 or not all(cues):
            raise ValueError("no unique edit in demonstration")
        cue, = cues
        # Keep every explanation. Equal outcomes cannot teach a time.
        valid = {(t, d) for t, v in enumerate(values) if v == expected
                 for d, rows in enumerate(sides) if any(fits(goal, row) for row in rows)}
        rules[cue] = rules.get(cue, valid) & valid
    return rules


def reductions(patterns, alternatives):
    """Omit an anchor only with a witness for the same participant in both forms."""
    for stem, short in patterns:
        for other, long in patterns:
            if (short.frame != long.frame or len(stem.words) >= len(other.words)
                    or not includes(long.words, short, alternatives)):
                continue
            k = stem.frame.index(None)
            for target, full in patterns:
                if (target.frame == other.frame and len(target.words) == len(other.words)
                        and includes(target.words, other, alternatives)):
                    role = full.words[full.slots.index(k)]
                    yield tuple(role if s == k else w for w, s in zip(short.words, short.slots)), full.frame


class Follow:
    """Compose learned edits with existing question forms, never with actions."""

    def __init__(self, parser, views, demonstrations):
        self.parser, self.views = parser, views
        self.stems = defaultdict(list)
        by_lesson, patterns = defaultdict(list), []
        for bucket in parser.patterns.values():
            for i, p in bucket:
                s = project(p)
                if s and p.frame[0] in views:
                    self.stems[len(s.words)].append(s)
                    by_lesson[i].append(s)
                    patterns.append((s, p))
        self.short = Alignment(reductions(patterns, parser.alternatives), reorder=True, transfer=False)
        # Abstract the relation only when the operator and its anchors are
        # shared across distinct fields with the same argument structure.
        self.shared = {s for s, _ in patterns for t, _ in patterns
                       if s.frame[0] == t.frame[0] and s.frame[2:] == t.frame[2:]
                       and s.frame[1] != t.frame[1] and includes(t.words, s, parser.alternatives)}
        self.rules = learn(by_lesson, demonstrations)
        self.symbols = {s for cue in self.rules for s in cue}
        self.optional = {w for a, left in self.rules.items() for b, right in self.rules.items()
                         if a > b and left and left == right for w in a - b}

    def complete(self, forms, scope, directions):
        found = {}
        for p in forms:
            f = p.frame
            k = f.index(None)
            rel = scope.goal[1] if scope.goal and p in self.shared else f[1]
            for x in scope.bindings(f, directions):
                found[f[0], rel, *f[2:k], x, *f[k+1:]] = None
        same = tuple(f for f in found if f[1:2] == scope.goal[1:2])
        return same or tuple(found)

    def marked(self, word):
        possible = symbol(word)
        return {s for s in self.symbols if s & possible}

    def read(self, words, scope, direct=()):
        """Every token needs an explanation. Only pure views are candidates."""
        marked = [self.marked(w) for w in words]
        cue = set().union(*marked)
        if not cue:
            short = not direct and self.short.read(words)
            return (tuple(m.frame for m in short), NOW) if short else None
        evidence = [key for key in self.rules if key <= cue]
        if not evidence or not cue <= self.optional.union(*evidence):
            return None
        rest = tuple(w for w, used in zip(words, marked) if not used)
        explicit = tuple(m.frame for m in self.parser.read(rest) if m.frame[0] in self.views)
        explicit = explicit or tuple(m.frame for m in self.short.read(rest))
        forms = [p for p in self.stems.get(len(rest), ()) if includes(rest, p, self.parser.alternatives)]
        if not explicit and not forms:
            return None
        valid = set.intersection(*(self.rules[k] for k in evidence))
        moments = {t for t, _ in valid}
        if len(moments) != 1:
            return (), None
        moment, = moments
        choices = explicit or self.complete(forms, scope, {d for _, d in valid})
        preferred = tuple(f for f in choices if f in direct)
        return preferred or choices, moment
