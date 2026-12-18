"""Learn a transduction from grounded utterances, without a vocabulary in code.

Each word is a tuple of (symbol, grammatical class, cost) alternatives in dictionary
order. A lesson pairs a complete utterance with a frame of symbols. Shared
symbols align argument slots to words. Everything else must be accounted
for as a lexical anchor. Prefer the least costly full assignments, breaking ties
by word order. Competing meanings with the same cost are preserved.
"""
from collections import defaultdict
from typing import NamedTuple


class Pattern(NamedTuple):
    frame: tuple
    slots: tuple
    words: tuple


class Match(NamedTuple):
    frame: tuple
    cost: tuple
    alignment: tuple
    lesson: int


def bind(words, frame):
    """Enumerate injective correspondences between copied roles and words."""
    variables = {}
    for i, value in enumerate(frame[2:], 2):
        if value in ("?", "_"):
            continue
        found = [n for n, word in enumerate(words) if any(v == value for v, _, _ in word)]
        if found:
            variables[i] = found
        elif not (isinstance(value, str) and value.startswith("@")):
            raise ValueError(f"unbound argument {i} in {frame!r}")
    slots = [None] * len(words)

    def assign(todo):
        if not todo:
            yield Pattern(frame, tuple(slots), words)
            return
        i, *rest = todo
        for n in variables[i]:
            if slots[n] is None:
                slots[n] = i
                yield from assign(rest)
                slots[n] = None
    yield from assign(list(variables))


def contrasts(patterns):
    """Witnesses for a change of anchor with the same role and grammatical tag."""
    groups = defaultdict(dict)
    for index, p in patterns:
        shape = tuple(None if i in p.slots else v for i, v in enumerate(p.frame))
        fixed = [frozenset((k, t) for k, t, _ in w)
                 for w, j in zip(p.words, p.slots) if j is None]
        for i, word in enumerate(fixed):
            others = tuple(fixed[:i] + fixed[i + 1:])
            for key, tag in word:
                if len({v for v, t in word if t == tag}) == 1:
                    groups[shape, others, i, tag].setdefault(key, index)
    for (shape, _, _, tag), shown in groups.items():
        for key, first in shown.items():
            for other, second in shown.items():
                if other != key:
                    yield shape[:2], (key, tag), other, (first, second)


def substitutions(patterns):
    """A minimal pair can license a new anchor in another use of the same relation."""
    pairs = defaultdict(set)
    for (_, rel), (key, _), other, _ in contrasts(patterns):
        pairs[rel, key].add(other)
    return pairs


def edges(pattern, words, reorder, alternatives):
    """Possible matches between observed and demonstrated constituents."""
    for i, (shown, slot) in enumerate(zip(pattern.words, pattern.slots)):
        options = {}
        fixed = {(v, t) for v, t, _ in shown}
        if slot is None:
            fixed |= {(other, tag) for key, tag in fixed
                      for other in alternatives.get((pattern.frame[1], key), ())}
        else:
            classes = {t for v, t in fixed if v == pattern.frame[slot]}
        for j, actual in enumerate(words):
            if not reorder and i != j:
                continue
            for key, tag, cost in actual:
                if slot is None:
                    if (key, tag) not in fixed:
                        continue
                    key = None
                elif tag not in classes:
                    continue
                at = j, key
                options[at] = min(options.get(at, cost), cost)
        yield [(j, key, cost) for (j, key), cost in options.items()]


def covered(choices):
    """Can the demonstrated words be assigned to distinct input positions?"""
    assigned = {}

    def extend(i, visited):
        for j, _, _ in choices[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in assigned or extend(assigned[j], visited):
                assigned[j] = i
                return True
        return False

    return all(extend(i, set()) for i in range(len(choices)))


def matches(pattern, words, reorder, known, index, alternatives):
    choices = list(edges(pattern, words, reorder, alternatives))
    if not all(choices):
        return
    frames, indices = list(pattern.frame), [None] * len(words)
    order = sorted(range(len(words)), key=lambda i: len(choices[i]))
    # Roles sharing a grammatical class need evidence of their order.
    tags = [{tag for symbol, tag, _ in w if k is not None and symbol == pattern.frame[k]}
            for k, w in zip(pattern.slots, pattern.words)]
    precedes = [(i, j) for i in range(len(words)) for j in range(i + 1, len(words))
                if tags[i] & tags[j]]

    def search(k, used, score, distance, unfamiliar):
        if k == len(words):
            if any(indices[i] > indices[j] for i, j in precedes):
                return
            cost = score, distance, unfamiliar
            yield Match(tuple(frames), cost, tuple(indices), index)
            return
        i = order[k]
        slot = pattern.slots[i]
        for j, value, cost in choices[i]:
            if used & (1 << j):
                continue
            indices[i] = j
            if slot is not None:
                frames[slot] = value
            new = slot is not None and value not in known
            yield from search(k + 1, used | (1 << j), score + cost,
                              distance + abs(i - j), unfamiliar + new)

    yield from search(0, 0, 0, 0, 0)


class Alignment:
    def __init__(self, lessons, *, reorder=False, transfer=True):
        self.reorder = reorder
        self.patterns = defaultdict(list)
        self.lessons = tuple(lessons)
        for i, (words, frame) in enumerate(self.lessons):
            if not words or not all(words) or len(frame) < 2:
                raise ValueError(f"empty reading or incomplete frame in lesson {i}")
            bindings = tuple(bind(words, frame))
            if not bindings:
                raise ValueError(f"roles compete for a single occurrence in lesson {i}")
            for pattern in bindings:
                self.patterns[len(words)].append((i, pattern))

        all_patterns = (item for bucket in self.patterns.values() for item in bucket)
        self.alternatives = substitutions(all_patterns) if transfer else {}

    def forms(self, modes, target):
        """Invert the same bindings, preserving constants and the position of a gap."""
        for bucket in self.patterns.values():
            for index, p in bucket:
                if p.frame[0] not in modes or len(p.frame) != len(target) + 1:
                    continue
                if all((v not in ("?", "_") if i in p.slots else v == p.frame[i])
                       for i, v in enumerate(target, 1)):
                    yield index, p

    def embedded(self, words, modes):
        """Evidence of a competing interpretation. Partial coverage never authorizes a step."""
        for size, bucket in self.patterns.items():
            if size >= len(words):
                continue
            for _, p in bucket:
                if p.frame[0] in modes and None in p.slots:
                    if covered(list(edges(p, words, self.reorder, self.alternatives))):
                        yield p.frame

    def read(self, words, known=(), *, by_lesson=False):
        """One minimum-cost match per meaning, optionally retaining each tied lesson."""
        best, readings = None, {}
        for i, pattern in self.patterns.get(len(words), ()):
            for m in matches(pattern, words, self.reorder, known, i, self.alternatives):
                if best is None or m.cost < best:
                    best, readings = m.cost, {}
                if m.cost == best:
                    readings.setdefault((m.frame, m.lesson) if by_lesson else m.frame, m)
        return tuple(readings.values())
