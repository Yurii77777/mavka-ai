"""Learn which observations refer to the same unit, and what to say on each transition.

A scene is a sequence of tuples of opaque, hashable values. A candidate
follows one feature and sees only two events, first encounter and repetition.
The word after either event is learned. None is reserved for uncertainty.
"""
from typing import NamedTuple


def events(scene, column):
    seen = set()
    for sighting in scene:
        mark = sighting[column]
        yield mark in seen
        seen.add(mark)


class Reading(NamedTuple):
    word: object
    reason: str
    alternatives: tuple


class Model(NamedTuple):
    column: int
    states: dict
    steps: dict

    def predict(self, scene):
        state = 0
        for again in events(scene, self.column):
            state = self.steps.get((state, again))
            if state is None:
                return None
        return self.states.get(state)


def learn(lessons, column):
    """Build a prefix tree. Equal names imply equal states and equal successors."""
    edges, names, pairs = [{}], {}, []
    for scene, word in lessons:
        node = 0
        for again in events(scene, column):
            if again not in edges[node]:
                edges[node][again] = len(edges)
                edges.append({})
            node = edges[node][again]
        pairs.append((node, names.setdefault(word, node)))

    parents = list(range(len(edges)))

    def root(node):
        while parents[node] != node:
            node = parents[node]
        return node

    # The same event from equal states has one destination, even when
    # nobody has yet named that intermediate state.
    while pairs:
        left, right = pairs.pop()
        a, b = sorted((root(left), root(right)))
        if a == b:
            continue
        parents[b] = a
        for event, target in edges[b].items():
            pairs.append((target, edges[a].setdefault(event, target)))

    states = {root(node): word for word, node in names.items()}
    if len(states) != len(names):
        return None
    steps = {(i, event): root(dest) for i, row in enumerate(edges)
             if i == root(i) for event, dest in row.items()}
    return Model(column, states, steps)


def _scene(width, scene):
    frozen = tuple(tuple(row) for row in scene)
    if any(len(row) != width or None in row for row in frozen):
        raise ValueError("each sighting must have one value per feature")
    return frozen


def _lessons(width, lessons):
    rows = tuple(dict.fromkeys((_scene(width, s), word) for s, word in lessons))
    if any(word is None for _, word in rows):
        raise ValueError("reserve None for uncertainty")
    return rows


def _agree(choices, incomplete, split):
    values = {word for _, word in choices}
    if not choices:
        return Reading(None, "conflict", choices)
    if None in values:
        return Reading(None, incomplete, choices)
    if len(values) != 1:
        return Reading(None, split, choices)
    return Reading(values.pop(), "agree", choices)


class Learner:
    """Provisional reading, conditional on a consistent teacher."""

    def __init__(self, width, lessons=()):
        if width < 1:
            raise ValueError("expected at least one feature")
        self.width = width
        self.lessons = _lessons(width, lessons)
        self.words = frozenset(word for _, word in self.lessons)
        self.models = tuple(m for i in range(width) if (m := learn(self.lessons, i)))

    def read(self, scene):
        scene = _scene(self.width, scene)
        choices = tuple((m.column, m.predict(scene)) for m in self.models)
        return _agree(choices, "unknown_step", "ambiguous_unit")

    def teach(self, scene, word):
        return Learner(self.width, (*self.lessons, (scene, word)))

    def ask(self, pool):
        """Choose a scene by guaranteed gain on the unresolved part of the pool.

        One fresh token represents all unseen words. For equal gains prefer
        the shorter scene, then the earlier one. Assumes a consistent reply.
        """
        if not self.models:
            return None
        scenes = dict.fromkeys(_scene(self.width, s) for s in pool)
        pending = [s for s in scenes if self.read(s).word is None]
        best, rank = None, (0, 0)
        for scene in pending:
            gains = []
            for word in (*self.words, object()):
                after = self.teach(scene, word)
                if after.models:
                    gains.append(sum(after.read(s).word is not None for s in pending))
            score = min(gains, default=0), -len(scene)
            if score > rank:
                best, rank = (scene, score[0]), score
        return best


class Review:
    """Allow one mistaken family. Group known copies under the same key."""

    def __init__(self, width, sources):
        if width < 1:
            raise ValueError("expected at least one feature")
        self.width = width
        groups = {key: _lessons(width, rows) for key, rows in sources.items()}
        self.cases = {}
        for omit in groups:
            others = (row for k, rows in groups.items() if k is not omit for row in rows)
            self.cases[omit] = Learner(width, others)

    def read(self, scene):
        scene = _scene(self.width, scene)
        if not self.cases:
            return Reading(None, "unconfirmed", ())
        # Only omit a family when the remaining demonstrations are consistent.
        choices = tuple((key, case.read(scene).word)
                        for key, case in self.cases.items() if case.models)
        return _agree(choices, "unconfirmed", "source_disagreement")
