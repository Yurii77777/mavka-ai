"""Two offline readers. Only the encoder sees names, only the examiner sees facts.

A label specifies positions, not identities. Both learners receive the same
grounded examples and must rebind the chosen pattern to the new utterance.
"""
from collections import defaultdict
from itertools import combinations, groupby
from math import sqrt
from typing import NamedTuple

import numpy as np

from goal import Policy, calibrate
from reference import mentions


class Task(NamedTuple):
    action: str
    subject: str = ""
    relation: str = ""
    target: str = ""
    sign: int = 0


class Pattern(NamedTuple):
    action: str
    relation: str
    subject: int
    target: int
    sign: int

    def factors(self):
        yield "action", self.action
        if self.subject >= 0:
            yield "relation", self.relation
            yield ("roles", self.action), (self.subject, self.target)
        if self.sign:
            yield "sign", self.sign


class Slot(NamedTuple):
    start: int
    end: int
    subjects: frozenset
    targets: frozenset


def slots(names, targets, words):
    """Leftmost longest span. Retain homonyms instead of picking an ID."""
    hits = defaultdict(lambda: [set(), set()])
    for n, index in enumerate((names, targets)):
        for i, j, identity, _ in mentions(index, words):
            hits[i, j][n].add(identity)
    end = 0
    for i, j in sorted(hits, key=lambda k: (k[0], -k[1])):
        if i >= end:
            yield Slot(i, j, *map(frozenset, hits[i, j]))
            end = j


def features(words, spans, ending):
    """Binary features. No spelling or length inside a named span is a cue."""
    yield ("bias",)
    yield ("ending", ending)
    lemmas, anchors = [], []
    i = 0
    for span in (*spans, None):
        stop = len(words) if span is None else span.start
        for keys, forms in words[i:stop]:
            lemma = str(forms[0][0]) if forms else keys[0]
            yield ("surface", keys[0])
            yield ("lemma", lemma)
            for j in range(len(lemma) - 2):
                yield ("trigram", lemma[j:j+3])
            lemmas.append(lemma)
        if span is not None:
            symbol = ("slot", bool(span.subjects))
            anchors.append((len(lemmas), symbol))
            lemmas.append(symbol)
            i = span.end
    for a, b in zip(lemmas, lemmas[1:]):
        if isinstance(a, str) or isinstance(b, str):
            yield ("adjacent", a, b)
    for a, b in combinations(lemmas, 2):
        if isinstance(a, str) or isinstance(b, str):
            yield ("order", a, b)
    for position, symbol in anchors:
        for j, word in enumerate(lemmas):
            if j != position:
                yield ("side", word, symbol, j < position)
    if anchors:
        # Give the learner a second view of scope. Keep the outer context too.
        left, right = anchors[0][0], anchors[-1][0]
        lo, hi = left, right
        for keys, _ in reversed(words[:spans[0].start]):
            if not keys[0][0].isalpha():
                break
            lo -= 1
        for keys, _ in words[spans[-1].end:]:
            if not keys[0][0].isalpha():
                break
            hi += 1
        for j in range(lo, hi + 1):
            if isinstance(lemmas[j], str):
                yield ("local", lemmas[j])
                if left < j < right:
                    yield ("infix", lemmas[j])


class Example(NamedTuple):
    vector: tuple
    subjects: tuple
    targets: tuple

    def pattern(self, task):
        def locate(key, candidates):
            if not key:
                return -1
            found = [i for i, ids in enumerate(candidates) if ids == {key}]
            return found[0] if len(found) == 1 else None

        first = locate(task.subject, self.subjects)
        second = locate(task.target, self.targets)
        if first is None or second is None or (first >= 0 and first == second):
            return None
        return Pattern(task.action, task.relation, first, second, task.sign)

    def bind(self, label):
        def unique(pos, candidates):
            if pos < 0:
                return ""
            if pos < len(candidates) and len(candidates[pos]) == 1:
                return next(iter(candidates[pos]))

        sid = unique(label.subject, self.subjects)
        value = unique(label.target, self.targets)
        if sid is not None and value is not None:
            return Task(label.action, sid, label.relation, value, label.sign)


def encode(language, names, targets, text):
    words = language.terms(text, any_case=True)
    spans = tuple(slots(names, targets, words))
    last = text.rstrip()[-1:]
    vector = features(words, spans, "" if last.isalnum() else last)
    return Example(tuple(dict.fromkeys(vector)), tuple(s.subjects for s in spans),
                   tuple(s.targets for s in spans))


def nearest(vectors, labels, patterns):
    """Best cosine per pattern using a sparse inverted index."""
    postings = defaultdict(list)
    for i, row in enumerate(vectors):
        for f in row:
            postings[f].append(i)
    postings = {f: np.array(p, dtype=int) for f, p in postings.items()}
    lengths = np.sqrt(list(map(len, vectors)))

    def score(row):
        counts = np.zeros(len(lengths))
        for feature in row:
            if feature in postings:
                counts[postings[feature]] += 1
        peaks = np.zeros(len(patterns))
        np.maximum.at(peaks, labels, counts / (lengths * sqrt(len(row))))
        return peaks

    return score


class Weights(NamedTuple):
    intercept: np.ndarray
    coefficients: dict

    def __call__(self, row):
        return sum((self.coefficients[f] for f in row if f in self.coefficients), self.intercept)


def sparse_softmax(rows, labels, rounds=100):
    """Coordinate boosting for a linear model of binary features.

    Choose the feature with the largest approximate drop in log loss.
    For each of its two values take a half Newton step with a unit
    quadratic penalty. Absorb the absent branch into the intercept.
    No training example or branch table is needed to score a new row.
    """
    index = {}
    ids = np.fromiter((index.setdefault(f, len(index)) for row in rows for f in row), int)
    counts = np.bincount(ids)
    first = counts.cumsum() - counts
    back = np.repeat(np.arange(len(rows)), list(map(len, rows)))[ids.argsort(kind="stable")]
    prior = np.bincount(labels)
    bias = np.log((prior + 1.) / (len(rows) + len(prior)))
    scores = np.tile(bias, (len(rows), 1))
    target = np.eye(len(prior))[labels]
    weights = np.zeros((len(index), len(prior)))

    def split(values):
        present = np.add.reduceat(values[back], first, axis=0)
        return present, values.sum(axis=0) - present

    for _ in range(rounds):
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        g, other = split(target - p)
        h, rest = split(p * (1 - p))
        gain = (g*g/(h + 1) + other*other/(rest + 1)).sum(axis=1)
        j = int(gain.argmax())
        base = .5 * other[j] / (rest[j] + 1)
        increment = .5 * g[j] / (h[j] + 1) - base
        bias += base
        scores += base
        scores[back[first[j]:first[j]+counts[j]]] += increment
        weights[j] += increment
    return Weights(bias, {f: weights[i].copy() for f, i in index.items() if weights[i].any()})


def trained(vectors, labels, patterns, *, rounds=100):
    """Share relation evidence across actions. Score the joint interpretation.

    p(action) p(relation | informative) p(roles | action) p(sign | check)
    A factor with a single possible outcome contributes log(1).
    """
    groups = defaultdict(dict)
    for i, pattern in enumerate(patterns):
        for name, value in pattern.factors():
            groups[name][i] = value
    heads = []
    for members in groups.values():
        classes = {v: j for j, v in enumerate(sorted(set(members.values())))}
        if len(classes) < 2:
            continue
        positions = np.array(list(members))
        outputs = np.array([classes[v] for v in members.values()])
        selected = [(row, classes[members[i]]) for row, i in zip(vectors, labels) if i in members]
        rows, targets = zip(*selected)
        heads.append((sparse_softmax(rows, np.array(targets), rounds), positions, outputs))

    def score(row):
        total = np.zeros(len(patterns))
        for predict, positions, outputs in heads:
            logits = predict(row)
            total[positions] += logits[outputs] - np.logaddexp.reduce(logits)
        return total

    return score


class Estimate(NamedTuple):
    task: Task
    signals: tuple


class Gate(NamedTuple):
    policy: Policy | None
    limit: float
    minimum: dict

    def accepts(self, estimate):
        return bool(estimate.task.subject and self.policy is not None
                    and estimate.signals[-1] >= self.minimum.get(estimate.task.action, np.inf)
                    and self.policy.risk(estimate.signals) <= self.limit)


def gate(validation, max_error=0.05):
    """Keep the largest whole prefix meeting the empirical calibration target.

    Nothing about graph coverage is available here. A mistake in any slot
    counts as an error. Do not extrapolate to less familiar input than
    any correct example of this action. Tied risks enter or leave together.
    """
    minimum, examples = {}, []
    for estimate, gold in validation:
        task, x = estimate
        if task.subject:
            examples.append((x, task == gold, task.action))
            if task == gold:
                minimum[task.action] = min(x[-1], minimum.get(task.action, np.inf))
    if not examples:
        return Gate(None, -1., {})
    examples.sort()
    signals = np.array([x for x, _, _ in examples])
    scale = signals.std(axis=0)
    scale[scale < 1e-8] = 1.
    fit = calibrate([(np.array(x) / scale, correct) for x, correct, _ in examples])
    policy = fit._replace(weights=tuple(fit.weights / scale))
    ordered = sorted((policy.risk(x), ok) for x, ok, action in examples
                     if x[-1] >= minimum.get(action, np.inf))
    limit, seen, errors = -1., 0, 0
    for risk, group in groupby(ordered, key=lambda x: x[0]):
        for _, correct in group:
            seen += 1
            errors += int(not correct)
        if errors <= seen * max_error:
            limit = risk
    return Gate(policy, limit, minimum)


class Reader:
    def __init__(self, lessons, fit):
        # Resolve numerical ties independently of file order or concealed identities.
        grounded = [(x.vector, x.pattern(task)) for x, task in lessons]
        grounded = [(v, p) for v, p in grounded if p is not None]
        grounded.sort(key=lambda item: (item[1], repr(item[0])))
        patterns = {}
        vectors, labels = [], []
        for vector, pattern in grounded:
            vectors.append(vector)
            labels.append(patterns.setdefault(pattern, len(patterns)))
        if not labels:
            raise ValueError("no grounded lessons")
        self.patterns = tuple(patterns)
        self.seen = frozenset(f for row in vectors for f in row)
        self.score = fit(vectors, np.array(labels), self.patterns)

    def rank(self, example):
        scores = self.score(example.vector)
        choices = {}
        for pattern, score in zip(self.patterns, scores, strict=True):
            task = example.bind(pattern)
            if task is not None:
                choices[task] = max(float(score), choices.get(task, -np.inf))
        if not choices:
            return Estimate(Task("clarify"), ())
        best = max(choices, key=choices.get)
        top = choices.pop(best)
        gap = top - max(choices.values(), default=top - 1)
        if gap <= 1e-8:
            return Estimate(Task("clarify"), ())
        fraction = len(self.seen.intersection(example.vector)) / len(example.vector)
        return Estimate(best, self.signals(top, gap, fraction, choices, scores))

    @staticmethod
    def signals(top, gap, fraction, alternatives, scores):
        return top, gap, fraction
