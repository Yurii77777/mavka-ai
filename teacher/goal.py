"""Check a result using the question, actions and properties of the answer.

Each lesson is (words, path, final attributes). The path is in execution
order. Attributes are observable, hashable features of the returned value.
They can be empty. Trial executions compare values only for equality.
The learned features never include answer strings or entity identifiers.
"""
from collections import Counter
import math
from typing import NamedTuple

import numpy as np

import intent


def locate(scores, columns):
    """Maximum score increasing alignment of a given path in O(words * steps)."""
    if not columns or len(columns) > len(scores):
        return ()
    total = np.array(scores[:, list(columns)], dtype=float, copy=True)
    for j in range(1, len(columns)):
        total[0, j] = -np.inf
        total[1:, j] += np.maximum.accumulate(total[:-1, j-1])
    end = len(scores)
    points = []
    for j in reversed(range(len(columns))):
        end = int(total[:end, j].argmax())
        points.append(end)
    return tuple(reversed(points))


def remainder(words, end):
    """Two views of the unconsumed words, with and without morphology tags."""
    edge = words[end]
    tail = words[end+1:]
    syntax = [(), ("edge", edge.pos), ("edge", edge.lemma)]
    surface = [(), ("length", len(tail))]
    if tail:
        syntax.extend([("next", tail[0].pos), ("next", tail[0].lemma)])
        surface.append(("next", tail[0].lemma))
    for a, b in zip(words[end:], tail):
        syntax.extend([b.lemma, b.form, b.pos, ("pair", a.pos, b.pos),
                       ("to", a.pos, b.lemma), ("from", a.lemma, b.pos)])
        surface.extend([b.lemma, b.form, ("adjacent", a.lemma, b.lemma)])
    return syntax, surface


def focus(words, end):
    return [cue for word in words[end:] for cue in (word.lemma, word.form)]


def pairing(cues, relation, attributes):
    """Score all three pairings among text, final action and observed value."""
    role = ("role", relation)
    value = [role, *(("attribute", f) for f in attributes)]
    return ([(), *cues, *value] + [(c, f) for c in cues for f in value]
            + [(role, f) for f in value[1:]])


def contrasts(pairs, seed):
    """Keep the question fixed. Swap the action, the value or both."""
    examples = []
    order = np.random.default_rng(seed).permutation(len(pairs))
    for i, j in zip(order, np.roll(order, 1)):
        cues, r, x = pairs[i]
        _, s, y = pairs[j]
        if r == s:
            continue
        correct = pairing(cues, r, x)
        examples.extend([(correct, False), (pairing(cues, s, y), True)])
        # The same comparison with the value hidden trains for sparse graphs.
        examples.extend([(pairing(cues, r, ()), False), (pairing(cues, s, ()), True)])
        if x and y and x != y:
            examples.extend([(correct, False), (pairing(cues, r, y), True),
                             (correct, False), (pairing(cues, s, x), True)])
    return examples


def binary(examples):
    """Log odds of continuation or of a swapped endpoint, in separate fits."""
    if not examples:
        return lambda row: 0.0
    rows, targets = zip(*examples)
    y = np.asarray(targets, dtype=float)[:, None]
    scale = np.sqrt(np.asarray(list(map(len, rows))))[:, None]

    def objective(scores):
        z = scores / scale
        loss = np.logaddexp(0, z) - y*z
        return loss.sum(), (np.exp(-np.logaddexp(0, -z)) - y) / scale

    _, predict = intent.linear(rows, 1, objective, 0.25, 0.1)
    return lambda row: float(predict(row)[0] / math.sqrt(len(row)))


def fit(lessons, *, lexicon=None, seed=0):
    """Learn to distinguish proper prefixes and plausible but unrelated results."""
    lessons = list(lessons)
    direction, names, evidence = lexicon or intent.lexical([(t, p) for t, p, _ in lessons])
    ids = {name: i for i, name in enumerate(names)}

    endings, pairs = [], []
    for text, path, attributes in lessons:
        if not path:
            continue
        words = text[::direction]
        points = locate(evidence(words), [ids[r] for r in path])
        for j, k in enumerate(points):
            for row in remainder(words, k):
                endings.append((row, j+1 < len(path)))
        pairs.append((focus(words, points[-1]), path[-1], attributes))

    pending = binary(endings)
    mismatch = binary(contrasts(pairs, seed))

    def judge(text, path, attributes):
        if not path or len(path) > len(text) or any(f not in ids for f in path):
            return None
        words = text[::direction]
        scores = evidence(words)
        columns = [ids[r] for r in path]
        points = locate(scores, columns)
        end = points[-1]
        more = sum(pending(row) for row in remainder(words, end)) / 2
        swap = mismatch(pairing(focus(words, end), path[-1], attributes))
        tokens = tuple(k if direction == 1 else len(words)-1-k for k in points)
        # Convert log odds to the signed difference of class probabilities.
        return tokens, math.tanh(more / 2), math.tanh(swap / 2)

    return judge


class Trial(NamedTuple):
    relation: object
    delta: int
    gain: float
    executable: bool


def variants(path, relation, delta):
    """Insert or remove one occurrence, once per distinct resulting path."""
    for i in range(len(path)+1):
        if i and path[i-1] == relation:
            continue
        if delta == 1:
            yield path[:i] + (relation,) + path[i:]
        elif i < len(path) and path[i] == relation:
            yield path[:i] + path[i+1:]


def forecast(lessons):
    """Estimate which occurrences a question requires, independent of order."""
    def cues(text):
        return [()] + [f for w in text for f in (w.lemma, w.form, w.left, w.right)]

    def occurrences(path):
        seen = Counter()
        for r in path:
            seen[r] += 1
            yield r, seen[r]

    lessons = tuple(lessons)
    paths = [tuple(occurrences(p)) for _, p in lessons]
    ids = {k: i for i, k in enumerate(dict.fromkeys(k for p in paths for k in p))}
    target = np.zeros((len(paths), len(ids)))
    for i, path in enumerate(paths):
        target[i, [ids[k] for k in path]] = 1
    rows = [cues(t) for t, _ in lessons]
    scale = np.sqrt(np.asarray(list(map(len, rows))))[:, None]

    def objective(scores):
        diff = scores / scale - target
        return 0.5 * (diff*diff).sum(), diff / scale

    _, predict = intent.linear(rows, len(ids), objective, 0.25, 0.1)

    def estimate(text):
        row = cues(text)
        scores = predict(row) / math.sqrt(len(row))
        return {k: scores[i] for k, i in ids.items()}

    return estimate


class Tie(NamedTuple):
    relation: object
    delta: int
    demand: float
    paths: tuple


def edits(scores, path, delta):
    used = Counter(path)
    for (r, n), demand in scores.items():
        if n == used[r] + (delta == 1):
            yield float(delta * (2*demand - 1)), r, float(demand)


def requirements(lessons, *, estimate=None):
    estimate = estimate or forecast(lessons)

    def probe(text, path, answer, execute, *, ties=None):
        """Find the strongest unanswered challenge in each direction.

        Including an occurrence rather than omitting it saves s²-(s-1)²
        in predicted squared loss. A single preserving execution cancels
        that challenge. A failed execution is distinct from a changed value.
        """
        scores = estimate(text)
        path = tuple(path)
        for delta in (1, -1):
            gains = edits(scores, path, delta)
            for gain, r, demand in sorted(gains, key=lambda item: -item[0]):
                if gain <= 0:
                    break
                values = {p: execute(p) for p in variants(path, r, delta) if p}
                same = tuple(p for p, value in values.items() if value == answer)
                if not same:
                    yield Trial(r, delta, gain, any(v is not None for v in values.values()))
                    break
                if ties is not None:
                    ties.append(Tie(r, delta, demand, same))

    return probe


class Signals(NamedTuple):
    pending: float
    mismatch: float
    changed: float
    unresolved: float


class Policy(NamedTuple):
    intercept: float
    weights: tuple

    def risk(self, signals):
        logit = self.intercept + np.dot(self.weights, signals)
        return float(np.exp(-np.logaddexp(0, -logit)))


def calibrate(observations, *, weights=None):
    """Learn joint error risk from (signals, correct) on held-out attempts.

    Newton steps for logistic loss plus a unit quadratic penalty. Centering
    puts the intercept prior at the average example and keeps a finite fit
    even when every observed outcome is identical.
    """
    observations = list(observations)
    if not observations:
        return None
    rows, correct = zip(*observations)
    y = 1.0 - np.asarray(correct, float)
    mass = np.ones(len(rows)) if weights is None else np.asarray(weights, float)
    if mass.shape != y.shape or not np.all(np.isfinite(mass) & (mass > 0)):
        raise ValueError("expected one positive finite weight per observation")
    mean = np.mean(rows, axis=0) if weights is None else np.average(rows, axis=0, weights=mass)
    x = np.column_stack((np.ones(len(rows)), rows - mean))
    w = np.zeros(x.shape[1])

    def loss(weights):
        z = x @ weights
        return ((np.logaddexp(0, z) - y*z) * mass).sum() + 0.5 * (weights @ weights)

    for _ in range(30):
        p = np.exp(-np.logaddexp(0, -(x @ w)))
        hessian = (x.T * (mass * p * (1-p))) @ x + np.eye(len(w))
        step = np.linalg.solve(hessian, x.T @ (mass * (p-y)) + w)
        if np.linalg.norm(step) < 1e-8:
            break
        while loss(w-step) > loss(w):
            step *= 0.5
        w -= step
    return Policy(float(w[0] - mean @ w[1:]), tuple(map(float, w[1:])))


class Decision(NamedTuple):
    reason: str
    risk: float | None = None
    signals: Signals | None = None
    tokens: tuple = ()
    trials: tuple = ()
    challenges: tuple = ()


def verifier(lessons, *, policy=None, lexicon=None, error_cost=1.0, estimate=None, compete=None):
    """A missed correct answer costs one. A wrong answer costs error_cost.

    Without a calibration fit, collect observations only. Trial answers
    never become candidates. An optional challenger can object to a
    coincident answer. Its strongest objection can only raise the score.
    That maximum is a decision statistic, not a joint probability.
    """
    if not math.isfinite(error_cost) or error_cost <= 0:
        raise ValueError("error_cost must be positive and finite")
    lessons = list(lessons)
    judge = fit(lessons, lexicon=lexicon)
    probe = requirements(((t, p) for t, p, _ in lessons), estimate=estimate)

    def verify(text, route, attributes, answer, execute, *, distinguish=None):
        evidence = judge(text, route, attributes)
        if evidence is None:
            return Decision("unaligned")
        tokens, pending, mismatch = evidence
        ties = [] if compete and distinguish and policy else None
        trials = tuple(probe(text, route, answer, execute, ties=ties))
        signals = Signals(pending, mismatch, sum(t.gain for t in trials if t.executable),
                          sum(t.gain for t in trials if not t.executable))
        if policy is None:
            return Decision("unassessed", None, signals, tokens, trials)
        challenges = tuple(compete(text, route, ties, distinguish)) if ties else ()
        risk = max([policy.risk(signals)] + [c.risk for c in challenges])
        reason = "withhold" if risk * error_cost > 1 - risk else "accept"
        return Decision(reason, risk, signals, tokens, trials, challenges)

    return verify
