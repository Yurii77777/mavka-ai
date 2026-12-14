"""Learn when the wording supports a change of subject.

Only name features enter the scores. The action of keeping the original
reading competes with every replacement, even if the original is absent.
"""
import math
from typing import NamedTuple

import numpy as np


def mention(words, quotes, normalize):
    """Compare names both as a whole and by the words that distinguish them."""
    question = tuple(map(normalize, words))
    capitals = {normalize(w) for w in words[1:] if w[:1].isupper()}
    quoted = {tuple(map(normalize, span)) for span in quotes}
    highlighted = {w for span in quoted for w in span}
    terms = set(question)

    def overlap(name):
        distinct = set(name)
        matched = len(distinct & terms)
        whole = bool(name) and any(question[i:i+len(name)] == name
                                   for i in range(len(question)-len(name)+1))
        return (matched, len(distinct - terms), matched / max(1, len(distinct)),
                len(distinct & capitals), len(distinct & highlighted), whole, name in quoted)

    def signals(title, label):
        full = tuple(map(normalize, title))
        short = tuple(map(normalize, label))
        extra = set(full) - set(short)
        return (*overlap(full), *overlap(short), len(extra & terms), len(extra - terms),
                bool(extra) and extra <= terms)

    return signals


def encoder(split, quotations, lemma):
    """Use the host reader's tokenization, quotation spans and morphology."""
    def describe(question, candidates):
        words = split(question)
        quotes = [split(text) for text in quotations(question)]
        form = mention(words, quotes, str.casefold)
        base = mention(words, quotes, lemma)
        options = {}
        for entity, (title, label) in candidates.items():
            full, short = split(title), split(label or "")
            options[entity] = (1., *base(full, short), *form(full, short))
        return options

    return describe


def alternatives(options, prior):
    """Separate coefficients for the proposed name and the current reading."""
    current = options.get(prior)
    return {entity: (*v, *(current if current is not None else (0.,)*len(v)), current is not None)
            for entity, v in options.items() if entity != prior}


def examples(options, prior, label):
    """Teach the same question with and without the intended subject."""
    yield alternatives(options, prior), label
    if label in options:
        rest = {entity: v for entity, v in options.items() if entity != label}
        yield alternatives(rest, prior), None


def fit(lessons):
    """Conditional logit with a fixed zero logit for none of the candidates.

    A correct original or a missing subject targets the outside option.
    The first and second moments are computed within each question, so
    giving a question more candidates does not multiply its training weight.
    """
    groups = [(options, label) for options, label in lessons if options]
    if not any(label in options for options, label in groups):
        return None
    sizes = np.array([len(options) for options, _ in groups])
    start = sizes.cumsum() - sizes
    group = np.repeat(np.arange(len(groups)), sizes)
    x = np.array([v for options, _ in groups for v in options.values()], dtype=float)
    y = np.array([a == label for options, label in groups for a in options], dtype=float)

    def loss(w):
        z = x @ w
        normal = np.logaddexp(0., np.logaddexp.reduceat(z, start))
        return normal.sum() - y @ z + 0.5 * (w @ w), np.exp(z - normal[group])

    w = np.zeros(x.shape[1])
    for _ in range(30):
        value, prob = loss(w)
        weighted = prob[:, None] * x
        means = np.add.reduceat(weighted, start, axis=0)
        hessian = x.T @ weighted - means.T @ means + np.eye(len(w))
        step = np.linalg.solve(hessian, x.T @ (prob-y) + w)
        if np.linalg.norm(step) < 1e-8:
            break
        while loss(w-step)[0] > value:
            step *= 0.5
        w -= step
    return tuple(map(float, w))


class Choice(NamedTuple):
    subject: object
    probability: float


def probabilities(weights, options):
    """Conditional logit including the outside option, represented by None."""
    if None in options:
        raise ValueError("None is reserved for an unlisted subject")
    if weights is None or not options:
        return {None: 1.}
    x = np.asarray(list(options.values()), dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.shape != (x.shape[1],):
        raise ValueError("subject model has incompatible dimensions")
    scores = x @ w
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite subject score")
    peak = max(0., float(scores.max()))
    mass = {None: math.exp(-peak)}
    mass.update((a, math.exp(float(s) - peak)) for a, s in zip(options, scores))
    total = math.fsum(mass.values())
    return {a: p / total for a, p in mass.items()}


def choose(weights, options, error_cost=1.):
    """A tie, insufficient support or missing calibration leaves the prior intact."""
    if not math.isfinite(error_cost) or error_cost <= 0:
        raise ValueError("error_cost must be positive and finite")
    scores = probabilities(weights, options)
    del scores[None]
    if not scores:
        return None
    best = max(scores, key=scores.get)
    p = scores[best]
    if sum(s == p for s in scores.values()) > 1:
        return None
    if p <= (1-p) * error_cost:
        return None
    return Choice(best, p)
