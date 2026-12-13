"""CPU experiment. Learn paths from word features and opaque relation IDs.

One word can emit a relation or nothing. There are no word-level labels.
For each of the two reading directions, sum over all alignments that spell
the training path, including paths which use the same relation twice.
"""
import numpy as np


def alignment(scores, lengths, paths):
    """Negative log likelihood and derivative wrt log odds against silence.

    scores has one row per word. paths has one row per question, padded
    with -1 on the right. The denominator does not depend on the alignment.
    """
    batch, depth = paths.shape
    rows = np.arange(batch)
    size = (paths >= 0).sum(axis=1)
    if np.any(size > lengths):
        raise ValueError("more steps than words")
    question = np.repeat(rows, lengths)
    word = np.arange(len(scores)) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    cells = np.arange(len(scores))[:, None], paths[question]
    odds = np.full((batch, max(lengths), depth), -np.inf)
    odds[question, word] = np.where(paths[question] >= 0, scores[cells], -np.inf)

    # prefix[b,i,j] is the log sum over ways to read j steps from i words.
    prefix = np.full((batch, odds.shape[1] + 1, depth + 1), -np.inf)
    prefix[:, :, 0] = 0
    for i in range(odds.shape[1]):
        prefix[:, i+1, 1:] = np.logaddexp(prefix[:, i, 1:], prefix[:, i, :-1] + odds[:, i])
    total = prefix[rows, -1, size]
    suffix = np.full((batch, depth + 1), -np.inf)
    suffix[rows, size] = -total
    for i in reversed(range(odds.shape[1])):
        take = odds[:, i] + suffix[:, 1:]
        suffix[:, :-1] = np.logaddexp(suffix[:, :-1], take)
        odds[:, i] = np.exp(prefix[:, i, :-1] + take)

    maximum = np.maximum(0, scores.max(axis=1))
    prob = np.exp(scores - maximum[:, None])
    norm = np.exp(-maximum) + prob.sum(axis=1)
    grad = prob / norm[:, None]
    np.add.at(grad, cells, -odds[question, word])  # repeated IDs must accumulate
    return (maximum + np.log(norm)).sum() - total.sum(), grad


def linear(rows, width, objective, rate, penalty, epochs=30):
    """Full-batch AdaGrad. Group sparse feature occurrences both ways."""
    index = {}
    features = np.array([index.setdefault(f, len(index)) for row in rows for f in row])
    counts = np.array(list(map(len, rows)))
    if not counts.size or counts.min() == 0:
        raise ValueError("empty training input")
    first = counts.cumsum() - counts
    back = np.repeat(np.arange(len(rows)), counts)[features.argsort(kind="stable")]
    frequency = np.bincount(features)
    offsets = frequency.cumsum() - frequency
    weights = np.zeros((len(index), width), dtype=np.float32)
    acc = np.ones_like(weights)
    for _ in range(epochs):
        scores = np.add.reduceat(weights[features], first, axis=0)
        _, d = objective(scores)
        grad = np.add.reduceat(d.astype(np.float32, copy=False)[back], offsets, axis=0)
        grad += penalty * weights
        acc += grad * grad
        weights -= rate * grad / np.sqrt(acc)

    def predict(row):
        return weights[[index[f] for f in row if f in index]].sum(axis=0)
    loss, _ = objective(np.add.reduceat(weights[features], first, axis=0))
    return float(loss), predict


def classify(rows, targets):
    """A softmax classifier on the whole question."""
    scale = np.sqrt(np.array(list(map(len, rows)), dtype=np.float32))[:, None]

    def objective(scores):
        z = scores / scale
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        norm = p.sum(axis=1)
        p /= norm[:, None]
        cell = np.arange(len(rows)), targets
        loss = (np.log(norm) - z[cell]).sum()
        p[cell] -= 1
        return loss, p / scale

    _, score = linear(rows, max(targets) + 1, objective, 0.2, 0.1)
    return lambda row: int(score(row).argmax())


def positions(n):
    """Number each position from the nearer end. The last is always -1."""
    return [i if i < n//2 else i-n for i in range(n)]


def fit(lessons, sentence):
    """Return a reader and a positional control. Neither gets a graph."""
    texts, steps = zip(*lessons)
    lengths = np.array(list(map(len, texts)))
    names = list(dict.fromkeys(f for path in steps for f in path))
    if not names:
        raise ValueError("no relations to learn")
    ids = {f: i for i, f in enumerate(names)}
    depth = max(map(len, steps))
    words = [word for text in texts for word in text]
    count = sum(map(len, steps))
    prior = np.log(count / (max(1, len(words) - count) * len(names)))

    def train(direction):
        paths = np.array([[ids[f] for f in path[::direction]] + [-1] * (depth - len(path))
                          for path in steps])

        def objective(scores):
            return alignment(scores + prior, lengths, paths)

        loss, score = linear(words, len(names), objective, 0.5, 0.05)
        return loss, direction, score

    _, direction, score = min(train(1), train(-1), key=lambda fit: fit[0])
    bags = [sentence(text) for text in texts]
    support = classify(bags, [int(bool(path)) for path in steps])
    length = classify(bags, list(map(len, steps)))
    slots = {}
    for i in positions(depth):
        examples = [(bag, ids[path[i]]) for bag, path in zip(bags, steps)
                    if i in positions(len(path))]
        slots[i] = classify(*zip(*examples))

    def read(text):
        if not text:
            return (), ()
        bag = sentence(text)
        if not support(bag):
            return (), ()
        route = []
        for word in text[::direction]:
            z = score(word) + prior
            if z.max() > 0:
                route.append(names[z.argmax()])
        control = tuple(names[slots[i](bag)] for i in positions(length(bag)))
        return tuple(route), control

    return read
