"""CPU experiment. Learn paths from word features and opaque relation IDs.

One word can emit a relation or nothing. There are no word-level labels.
For each of the two reading directions, sum over all alignments that spell
the training path, including paths which use the same relation twice.
Optionally learn connections between consecutive emitting words, keeping
the lexical model fixed. The graph being searched is over words, not facts.
"""
from itertools import combinations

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
    features, counts = [], []
    for row in rows:
        counts.append(len(row))
        features.extend(index.setdefault(f, len(index)) for f in row)
    features, counts = np.asarray(features), np.asarray(counts)
    if not counts.size or counts.min() == 0:
        raise ValueError("empty training input")
    first = counts.cumsum() - counts
    back = np.repeat(np.arange(len(counts)), counts)[features.argsort(kind="stable")]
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


def softmax(rows, targets):
    """Train on whole questions. The caller can restrict the eligible labels."""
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
    return score


def classify(rows, targets):
    score = softmax(rows, targets)
    return lambda row: int(score(row).argmax())


def positions(n):
    """Number each position from the nearer end. The last is always -1."""
    return [i if i < n//2 else i-n for i in range(n)]


def spans(n):
    """All possible dependencies including start and stop, excluding the empty plan."""
    return ((i, j) for i, j in combinations(range(n + 2), 2) if i or j <= n)


def span_sums(src, dst):
    """Score i -> j plus (i, k) and (k, j) for every unselected i < k < j.

    Spans are in lexicographic order. For a fixed left endpoint we need
    all earlier spans, for a fixed right endpoint all later spans. Reversing
    these two sums distributes the gradient without enumerating triples.
    """
    def grouped(ids):
        order = np.argsort(ids, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        sizes = np.bincount(ids)
        end = sizes.cumsum()[ids]
        start = end - sizes[ids]

        def total(x, earlier):
            prefix = np.r_[0., np.cumsum(x[order], dtype=float)]
            if earlier:
                return prefix[rank] - prefix[start]
            return prefix[end] - prefix[rank+1]
        return total

    left, right = grouped(src), grouped(dst)

    def combine(values):
        direct, after, before = values.T
        return direct + left(after, True) + right(before, False)

    def distribute(grad):
        return np.column_stack((grad, left(grad, False), right(grad, True)))

    return combine, distribute


def link_objective(lengths, scores, paths):
    """Make a log-loss for link scores. The lexical model stays fixed.

    Pack each question as START, words, STOP in one flat array. The empty
    plan has score zero. No transition can skip from one example to another.
    """
    end = (lengths + 2).cumsum() - 1
    start = end - lengths - 1
    n = end[-1] + 1
    row, i, j = np.array([(b, i, j) for b, m in enumerate(lengths) for i, j in spans(m)]).T
    src, dst = start[row] + i, start[row] + j
    combine, distribute = span_sums(src, dst)
    forward = [np.flatnonzero(j == p) for p in range(1, max(lengths) + 2)]
    backward = [np.flatnonzero(i == p) for p in range(max(lengths), 0, -1)]
    word_row = np.repeat(np.arange(len(lengths)), lengths)
    words = np.arange(len(scores)) + 2 * word_row + 1
    mass = np.zeros(n)
    mass[words] = np.logaddexp.reduce(scores, axis=1)

    size = (paths >= 0).sum(axis=1)
    if (size > lengths).any():
        raise ValueError("more steps than words")
    hits = np.full((paths.shape[1], n), -np.inf)
    labels = paths[word_row].T
    hits[:, words] = np.where(labels >= 0, scores[np.arange(len(scores)), labels], -np.inf)
    last = dst == end[row]

    def loss(values):
        link = combine(values)
        # Every plan. Sum over the labels of each visited word locally.
        weight = link + mass[dst]
        prefix = np.full(n, -np.inf)
        prefix[start] = prefix[end] = 0
        for k in forward:
            np.logaddexp.at(prefix, dst[k], prefix[src[k]] + weight[k])
        total = prefix[end]
        suffix = np.full(n, -np.inf)
        suffix[end] = -total
        for k in backward:
            np.logaddexp.at(suffix, src[k], weight[k] + suffix[dst[k]])
        grad = np.exp(prefix[src] + weight + suffix[dst])

        # Only plans spelling the observed sequence. Advance one label per hop.
        alpha = np.full((len(hits) + 1, n), -np.inf)
        alpha[0, start] = 0
        for k, hit in enumerate(hits):
            np.logaddexp.at(alpha[k+1], dst, alpha[k, src] + link)
            alpha[k+1] += hit
        exact = np.where(size == 0, 0., -np.inf)
        batch = row[last]
        np.logaddexp.at(exact, batch, alpha[size[batch], src[last]] + link[last])
        suffix.fill(-np.inf)
        for k in range(len(hits), -1, -1):
            suffix[end] = np.where(size == k, -exact, -np.inf)
            right = link + suffix[dst]
            grad -= np.exp(alpha[k, src] + right)
            if k:
                suffix.fill(-np.inf)
                np.logaddexp.at(suffix, src, right)
                suffix += hits[k-1]
        return (total-exact).sum(), distribute(grad)

    return loss


def complete(scores, values, *, gains=None):
    """Complete locally grounded steps with the best sequence of dependencies."""
    n = len(scores)
    best = scores.max(axis=1)
    anchors = best > 0
    if not anchors.any():
        return ()
    edge = np.full((n+2, n+2), -np.inf)
    i, j = np.array(list(spans(n))).T
    combine, _ = span_sums(i, j)
    edge[i, j] = combine(np.asarray(list(values)))
    value = np.zeros(n+2)
    prev = np.zeros(n+2, dtype=int)
    lower = 0
    for j in range(1, n+2):
        options = value[lower:j] + edge[lower:j, j]
        ix = int(options.argmax())
        prev[j] = lower + ix
        value[j] = options[ix]
        if j <= n:
            value[j] += best[j-1]
            if anchors[j-1]:
                lower = j
    route = []
    end = n + 1
    j = prev[end]
    while j:
        route.append(int(j-1))
        i = prev[j]
        if gains is not None and not anchors[j-1]:
            # Score change if only this insertion is removed.
            gains[j-1] = float(best[j-1] + edge[i, j] + edge[j, end] - edge[i, end])
        end, j = j, i
    return tuple(reversed(route))


def path_labels(steps, ids, direction):
    depth = max(map(len, steps))
    return np.array([[ids[f] for f in path[::direction]] + [-1] * (depth - len(path))
                     for path in steps])


def lexical(lessons):
    """Learn word scores once. Both planning and checking can use these."""
    texts, steps = zip(*lessons)
    lengths = np.array(list(map(len, texts)))
    names = list(dict.fromkeys(f for path in steps for f in path))
    if not names:
        raise ValueError("no relations to learn")
    ids = {f: i for i, f in enumerate(names)}
    words = [word for text in texts for word in text]
    count = sum(map(len, steps))
    prior = np.log(count / (max(1, len(words) - count) * len(names)))

    def train(direction):
        paths = path_labels(steps, ids, direction)

        def objective(scores):
            return alignment(scores + prior, lengths, paths)

        loss, score = linear(words, len(names), objective, 0.5, 0.05)
        return loss, direction, score

    _, direction, score = min(train(1), train(-1), key=lambda fit: fit[0])

    def evidence(ordered):
        return np.stack([score(word) for word in ordered]) + prior

    return direction, names, evidence


def fit(lessons, sentence, *, link_features=None, lexicon=None):
    """Return a reader and a positional control. Neither gets a graph."""
    lessons = tuple(lessons)
    texts, steps = zip(*lessons)
    direction, names, evidence = lexicon or lexical(lessons)
    ids = {f: i for i, f in enumerate(names)}
    depth = max(map(len, steps))

    def links(ordered):
        padded = [None, *ordered, None]
        for i, j in spans(len(ordered)):
            yield link_features(padded, i, j)

    if link_features is not None:
        ordered = [text[::direction] for text in texts]
        local = evidence([w for text in ordered for w in text])
        lengths = np.array(list(map(len, texts)))
        loss = link_objective(lengths, local, path_labels(steps, ids, 1))

        def objective(weights):
            value, grad = loss(weights.reshape(-1, 3))
            return value, grad.reshape(-1, 1)

        rows = (row for text in ordered for group in links(text) for row in group)
        _, link_score = linear(rows, 1, objective, 0.5, 0.05)

    bags = [sentence(text) for text in texts]
    support = classify(bags, [int(bool(path)) for path in steps])
    length = classify(bags, list(map(len, steps)))
    slots = {}
    for i in positions(depth):
        examples = [(bag, ids[path[i]]) for bag, path in zip(bags, steps)
                    if i in positions(len(path))]
        slots[i] = classify(*zip(*examples))

    def read(text, *, trace=None):
        """An optional trace lists input offsets and scores in execution order."""
        if not text:
            return (), ()
        bag = sentence(text)
        if not support(bag):
            return (), ()
        ordered = text[::direction]
        scores = evidence(ordered)
        gains = {} if trace is not None else None
        if link_features is None:
            active = np.flatnonzero(scores.max(axis=1) > 0)
        else:
            values = ([link_score(row)[0] for row in group] for group in links(ordered))
            active = complete(scores, values, gains=gains)
        if trace is not None:
            for k in active:
                index = k if direction == 1 else len(text) - 1 - k
                trace.append((int(index), float(scores[k].max()), gains.get(k)))
        route = tuple(names[scores[k].argmax()] for k in active)
        control = tuple(names[slots[i](bag)] for i in positions(length(bag)))
        return route, control

    return read
