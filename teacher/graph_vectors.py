"""CPU translation embeddings. A vector ranking is a proposal, never evidence."""
from collections import defaultdict, Counter
import numpy as np


class Model:
    def __init__(self, dim=32, seed=42):
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        self.entities, self.relations = {}, {}
        self.x = self.r = np.empty((0, dim), dtype=np.float32)

    def extend(self, table, vectors, names):
        new = sorted(set(names) - table.keys())
        for name in new:
            table[name] = len(table)
        init = self.rng.normal(0, self.dim ** -.5, (len(new), self.dim))
        return np.vstack([vectors, init.astype(np.float32)])

    def fit(self, triples, epochs=8):
        triples = sorted(triples)
        if not triples:
            raise ValueError("no entity edges to learn from")
        self.x = self.extend(self.entities, self.x, (x for s, _, o in triples for x in (s, o)))
        self.r = self.extend(self.relations, self.r, (p for _, p, _ in triples))
        rows = np.array([(self.entities[s], self.relations[p], self.entities[o])
                         for s, p, o in triples])
        tails = defaultdict(set)
        for _, p, o in triples:
            tails[p].add(o)
        self.tails = {p: sorted(values) for p, values in tails.items()}
        self.tail_ids = {p: np.array([self.entities[o] for o in values]) for p, values in self.tails.items()}
        for _ in range(epochs):
            self.rng.shuffle(rows)
            for start in range(0, len(rows), 512):
                h, p, t = rows[start:start+512].T
                n = self.rng.integers(len(self.x), size=len(h))
                pred = self.x[h] + self.r[p]
                pos, neg = pred - self.x[t], pred - self.x[n]
                use = (n != t) & ((pos**2 - neg**2).sum(1) > -1)
                if not use.any():
                    continue
                # Average shared-node updates in a batch to bound hub gradients.
                def step(matrix, ids, grad):
                    unique, index, counts = np.unique(ids, return_inverse=True, return_counts=True)
                    delta = np.zeros((len(unique), self.dim), dtype=np.float32)
                    np.add.at(delta, index, grad)
                    updated = matrix[unique] - .12 * delta / counts[:, None]
                    matrix[unique] = updated / np.maximum(1, np.linalg.norm(updated, axis=1, keepdims=True))
                a, b = pos[use], neg[use]
                step(self.x, np.concatenate([h[use], t[use], n[use]]), np.vstack([a-b, -a, b]))
                step(self.r, p[use], a-b)

    def rank(self, subject, relation, limit=3):
        if subject not in self.entities or relation not in self.tails:
            return []
        names = self.tails[relation]
        q = self.x[self.entities[subject]] + self.r[self.relations[relation]]
        ids = self.tail_ids[relation]
        distances = ((self.x[ids] - q)**2).sum(1)
        return [(names[i], float(1 / (1 + distances[i]))) for i in
                np.argsort(distances, kind="stable")[:limit+1] if names[i] != subject][:limit]

    def save(self, path):
        np.savez_compressed(path, entities=list(self.entities), relations=list(self.relations),
                            x=self.x, r=self.r)


class Neighbours:
    """Conditional tail counts for subjects sharing a card type or a labelled edge."""
    def __init__(self, graph, contexts):
        self.by_feature = defaultdict(Counter)
        self.features = {}
        self.common = defaultdict(Counter)
        for s, facts in graph.items():
            features = list(facts.items())
            if s in contexts:
                features.append((None, contexts[s]))
            self.features[s] = features
            for p, o in facts.items():
                self.common[p][o] += 1
                for feature in features:
                    if feature[0] != p:
                        self.by_feature[feature, p][o] += 1
        self.prior = {p: max(counts, key=lambda x: (counts[x], x)) for p, counts in self.common.items()}

    def predict(self, s, p):
        votes = Counter()
        for feature in self.features.get(s, ()):
            counts = self.by_feature.get((feature, p))
            if counts:
                total = sum(counts.values())
                for o, n in counts.items():
                    if o != s:
                        votes[o] += n / (total + 3)
        if votes:
            best = max(votes, key=lambda x: (votes[x], x))
            return best, votes[best] / (1 + sum(votes.values()))
        return self.prior.get(p), 0.
