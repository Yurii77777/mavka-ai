"""Ask about missing slots suggested by co-occurrence, paths and embeddings."""
from collections import Counter, defaultdict
from itertools import permutations
import math

from concepts import infer


def candidates(graph, contexts, rules, model, asked, neighbours):
    pairs, counts = Counter(), Counter()
    for facts in graph.values():
        counts.update(facts.keys())
        pairs.update(permutations(facts, 2))
    related = defaultdict(list)
    for (a, b), n in pairs.items():
        if n >= 3:
            related[a].append((n / counts[a], b))
    by_slot = defaultdict(dict)
    for (s, p, o), rule, proof in infer(graph, contexts, rules):
        if (s, p) in asked:
            continue
        slot = by_slot[s, p]
        if o not in slot or rule.confidence > slot[o]["strength"]:
            slot[o] = dict(method="rule", strength=rule.confidence, proof=proof,
                           path=rule.path, context=rule.context)
    for s, facts in graph.items():
        possible = {}
        for a in facts:
            for probability, p in related[a]:
                if p not in facts and (s, p) not in asked:
                    possible[p] = max(probability, possible.get(p, 0))
        for p in sorted(possible, key=lambda p: (-possible[p], p))[:2]:
            by_slot.setdefault((s, p), {})
    for (s, p), options in sorted(by_slot.items()):
        for o, score in model.rank(s, p):
            if o in options:
                options[o]["vector"] = score
            else:
                options[o] = dict(method="vector", strength=score, vector=score)
        nearby, score = neighbours.predict(s, p)
        if nearby and nearby != s and nearby not in options:
            options[nearby] = dict(method="neighbour", strength=score)
        if not options:
            continue
        ranked = sorted(options, key=lambda o: (-options[o]["strength"], o))
        yield dict(subject=s, predicate=p, choices=[dict(value=o, **options[o]) for o in ranked[:3]],
                   utility=1 + math.log1p(counts[p]), cost=1 + len(options) / 10)
