"""Mine directed equality, inverse and two-hop rules over entity-valued relations."""
from collections import defaultdict, Counter
from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Rule:
    path: tuple
    target: str
    context: str
    hits: int
    tests: int
    example: tuple
    exception: tuple

    @property
    def confidence(self):
        return (self.hits + 1) / (self.tests + 2)


def paths(graph):
    for s, facts in graph.items():
        for p, o in facts.items():
            yield s, (p,), o, ((s, p, o),)
            yield o, ("", p), s, ((s, p, o),)
            for q, end in graph.get(o, {}).items():
                if end != s:
                    yield s, (p, q), end, ((s, p, o), (o, q, end))


def learn(graph, contexts, minimum=8):
    # An inverse can have several valid ends. Count a subject once per path.
    observations = defaultdict(dict)
    for s, path, end, proof in paths(graph):
        if s in graph:
            observations[s, path][end] = proof
    counts = defaultdict(Counter)
    examples = {}
    for (s, path), ends in observations.items():
        for target, value in graph[s].items():
            if path == (target,) or (len(path) == 2 and path[0] == target):
                continue
            match = value in ends
            for context in {"", contexts.get(s, "")}:
                key = path, target, context
                counts[key][match] += 1
                examples.setdefault((key, match), ends.get(value) or next(iter(ends.values())))
    rules = []
    for key, n in counts.items():
        if n[True] >= minimum and n[True] >= 4 * n[False]:
            rules.append(Rule(*key, n[True], sum(n.values()), examples[key, True],
                              examples.get((key, False), ())))
    return sorted(rules)


def infer(graph, contexts, rules):
    by_path = defaultdict(list)
    for rule in rules:
        by_path[rule.path].append(rule)
    for s, path, value, proof in paths(graph):
        for rule in by_path[path]:
            if rule.context and contexts.get(s) != rule.context:
                continue
            if value != s and rule.target not in graph.get(s, {}):
                yield (s, rule.target, value), rule, proof


def signatures(graph, contexts, minimum=8):
    """Learn the types at either end of a concept from observed cards."""
    counts = defaultdict(Counter)
    examples = {}
    for s, facts in graph.items():
        for p, o in facts.items():
            for role, node in (("subject", s), ("object", o)):
                if contexts.get(node):
                    kind = contexts[node]
                    counts[p, role][kind] += 1
                    examples.setdefault((p, role, kind), (s, p, o))
    for (p, role), kinds in sorted(counts.items()):
        for kind, n in sorted(kinds.items()):
            if n >= minimum:
                yield dict(concept=p, role=role, card=kind, count=n, total=sum(kinds.values()),
                           example=examples[p, role, kind])
