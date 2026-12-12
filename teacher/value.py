"""Learn which reverse hyperlinks can settle ambiguous questions. No access to test answers."""
from collections import Counter, defaultdict
import hashlib
import heapq
from dataclasses import asdict, dataclass
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import research
import concepts
from graph_vectors import Neighbours


@dataclass(frozen=True)
class Probe:
    subject: str
    predicate: str
    default: str
    alternative: str
    probability: float


def alternatives(graph, contexts, questions, minimum=8):
    neighbours = Neighbours(graph, contexts)
    rules = concepts.learn(graph, contexts, minimum)
    paths = defaultdict(dict)
    for (s, p, o), rule, _ in concepts.infer(graph, contexts, rules):
        slot = (s, p)
        if slot in questions:
            paths[slot][o] = max(paths[slot].get(o, 0), rule.confidence)
    answers, probes = {}, []
    for s, p in sorted(questions):
        options = paths.get((s, p))
        if options:
            answers[s, p] = min(options, key=lambda x: (-options[x], x))
            continue
        if not graph.get(s):
            answers[s, p] = None
            continue
        default, _ = neighbours.predict(s, p)
        answers[s, p] = default
        # Prefer specific shared edges over generic card types.
        support = Counter()
        for feature in neighbours.features.get(s, ()):
            counts = neighbours.by_feature.get((feature, p))
            if not counts:
                continue
            weight = (1 if feature[0] else .1) / (3 + sum(counts.values()))
            for o, count in counts.items():
                if s != o:
                    support[o] += weight * count
        total = sum(support.values())
        for o in sorted(support, key=lambda x: (-support[x], x))[:6]:
            if o != default:
                probes.append(Probe(s, p, default, o, support[o] / total))
    return answers, probes


class Links:
    def __init__(self, db):
        self.db = db

    def __call__(self, probe):
        # Only the candidate's article. No card fields or outgoing links of the question article.
        return [r[0] for r in self.db.execute(
            "select distinct e.id from link l join event e on e.n=l.ev "
            "where l.src=? and l.dst=? and l.n>0 and e.live order by e.id",
            (probe.alternative, probe.subject))]


def calibration(graph, contexts, minimum=8):
    visible, keys = {}, {}
    for s, facts in graph.items():
        visible[s] = facts.copy()
        if len(facts) >= 2 and not research.discover.test_subject(s):
            digest = hashlib.sha256(("practice/" + s).encode()).digest()
            if digest[0] < 64:
                p = sorted(facts)[int.from_bytes(digest[1:5], "big") % len(facts)]
                keys[s, p] = visible[s].pop(p)
    _, tasks = alternatives(visible, contexts, keys, minimum)
    return tasks, keys


def priority(task):
    return -task.probability, task.subject, task.predicate, task.alternative


def practice(tasks, keys, lookup, budget):
    stats = defaultdict(Counter)
    log = []
    seen = set()
    for task in sorted(tasks, key=priority):
        if len(log) == budget:
            break
        slot = task.subject, task.predicate
        if slot in seen:
            continue
        seen.add(slot)
        events = lookup(task)
        delta = int(task.alternative == keys[slot]) - int(task.default == keys[slot])
        for topic in ("", task.predicate):
            stats[topic]["attempts"] += 1
            if events:
                stats[topic]["linked"] += 1
                stats[topic]["gain"] += delta
        log.append(dict(**asdict(task), events=events, delta=delta))
    return stats, log


def utility(task, stats):
    if stats is None:
        return task.probability
    prior = stats.get("", {})
    global_rate = prior.get("gain", 0) / max(1, prior.get("attempts", 0))
    topic = stats.get(task.predicate, {})
    benefit = (topic.get("gain", 0) + 20 * global_rate) / (topic.get("attempts", 0) + 20)
    return task.probability * max(benefit, 0)


def investigate(defaults, tasks, stats, lookup, budget, random_seed=None):
    tasks = sorted(tasks, key=lambda t: (-utility(t, stats), priority(t)))
    if random_seed is not None:
        random.Random(random_seed).shuffle(tasks)
    answers, log = defaults.copy(), []
    changed = set()
    for task in tasks:
        if len(log) == budget:
            break
        slot = task.subject, task.predicate
        if slot in changed:
            continue
        events = lookup(task)
        switch = bool(events) and utility(task, stats) > 0
        if switch:
            answers[slot] = task.alternative
            changed.add(slot)
        log.append(dict(**asdict(task), events=events, utility=utility(task, stats), switch=switch))
    return answers, log


def online(defaults, tasks, lookup, budget, joint=False):
    """Learn which pages link back to their members during the actual search."""
    groups = defaultdict(list)
    for task in sorted(tasks, key=priority, reverse=True):
        groups[task.alternative, task.predicate].append(task)

    queues = defaultdict(list)
    topics = defaultdict(Counter)
    counts = defaultdict(Counter)
    changed = set()

    def offer(group):
        pending = groups[group]
        while pending and (pending[-1].subject, pending[-1].predicate) in changed:
            pending.pop()
        if pending:
            task = pending[-1]
            stats = counts[group]
            # Smooth the observed link rate. A miss discounts a page, never disproves a fact.
            score = task.probability * (1 + stats["links"]) / (4 + stats["checks"])
            heapq.heappush(queues[task.predicate], (-score, priority(task), group))

    for group in groups:
        offer(group)
    answers, log = defaults.copy(), []
    def topic_weight(p):
        if not joint:
            return 1.
        stats = topics[p]
        return ((1 + stats["links"]) / (16 + stats["checks"])) ** .5

    while queues and len(log) < budget:
        # Only the first page in each topic can win. Topic feedback changes the
        # cross-topic order without invalidating any page heap.
        p = min(queues, key=lambda k: (queues[k][0][0] * topic_weight(k), queues[k][0][1]))
        neg, _, group = heapq.heappop(queues[p])
        if not queues[p]:
            del queues[p]
        task = groups[group].pop()
        slot = task.subject, task.predicate
        if slot not in changed:
            events = lookup(task)
            log.append(dict(**asdict(task), events=events, switch=bool(events), utility=-neg*topic_weight(p),
                            prior=dict(counts[group]), topic_prior=dict(topics[p])))
            topics[p]["checks"] += 1
            counts[group]["checks"] += 1
            if events:
                topics[p]["links"] += 1
                counts[group]["links"] += 1
                answers[slot] = task.alternative
                changed.add(slot)
        offer(group)
    return answers, log
