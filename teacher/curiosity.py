"""Choose investigations before the checker sees them. Discount repeated topics."""
from collections import defaultdict
import heapq
import math


def select(tasks, history, budget):
    groups = defaultdict(list)
    for task in tasks:
        first = task["choices"][0]
        topic = (task["predicate"], first["method"])
        hits, attempts = history[topic]
        rate = (hits + 1) / (attempts + 2)
        explore = 1 / math.sqrt(attempts + 1)
        score = first["strength"] * task["utility"] * (rate + explore) / task["cost"]
        heapq.heappush(groups[topic], (-score, task["subject"], task))
    queue = [(group[0][0], topic, 0) for topic, group in groups.items()]
    heapq.heapify(queue)
    while queue and budget:
        priority, topic, n = heapq.heappop(queue)
        group = groups[topic]
        _, _, task = heapq.heappop(group)
        yield dict(task, priority=-priority)
        budget -= 1
        if group:
            heapq.heappush(queue, (group[0][0] / math.sqrt(n + 2), topic, n + 1))
