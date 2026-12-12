"""Separate source evidence from proposals. Never count a prediction as a witness."""
from collections import defaultdict


def index(rows):
    slots = defaultdict(list)
    for r in rows:
        slots[r["subject"], r["predicate"]].append(r)
    return slots


def check(value, rows):
    yes, no, uncertain = [], [], []
    for row in rows:
        if row["literal"] is not None or row["value"] is None:
            uncertain.append(row["event"])
        elif row["value"] == value:
            (yes if row["sign"] == 1 else no).append(row["event"])
        elif row["sign"] == 1:
            no.append(row["event"])
    if yes and no:
        return "conflict", yes + no
    if yes:
        return "confirmed", yes
    if no:
        return "different", no
    return "unknown", uncertain


def verdict(task, rows):
    for choice in task["choices"]:
        choice["status"], choice["events"] = check(choice["value"], rows)
    return next((c for c in task["choices"] if c["status"] == "confirmed"), None)


def graph_of(slots):
    graph = defaultdict(dict)
    for (s, p), rows in slots.items():
        for r in rows:
            o = r["value"]
            if o and s != o and check(o, rows)[0] == "confirmed":
                graph[s][p] = o
                break
    return graph
