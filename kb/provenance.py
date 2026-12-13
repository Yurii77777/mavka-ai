"""Independence is a property of a set of reports on one relation."""
import json
from collections import defaultdict
from functools import cache
from graphlib import CycleError, TopologicalSorter
from itertools import combinations

import typed


PRIVATE = {*typed.OWN, "user", "mavka"}
LIMIT = 16


def publishers(world, graph, aliases):
    """Only the declarations in the current store register witnesses."""
    owners, groups = {}, defaultdict(set)
    for name, body, origin in world.execute("""select w.name,w.body,e.origin from witness w
            join event e on w.ev=e.n where e.live and e.type='witness'"""):
        publisher = json.loads(origin)["source"]
        base = json.loads(body)["of"]
        if not PRIVATE.intersection((name, publisher, base)):
            owners[name] = publisher
            groups[base].add(publisher)
    roots = {s: s for s in owners.values()} if aliases is None else dict(aliases)
    # Known common origins and measured dependence can only merge families.
    # The table also contains pairs of extractors, which are not publishers.
    def merge(names):
        family = {roots[s] for s in names if s in roots}
        if len(family) > 1:
            label = min(family)
            for s, f in roots.items():
                if f in family:
                    roots[s] = label
    for group in groups.values():
        merge(group)
    if graph is not None and graph.execute(
            "select 1 from sqlite_master where type='table' and name='copies'").fetchone():
        # The copying directions are mutually exclusive hypotheses. Each
        # share already includes its posterior probability (belief.copying).
        for a, b in graph.execute("select a,b from copies where dep>=.95 and ab+ba>=.5"):
            merge(groups.get(a, {a}) | groups.get(b, {b}))
    return owners, roots


def ancestry(links, roots):
    """Follow all declared dependencies within a slot. An empty list is unknown."""
    parents = defaultdict(set)
    invalid = set(PRIVATE)
    for source, upstream in links:
        if upstream == []:
            invalid.add(source)
        parents[source].update(upstream or ())

    if not any(parents.values()):
        return {s: {roots.get(s, s)} for s in parents if s not in invalid and roots.get(s, s) not in PRIVATE}
    order = TopologicalSorter(parents)
    try:
        order.prepare()
    except CycleError:
        pass  # get_ready still yields everything outside cycles and their descendants
    paths = {}
    while order.is_active():
        ready = order.get_ready()
        for s in ready:
            root = roots.get(s, s)
            deps = parents.get(s, ())
            if s not in invalid and root not in PRIVATE and all(p in paths for p in deps):
                paths[s] = {root}.union(*(paths[p] for p in deps))
        order.done(*ready)
    return {s: paths[s] for s in parents if s in paths}


def independent(groups):
    """Largest set of disjoint reports in a bounded proof. Prefer direct evidence in ties."""
    if len(groups) <= 1:
        return list(groups)
    ids = tuple(sorted(groups, key=lambda r: (len(groups[r]), r)))
    if len(ids) > LIMIT:
        # The batch drawing may be larger than a proof. Use a conservative
        # maximal set instead of an exponential search on unbounded input.
        used, kept = set(), []
        for r in ids:
            if used.isdisjoint(groups[r]):
                kept.append(r)
                used.update(groups[r])
        return sorted(kept)

    @cache
    def choose(ids):
        if not ids:
            return ()
        a, *rest = ids
        free = tuple(b for b in rest if groups[a].isdisjoint(groups[b]))
        keep = (a,) + choose(free)
        if len(keep) >= len(rest) or len(free) == len(rest):
            return keep
        skip = choose(tuple(rest))
        return skip if len(skip) > len(keep) else keep
    result = sorted(choose(ids))
    choose.cache_clear()
    return result


def votes(records, exclude=()):
    groups = defaultdict(set)
    for record in records:
        root = record["root"]
        if root not in exclude:
            groups[root].update(record.get("lineage", (root,)))
    return independent(groups)


def controls(groups, target):
    """For calibration (up to 64 claims) we only need an independent pair."""
    other = [r for r in groups if groups[target].isdisjoint(groups[r])]
    if any(groups[a].isdisjoint(groups[b]) for a, b in combinations(other, 2)):
        return other
    return []
