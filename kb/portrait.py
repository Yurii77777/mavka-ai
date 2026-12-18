"""Read-only, separately authored facts. No dialogue state belongs here."""
from calendar import monthrange
from collections import defaultdict
from datetime import date
import json
from types import MappingProxyType
from typing import NamedTuple

import pour


class Value(NamedTuple):
    items: tuple
    by: tuple


class Portrait:
    """A functional path can end in several values. Never choose between conflicting owners."""
    def __init__(self, paths):
        links, fields, evidence = {}, defaultdict(dict), {}
        with pour.classroom(paths, {"thing", "concept", "claim"}) as school:
            for sid, name, ev in school.c.execute("select sid,label,ev from thing"):
                key, origin = school.origin(ev)
                fields[sid, "name"][name] = key
                evidence[key] = origin
            rows = school.c.execute("""
                select thing,concept,obj,value,sign,claim.ev,many,valid_from,valid_to
                from claim join concept on concept.name=claim.concept order by claim.ev""")
            for sid, rel, target, raw, sign, ev, many, start, end in rows:
                if sign != 1 or start or end or rel == "name":
                    raise ValueError("expected a positive, undated profile property")
                key, origin = school.origin(ev)
                evidence[key] = origin
                group = fields[sid, rel]
                item = next(iter(json.loads(raw).values()))
                if not many and group and item not in group:
                    raise ValueError(f"conflicting values for {sid}.{rel}")
                group[item] = key
                if target and not many:
                    links[sid, rel] = target

        self._links = MappingProxyType(links)
        self._fields = MappingProxyType({k: Value(tuple(v), tuple(v.values())) for k, v in fields.items()})
        self._sources = MappingProxyType({k: MappingProxyType(v) for k, v in evidence.items()})

    def read(self, path, root="@self"):
        *steps, field = path.split(".")
        by = []
        for step in steps:
            by.extend(self._fields[root, step].by)
            root = self._links[root, step]
        items, sources = self._fields[root, field]
        return Value(items, tuple(by) + sources)

    def one(self, path):
        item, = self.read(path).items
        return item

    def source(self, key):
        return dict(self._sources[key])


def elapsed(start: date, today: date):
    """Whole calendar months from the original anniversary, then actual days."""
    if today < start:
        raise ValueError("date before creation")

    def anniversary(months):
        year, month = divmod(start.month - 1 + months, 12)
        year += start.year
        month += 1
        return date(year, month, min(start.day, monthrange(year, month)[1]))

    count = 12 * (today.year - start.year) + today.month - start.month
    if anniversary(count) > today:
        count -= 1
    return *divmod(count, 12), (today - anniversary(count)).days
