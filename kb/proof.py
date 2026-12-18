"""Check a proposed relation against live evidence, independent of question wording."""
from typing import NamedTuple


class Task(NamedTuple):
    action: str
    subject: str = ""
    relation: str = ""
    target: str = ""
    sign: int = 0


class Answer(NamedTuple):
    # Truth of the positive relation, independent of how the question was phrased.
    state: str = "?"
    facts: tuple = ()

    @property
    def evidence(self):
        return tuple(f.id for f in self.facts)

    def agrees(self, sign):
        if self.state in ("yes", "no") and sign in (-1, 1):
            return (self.state == "yes") == (sign == 1)


def documented(fact):
    return fact.basis in ("citation", "definition")


def certified(fact, rule):
    origin = dict(fact.origin)
    return (documented(fact) and origin.get("source") == rule["source"]
            and ("witness" not in rule or rule["witness"] == fact.witness)
            and origin.get("rev") == rule["rev"])


def partition(book, relation, path):
    """A learned path can end in a rank declared by its own source.

    Every step must identify one member of a certified partition in this
    version. Counting observed targets does not establish disjointness.
    """
    if not path:
        return
    witness = path[-1].witness
    family = book.partitions.get(witness)
    if not family:
        return
    source, rev, tables = family
    if all(edge.target in tables.get(edge.concept, ()) for edge in path):
        rule = dict(witness=witness, source=source, rev=rev, relation=relation,
                    path=tuple(edge.concept for edge in path), rank_ids=tables[path[-1].concept])
        if all(certified(edge, rule) for edge in path):
            return rule


def active_path(book, subject, path):
    """A cached inference loses its force on withdrawal or a competing link."""
    for edge in path:
        links = book.cells.get((subject, edge.concept), ())
        if (edge.subject != subject or edge not in links or not documented(edge)
                or {link.target for link in links} != {edge.target}):
            return ()
        subject = edge.target
    return path


def exclusion(book, task, path, rule):
    """A single-valued lineage and a second live witness for the proposed rank.

    Disjointness is a supplied property of one taxonomy release. It is
    never learned from missing values or from how many edges were observed.
    """
    if not path or not rule or rule["relation"] != task.relation:
        return Answer()
    if tuple(edge.concept for edge in path) != tuple(rule["path"]):
        return Answer()
    codes = rule["rank_ids"]
    actual, proposed = path[-1].target, task.target
    if (not codes.get(actual) or not codes.get(proposed) or actual == proposed
            or len(set(codes.values())) != len(codes)):
        return Answer()
    if not all(certified(edge, rule) for edge in path):
        return Answer()
    if any(f.target == proposed for f in book.cells.get((task.subject, task.relation), ())):
        return Answer()
    rank = path[-1].concept
    witnesses = (f for (subject, relation), links in book.cells.items()
                 if relation == rank and {x.target for x in links} == {proposed}
                 for f in links if f.subject == subject and f.concept == rank and certified(f, rule))
    witness = min(witnesses, key=lambda f: f.id, default=None)
    if witness is None:
        return Answer()
    return Answer("no", (*path, witness))


def resolve(book, task, rule=None):
    """Return a grounded answer, or unknown. Tentative claims are insufficient."""
    if not task.subject:
        return Answer()
    cell = task.subject, task.relation
    claims = book.cells.get(cell, ())
    direct = tuple(f for f in claims if documented(f))
    _, path = book.inferred.get(cell, ((), ()))
    path = active_path(book, task.subject, path)
    if task.action == "get" and not task.target:
        return Answer("get", direct or path) if direct or path else Answer()
    if task.action != "check" or not task.target or task.sign not in (-1, 1):
        return Answer()
    if rule and task.relation == rule["relation"] and task.target in rule["rank_ids"]:
        ranked = {f.target for f in (*claims, *path[-1:]) if f.target in rule["rank_ids"]}
        if len(ranked) > 1:
            return Answer()
    match = tuple(f for f in direct if f.target == task.target)
    if match:
        return Answer("yes", match)
    if path and path[-1].target == task.target:
        return Answer("yes", path)
    return exclusion(book, task, path, rule)
