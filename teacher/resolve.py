"""Read name evidence before attempting a graph path."""
import math

import common
import compose
import meaning
from typed import IS
import uncertainty


def shortlist(ranked):
    """Drop a tied group if it straddles the retrieval budget."""
    if len(ranked) <= compose.POOL:
        return ranked
    cutoff = ranked[compose.POOL][1]
    return [(a, score) for a, score in ranked[:compose.POOL] if score > cutoff]


def mentions(question, lookup):
    """Use the store's tokenizer and name index. Keep the strongest mention per ID."""
    words, low, memo = compose.name_tokens(question)
    quotes = memo["quoted"]
    capitals = [bool(i and word[:1].isupper()) for i, word in enumerate(words)]
    best = {}
    inside = {k for begin, end in quotes.items() for k in range(begin+1, end)}
    for i in range(len(words)):
        if i in inside:
            continue
        quoted = i in quotes
        for j, name in compose.name_spans(low, i, quotes.get(i)):
            if not quoted and (not any(capitals[i:j]) or any(k in quotes for k in range(i, j))):
                continue
            entries = lookup(name)
            if not entries:
                continue
            total = sum(n for _, n in entries)
            for a, n in shortlist(entries):
                signals = (quoted, j-i, n / total, math.log1p(n), math.log1p(total), sum(capitals[i:j]))
                best[a] = max(best.get(a, ()), signals)
            break
    return best


def index(kb, describe):
    """Only the name book, titles, kinds and descriptor marks. Never follow an answer edge."""
    def lookup(name):
        return kb.names().execute("select art,n from name where name=? and n>0 "
                                  "order by n desc,art", (name,)).fetchall()

    def options(q):
        scores, coverage = kb.title_scores(kb.qterms(q))
        titles = dict(shortlist(sorted(scores.items(), key=lambda x: -x[1])))
        alias = mentions(q, lookup)
        names = {a: (kb.name(a), kb.label(a)) for a in [*titles, *alias]}
        features = describe(q, names)
        words = set(common.stems(q))
        result = {}
        for a, (_, label) in names.items():
            rank = 1 / (1 + sum(s > titles[a] for s in titles.values())) if a in titles else 0.
            kind = (kb.referent(a) or ("",))[0] or ""
            marks = frozenset(x for x, in kb.graph().execute(
                "select key from edge where src=? and concept=? and p is null", (a, IS)))
            shared = words & marks
            cues = (*features[a], a in titles, rank, coverage.get(a, 0.),
                    *alias.get(a, (0.,)*6), len(shared), len(shared - set(common.stems(label or ""))))
            result[a] = meaning.Candidate(cues, kind, marks)
        return result

    return options


def resolver(kb, describe, items, labels, error_cost, ask_cost=None, reliability=1., corruption=0.):
    options = index(kb, describe)
    roles = {q: path[0] for q, path, _ in items if path}
    rank = meaning.fit((roles[q], options(q), a) for q, a in labels if q in roles)

    def read(q, path, reply=None, *, can_answer=None):
        pool = options(q)
        mass = rank(path[0], pool)
        fields = {"title": {a: kb.name(a) for a in pool},
                  "label": {a: kb.label(a) for a in pool},
                  "kind": {a: item.kind or None for a, item in pool.items()}}
        check = None
        if ask_cost is not None:
            questions = (uncertainty.Question(name, values, ask_cost, reliability)
                         for name, values in fields.items())
            check = uncertainty.select(mass, questions, error_cost, can_answer=can_answer,
                                       corruption=corruption)
        request = None
        if check:
            test = check.question
            request = dict(field=test.name, choices=sorted(check.choices), gain=check.gain,
                           cost=check.cost, corruption=corruption, answered=reply in check.support,
                           min_support=check.support.get(reply))
        hypotheses = [dict(subject=a, name=fields["title"][a], weight=mass.get(a, 0.))
                      for a in sorted(pool, key=lambda a: -mass.get(a, 0.))]
        detail = dict(hypotheses=hypotheses, outside=mass[None], clarification=request)
        if request and not request["answered"]:
            return None, detail
        posterior = check.observe(mass, reply) if check else mass
        return uncertainty.decide(posterior, error_cost).subject, detail

    return read


def obstacle(kb, result):
    """Report the first premise that cannot support a unique next step.

    The graph already discounts copies and distinguishes exclusive from
    set-valued properties. Reuse its scores. Do not let sorting or the
    existence of a later step break a tie.
    """
    stopped = result.get("stopped") or {}
    trace = result.get("chain") or stopped.get("trace") or []
    slots = [(step["thing"], step["concept"]) for step in trace]
    if stopped.get("why") == "missing bond":
        slots.append((stopped["thing"], stopped["concept"]))
    for a, action in slots:
        # Group aliases of the same object, but keep namesakes distinct.
        values = {}
        for edge in compose.bonds(kb, a, action, least=0.):
            target = edge["dst"] if edge["dst"] is not None else edge["key"]
            values.setdefault(target, edge["p"])
        strong = sum(p >= .5 for p in values.values())
        if strong == 1 and max(values.values()) > .5:
            continue
        reason = "missing" if not values else "weak"
        if len(values) > 1:
            many = kb.graph().execute("select 1 from many where concept=?", (action,)).fetchone()
            reason = "multiple" if many else "conflict"
        return dict(thing=a, concept=action, reason=reason, alternatives=len(values))
    if stopped:
        return dict(thing=stopped["thing"], concept=stopped["concept"], reason="unlinked")
