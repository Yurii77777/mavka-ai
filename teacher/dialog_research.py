"""Bounded searches read the shared KB. A private journal can supply checked premises."""
import sqlite3
import time

from common import stems
from learning import live_claims


class Stop(Exception):
    def __init__(self, status, **detail):
        self.status, self.detail = status, detail


class Search:
    def __init__(self, kb, seconds, memory=None, verify=False):
        self.kb, self.db = kb, kb.t
        self.memory, self.verify = memory, verify
        self.deadline = time.monotonic() + seconds
        self.steps = []

    def check(self):
        if time.monotonic() >= self.deadline:
            raise Stop("budget")

    def article(self, a):
        self.check()
        row = self.db.execute("select sid,title from art where id=?", (a,)).fetchone()
        if not row:
            raise Stop("unknown")
        return row

    def graph_step(self, a, f, claims):
        rows = self.kb.graph().execute(
            "select dst,key,p,fact from edge where src=? and concept=? and p>=.5 limit 9",
            (a, f)).fetchall()
        if len(rows) > 1:
            raise Stop("conflict", alternatives=[x[1] for x in rows[:3]])
        if not rows:
            return None
        dst, key, belief, fact = rows[0]
        target = self.article(dst)[0] if dst is not None else None
        support = [(c.witness, c.event) for c in claims if c.sign == 1 and not c.alternatives and
                   ((target and c.obj == target) or (not target and not c.obj and c.held == key.lower()))]
        if target and any(c.obj and c.obj != target for c in claims):
            # The graph names another value. A competing account cannot
            # be treated as a gap and silently filled from the claims.
            raise Stop("conflict", alternatives=[key])
        if not support or (not fact and belief < .8):
            return None
        return dict(via="graph", key=self.kb.label(dst) if dst is not None else key, dst=dst,
                    witnesses=sorted({w for w, _ in support}), events=[eid for _, eid in support])

    def corroborated(self, sid, f, claims):
        # A missing edge is not permission to reinterpret a sentence or a
        # similarity. Two distinct import families must name the very same ID.
        if not self.memory or not claims:
            return None
        targets = {c.obj for c in claims}
        if len(targets) > 1:
            raise Stop("conflict")
        obj = targets.pop()
        if not obj or obj == sid:
            return None
        row = self.db.execute("select num from thing where sid=?", (obj,)).fetchone()
        if not row:
            return None
        step = dict(via="claims", key=self.kb.label(row[0]), dst=row[0],
                    subject=sid, concept=f, object=obj,
                    events=[c.event for c in claims], witnesses=sorted({c.witness for c in claims}))
        return step

    def resolve(self, a, f, final):
        sid, title = self.article(a)
        claims = live_claims(self.kb, sid, f)
        if claims is None:
            raise Stop("budget")
        denied = [c.event for c in claims if c.sign < 0]
        if denied:
            raise Stop("denied", events=denied)
        if claims and all(c.alternatives for c in claims):
            options = {v for c in claims for v in c.alternatives}
            names = []
            if len(options) <= 4:
                for value in sorted(options):
                    row = self.db.execute("select title from thing where sid=?", (value,)).fetchone()
                    names.append(row[0] if row else value)
            raise Stop("multiple", alternatives=names, events=[c.event for c in claims])
        step = self.memory.recall(self.kb, sid, f, claims) if self.memory and not self.verify else None
        if step is None:
            step = self.graph_step(a, f, claims) or self.corroborated(sid, f, claims)
        if step is None:
            raise Stop("unknown")
        dst = step["dst"]
        if dst == a or step["key"].casefold() == title.casefold():
            raise Stop("unknown")
        obj = self.article(dst)[0] if dst is not None else None
        for c in claims:
            if (c.obj and c.obj != obj) or (not c.obj and (c.held or "").casefold() != step["key"].casefold()):
                raise Stop("conflict", events=[c.event])
        self.check()
        step = dict(step, title=title, subject=sid, concept=f, object=obj)
        if self.memory and not self.memory.journal.origins(self.kb, step, claims):
            raise Stop("unverified")
        self.steps.append(step)
        if dst is None and (not final or self.kb.concept_types().get(f) == "name"):
            raise Stop("unlinked")
        return dst

    def report(self, status, gap=None):
        return dict(status=status, steps=self.steps, gap=gap)


def resolve_name(kb, text):
    # Full titles and complete aliases only. Never choose an arbitrary substring.
    titles = kb.t.execute("select num from thing where title=? limit 2", (text,)).fetchall()
    if titles:
        return titles[0][0] if len(titles) == 1 else None
    rows = kb.t.execute("select art,n from name where name=? order by n desc limit 513",
                        (text.lower(),)).fetchall()
    if (rows and len(rows) <= 512 and rows[0][1] >= 3
            and rows[0][1] >= .8 * sum(n for _, n in rows)):
        return rows[0][0]


def resolve_title(kb, title, cls, verbatim=False):
    """Look up a quoted name and record whether its class was necessary."""
    if cls:
        from compose import qualified
        matches = qualified(kb, title, cls)
        if matches is None or matches:
            return (matches[0] if matches and len(matches) == 1 else None), True
    subject = resolve_name(kb, title)
    if verbatim:
        # The flat reader may have recognized only a fragment. Require both
        # the verbatim title and a single entry in the name index.
        forms = kb.t.execute("select art from name where name=? limit 2", (title.lower(),)).fetchall()
        if (cls or subject is None or kb.name(subject) != title
                or len(forms) != 1 or forms[0][0] != subject):
            return None, False
    return subject, False


def grounded(kb, context, subject):
    # Resolve the subject independently of which namesakes still have edges.
    if not context or not context.get("complete") or subject is None:
        return False
    title = context.get("title")
    if title:
        verbatim = context.get("named") != subject
        resolved, qualified = resolve_title(kb, title, context.get("cls"), verbatim)
        return resolved == subject and (qualified or not verbatim or context.get("anchors", [])[:1] == [subject])
    if subject != context.get("named"):
        return False
    # A namesake can win the search just because it still has an edge.
    # Use the candidates in their order before walking the graph, giving
    # precedence to an exact title within the span recognized as a name.
    anchors = context.get("anchors", [])
    exact = [a for a in anchors if kb.name(a) == context.get("written")]
    return exact == [subject] if exact else bool(anchors) and anchors[0] == subject


def requested(kb, q, subject):
    concept, score = kb.asked(q, subject)
    if not concept or score < .74:
        return None
    # A single outer hop must account for all remaining content. A strong
    # score for one word cannot dispose of a second term in the question.
    asks = {word for word, readings in kb.forms(q) if any(r[0] == "ask" for r in readings)}
    terms = stems(" ".join(w for w in q.split() if w.lower() not in asks))
    best = max(kb._paths, key=lambda x: x["v"])
    other = max((x["v"] for x in kb._paths if x["concept"] != concept), default=0)
    return concept if terms == [best.get("word")] and score - other >= .08 else None


class Investigator:
    memory = None
    requested = staticmethod(requested)

    def __init__(self, language, seconds=.5):
        self.seconds = seconds
        self.asks_why = language.asks_why

    def receipt(self, kb, r):
        if r.get("research"):
            return r["research"]
        if r.get("key") and (r.get("bond") or r.get("chain")):
            # The reader's rendering of a chain is not a quotation from a source.
            return dict(status="unverified", steps=[])
        if r.get("source") and r.get("key"):
            return dict(source=r["source"], quote=(r.get("answer") or "")[:400])
        return None

    @staticmethod
    def understood(probability, lead, plan):
        return probability >= .6 and lead >= .2 and plan >= .7

    def review(self, kb, q, alone, best, probability, lead, original):
        # Only search for a missing step in a complete, unambiguous plan.
        r = original or {}
        stop = r.get("stopped")
        if (r.get("key") or r.get("cannot") or r.get("clarify") or not stop
                or best["kind"] != "alone" or not self.understood(probability, lead, r.get("pr", 0))
                or stop["why"] not in ("missing bond", "unlinked value")):
            return original
        a = (stop["trace"] or [stop])[0]["thing"]
        if (not grounded(kb, alone.context, a)
                or kb.graph() is None or not kb.concept_types()):
            return original
        outer = alone.context.get("outer")
        hops = list(r["hops"]) + ([None] if outer else [])
        result = self.run(kb, q, a, hops, outer, original)
        if result and result.get("research", {}).get("status") in ("supported", "multiple"):
            return result
        return original

    def run(self, kb, q, a, hops, outer=None, original=None, verify=False):
        search = Search(kb, self.seconds, self.memory, verify)
        # These connections belong to the Hub worker. Never leave a timeout installed
        # for the next user, even after SQLite interrupts a long lookup.
        connections = (kb.t, kb.graph())
        try:
            for db in connections:
                db.set_progress_handler(lambda: time.monotonic() >= search.deadline, 2000)
            return self.follow(search, q, a, hops, outer, original)
        finally:
            for db in connections:
                db.set_progress_handler(None, 0)

    def follow(self, search, q, a, hops, outer, original):
        kb = search.kb
        for index, f in enumerate(hops):
            last = index == len(hops)-1
            try:
                if f is None:
                    f = self.requested(kb, outer, a)
                    if not f:
                        if original is None:
                            raise Stop("relation")
                        return original
                dst = search.resolve(a, f, last)
            except (Stop, sqlite3.OperationalError) as exc:
                reason = exc.status if isinstance(exc, Stop) else "unavailable"
                detail = exc.detail if isinstance(exc, Stop) else {}
                if time.monotonic() >= search.deadline:
                    reason = "budget"
                search.db.set_progress_handler(None, 0)
                try:
                    title = kb.name(a)
                except sqlite3.OperationalError:
                    title = "?"
                gap = dict(title=title, concept=f or "?", **detail)
                return dict(thing=a, concept=f, dst=None, key="", level="none", confirmed=None,
                            research=search.report(reason, gap), **{"from": "research"})
            if not last:
                a = dst
        key = search.steps[-1]["key"]
        return dict(thing=a, concept=f, dst=dst, key=key, level="doubt", confirmed=None,
                    kind=kb.concept_types().get(f), research=search.report("supported"),
                    **{"from": "research"})
