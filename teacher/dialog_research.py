"""Bounded searches read the shared KB. A private journal can supply checked premises."""
from collections import defaultdict
import sqlite3
import time

import value


class Stop(Exception):
    def __init__(self, status, **detail):
        self.status, self.detail = status, detail


class Search:
    def __init__(self, kb, language, seconds, probes, memory=None, verify=False):
        self.kb, self.db, self.language = kb, kb.t, language
        self.memory, self.verify = memory, verify
        self.deadline = time.monotonic() + seconds
        self.probes = probes
        self.log = []
        self.steps = []
        self.pages = 0

    def check(self):
        if time.monotonic() >= self.deadline:
            raise Stop("budget")

    def article(self, a):
        self.check()
        row = self.db.execute("select sid,title,p0,np from art where id=?", (a,)).fetchone()
        if not row:
            raise Stop("unknown")
        return row

    def identify(self, key, a):
        # An intermediate literal needs an actual, unambiguous referent to continue.
        self.check()
        row = self.db.execute("select num from thing where title=?", (key,)).fetchone()
        names = self.db.execute("select art,n from name where name=? limit 65", (key.lower(),)).fetchall()
        if len(names) > 64:
            return None
        if row:
            candidate = row[0]
        elif names and sum(n for _, n in names) >= 3:
            candidate = max(names, key=lambda pair: pair[1])[0]
        else:
            return None
        if candidate == a or sum(n for i, n in names if i == candidate) < .9 * sum(n for _, n in names):
            return None
        return candidate

    def claims(self, sid, concept):
        sql = """select c.obj,c.held,c.sign,c.witness,e.id from claim c
                 join event e on e.n=c.ev where c.thing=? and c.concept=? and e.live
                 and c.valid_from is null and c.valid_to is null limit 17"""
        rows = self.db.execute(sql, (sid, concept)).fetchall()
        if len(rows) > 16:
            raise Stop("budget")
        return rows

    def graph_step(self, a, sid, f, claims):
        rows = self.kb.graph().execute(
            "select dst,key,who,p,fact from edge where src=? and concept=? and p>=.5 limit 9",
            (a, f)).fetchall()
        if len(rows) > 1:
            raise Stop("conflict", alternatives=[x[1] for x in rows[:3]])
        if not rows:
            return None
        dst, key, who, belief, fact = rows[0]
        target = self.article(dst)[0] if dst is not None else None
        support = [(w, eid) for obj, held, sign, w, eid in claims if sign == 1 and
                   ((target and obj == target) or (not target and not obj and held == key.lower()))]
        if not support or (not fact and belief < .8):
            return None
        return dict(via="graph", key=self.kb.label(dst) if dst is not None else key, dst=dst,
                    witnesses=sorted({w for w, _ in support}), events=[eid for _, eid in support])

    def passages(self, a, sid, f, start, count):
        hits = {}
        for i in range(min(count, 5)):
            self.check()
            if self.pages >= 10:
                raise Stop("budget")
            self.pages += 1
            for j, sent in enumerate(self.kb.sents(start + i)[:4]):
                for key, quote in self.language.extracts(f, sent[:1000], i == j == 0):
                    event = self.db.execute("""select e.id from passage p join event e on e.n=p.ev
                            where p.id=? and p.thing=? and p.ord=? and e.live""",
                            (start+i+1, sid, i)).fetchone()
                    if not event:
                        continue
                    hits.setdefault(key, dict(via="passage", paragraph=i+1, sentence=j+1,
                                               passage=start+i, quote=quote, key=key, events=[event[0]]))
        if len(hits) > 1:
            raise Stop("conflict", alternatives=list(hits)[:3])
        if hits:
            step = next(iter(hits.values()))
            step["dst"] = self.identify(step["key"], a) if not step["key"].isdigit() else None
            if step["dst"] is not None:
                step["key"] = self.kb.label(step["dst"])
            return step

    def inverse(self, sid, f):
        other = self.language.INVERSE.get(f)
        if not other:
            return None
        self.check()
        rows = self.db.execute("""select c.thing,t.num,c.sign,e.id from claim c join thing t on t.sid=c.thing
                    join event e on e.n=c.ev where c.obj=? and c.concept=? and e.live
                    and c.valid_from is null and c.valid_to is null limit 17""", (sid, other)).fetchall()
        if len(rows) > 16:
            raise Stop("budget")
        if len({r[1] for r in rows}) > 1 or any(r[2] != 1 for r in rows):
            raise Stop("conflict")
        if rows:
            _, dst, _, _ = rows[0]
            return dict(via="inverse", key=self.kb.label(dst), dst=dst, inverse=other,
                        events=[r[3] for r in rows])

    def neighbours(self, sid, f):
        # Learn from a small live neighbourhood. No experiment snapshots, hidden
        # labels, or global graph materialisation are needed for a single turn.
        graph = defaultdict(dict)
        sql = """select concept,obj from claim c join event e on c.ev=e.n where e.live
                 and c.thing=? and witness in ('card','wikidata')
                 and obj is not null and sign=1 and valid_from is null and valid_to is null limit 16"""
        features = self.db.execute(sql, (sid,)).fetchall()
        for feature, obj in dict.fromkeys(features):
            if feature == f or len(graph[sid]) >= 3:
                continue
            self.check()
            graph[sid][feature] = obj
            peers = self.db.execute("""select distinct thing from
                    (select c.thing from claim c join event e on c.ev=e.n where e.live
                    and obj=? and concept=? and sign=1 and witness in ('card','wikidata')
                    and valid_from is null and valid_to is null limit 48)""", (obj, feature))
            for peer, in peers:
                self.check()
                if peer == sid:
                    continue
                values = {v for k, v in self.db.execute(sql, (peer,)) if k == f}
                if len(values) == 1:
                    graph[peer][feature] = obj
                    graph[peer][f] = next(iter(values))
        if len(graph) < 4:
            return None
        slot = (sid, f)
        default, tasks = value.alternatives(graph, {}, {slot})
        # Unlike a benchmark, there is no existing answer. Check even the leader.
        if default[slot] and default[slot] != sid:
            tasks.append(value.Probe(sid, f, "", default[slot], 1.0))
        links = value.Links(self.db)
        # A hyperlink does not say which relation it denotes. Check competing
        # hypotheses too, even after finding the first reverse link.
        found = []
        for task in sorted(tasks, key=value.priority):
            obj = task.alternative
            peers = [s for s, facts in graph.items() if facts.get(f) == obj]
            if obj == sid or len(peers) < 2:
                continue
            if len(self.log) >= self.probes:
                raise Stop("budget")
            self.check()
            events = links(task)
            self.log.append(dict(alternative=obj, peers=peers[:3], events=events))
            if events:
                row = self.db.execute("select num,title from thing where sid=?", (obj,)).fetchone()
                if row:
                    found.append(dict(via="neighbours", key=row[1], dst=row[0], peers=peers[:3], events=events))
        if len(found) > 1:
            raise Stop("conflict", alternatives=[s["key"] for s in found])
        return found[0] if found else None

    def resolve(self, a, f, final):
        sid, title, start, count = self.article(a)
        claims = self.claims(sid, f)
        if any(sign < 0 for _, _, sign, _, _ in claims):
            raise Stop("denied", events=[eid for _, _, sign, _, eid in claims if sign < 0])
        step = self.memory.recall(self.kb, sid, f) if self.memory else None
        if step is None:
            step = self.graph_step(a, sid, f, claims)
        if self.verify:
            # Look for counter-evidence even if the first graph answer is confident.
            for other in (self.passages(a, sid, f, start, count), self.inverse(sid, f)):
                if step is None:
                    step = other
                elif other and (other["dst"] != step["dst"] or
                                (other["dst"] is None and other["key"] != step["key"])):
                    raise Stop("conflict", alternatives=[step["key"], other["key"]])
        elif step is None:
            step = self.passages(a, sid, f, start, count) or self.inverse(sid, f)
        if step is None and not self.verify and not claims and final and self.kb.school()[1].get(f) == "name":
            step = self.neighbours(sid, f)
        if step is None:
            raise Stop("unknown")
        if step["dst"] is None and self.kb.school()[1].get(f) in ("name", "place"):
            step["dst"] = self.identify(step["key"], a)
        dst = step["dst"]
        if dst == a or step["key"].casefold() == title.casefold():
            raise Stop("unknown")
        obj = self.article(dst)[0] if dst is not None else None
        for target, held, _, _, eid in claims:
            if (target and target != obj) or (not target and (held or "").casefold() != step["key"].casefold()):
                raise Stop("conflict", events=[eid])
        self.check()
        self.steps.append(dict(step, title=title, subject=sid, concept=f, object=obj))
        if not final and dst is None:
            raise Stop("unlinked")
        return dst

    def report(self, status, gap=None):
        return dict(status=status, steps=self.steps, gap=gap, passages=self.pages, probes=self.log)


def requested(kb, q, subject):
    concept, score = kb.asked(q, subject)
    other = max((x["v"] for x in kb._paths if x["concept"] != concept), default=0)
    return concept if score >= .74 and score - other >= .08 else None


class Investigator:
    memory = None
    def __init__(self, language, seconds=.5, probes=6):
        self.language, self.seconds, self.probes = language, seconds, probes
        self.asks_why = language.asks_why

    def receipt(self, kb, r):
        if r.get("research"):
            return r["research"]
        if r.get("source") and r.get("key"):
            return dict(source=r["source"], quote=(r.get("answer") or "")[:400])
        return None

    def continue_turn(self, kb, q, frame):
        if frame.subject is None or frame.level not in ("sure", "doubt"):
            return None
        f = self.language.continuation(q, frame.concept)
        if f and kb.school() and kb.graph() is not None:
            r = self.run(kb, q, frame.subject, [f])
            r["reading"] = "continuation"
            return r

    def review(self, kb, q, alone, best, probability, lead, original):
        r = original or {}
        if (r.get("level") == "sure" or r.get("chain") or r.get("clarify") or r.get("cannot")
                or not self.language.supported(q)):
            return original
        title = self.language.quoted_title(q)
        if (title and r.get("level") == "doubt" and not r.get("bond")
                and self.language.mentions(title, r.get("answer") or "")):
            return original  # a different article can explicitly name the whole work
        if best["kind"] == "concept" and self.language.asks_new_relation(q):
            return dict(clarify=True, key="", level="none")
        if probability < .6 or lead < .2:
            if not r.get("bond") and r.get("source") and self.language.asks_new_relation(q):
                return dict(clarify=True, key="", level="none")
            return original
        stop = r.get("stopped")
        if best["kind"] == "alone":
            a = alone.named
            if a is None or (r.get("nested") and not stop):
                return original
            name = getattr(alone, "name_info", None)
            if title and name and not any(self.language.mentions(title, s) for s in (name[0], kb.name(a))):
                return dict(clarify=True, key="", level="none")
            if name and not alone.unique and r.get("level") != "doubt":
                total = sum(n for _, n in name[1])
                if sum(n for t, n in name[1] if t == a) < .8 * total:
                    return dict(clarify=True, of=[kb.name(t) for t, _ in name[2][:3]], key="", level="none")
        else:
            a = best["things"][0]
        if a is None or not kb.school() or kb.graph() is None:
            return original
        outer = None
        if stop:
            if r.get("pr", 0) < .7 or stop["why"] not in ("missing bond", "unlinked value"):
                return original
            origin = (stop["trace"] or [stop])[0]["thing"]
            if origin != a:
                return original
            hops, outer = list(r["hops"]), r.get("remaining_outer")
        else:
            f = best.get("concept") or requested(kb, q, a)
            if not f:
                if (not r.get("bond") and r.get("source") and r["source"] != kb.name(a)
                        and self.language.asks_new_relation(q)):
                    return dict(clarify=True, key="", level="none", subject=kb.name(a))
                return original
            if r.get("level") == "doubt" and (r.get("bond") == f or not r.get("bond")):
                return original
            hops = [f]
        if outer:
            hops.append(None)
        if not 1 <= len(hops) <= 4:
            return original
        return self.run(kb, q, a, hops, outer, original)

    def run(self, kb, q, a, hops, outer=None, original=None, verify=False):
        search = Search(kb, self.language, self.seconds, self.probes,
                        None if verify else self.memory, verify)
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
                    f = self.language.outer_concept(q, outer) or requested(kb, outer, a)
                    if not f:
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
                if (reason == "unknown" and len(hops) == 1 and original
                        and original.get("level") == "doubt" and original.get("thing") == a
                        and original.get("bond") and original["bond"] != f
                        and original.get("key") and original["key"] != title):
                    gap["related"] = dict(concept=original["bond"], key=original["key"])
                return dict(thing=a, concept=f, dst=None, key="", level="none", confirmed=None,
                            research=search.report(reason, gap), **{"from": "research"})
            if not last:
                a = dst
        key = search.steps[-1]["key"]
        status = "hypothesis" if search.steps[-1]["via"] == "neighbours" else "supported"
        if status == "hypothesis":
            dst = None  # an untyped link cannot supply a referent to the next turn
        return dict(thing=a, concept=f, dst=dst, key=key, level="doubt", confirmed=None,
                    kind=kb.school()[1].get(f), research=search.report(status),
                    **{"from": "research"})
