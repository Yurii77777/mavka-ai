"""Connect public conversation to the private proof journal on the Hub's worker."""
from copy import copy
import json

from dialog_research import Investigator, grounded, requested, resolve_name, resolve_title
from learning import Memory, encode


def stable(kb, num):
    if num is not None:
        row = kb.t.execute("select sid from art where id=?", (num,)).fetchone()
        if row:
            return row[0]


def binding(kb, title, cls, verbatim):
    subject, qualified = resolve_title(kb, title, cls, verbatim)
    return dict(subject=stable(kb, subject), title=title, cls=cls, verbatim=verbatim, qualified=qualified)


class Critical(Investigator):
    def __init__(self, language, journal, reader):
        super().__init__(language)
        self.language, self.journal, self.reader = language, journal, reader

    def bind(self, user):
        agent = copy(self)
        agent.memory = Memory(self.journal, user)
        agent.reviewed = None
        return agent

    def close(self):
        self.journal.close()

    def requested(self, kb, q, subject):
        from compose import constructions
        return requested(kb, q, subject) or self.language.complement(self.reader, q, kb.forms(q), constructions(kb))

    def commit(self, kb, question, answer, context=None):
        if answer.get("chain"):
            outer = (context or {}).get("outer")
            end = answer["chain"][-1]
            if (not grounded(kb, context, answer["chain"][0]["thing"]) or
                    (outer and self.requested(kb, outer, end["thing"]) != end["concept"])):
                return dict(status="unverified", steps=[])
        receipt = self.receipt(kb, answer)
        if receipt:
            ref = None
            steps = receipt.get("steps", ())
            if (receipt.get("status") == "supported" and len(steps) > 1
                    and context and context.get("complete") and context.get("title")):
                verbatim = stable(kb, context.get("named")) != steps[0]["subject"]
                ref = binding(kb, context["title"], context.get("cls"), verbatim)
                if ref["subject"] != steps[0]["subject"]:
                    return dict(status="unverified", steps=[])
            self.memory.remember(kb, question, receipt, encode(ref) if ref else None)
        return receipt

    def receipt(self, kb, r):
        # Only retain a proof for the same route and terminal value.
        # The session can use a conflict to qualify its answer or ask back.
        chain = r.get("chain") or [r]
        start = chain[0].get("thing")
        hops = [part.get("concept") or part.get("bond") for part in chain]
        if (not r.get("research") and r.get("key") and r.get("bond")
                and start is not None and all(hops) and kb.graph() is not None):
            checked = self.run(kb, "", start, hops)
            report = checked["research"]
            if report["status"] != "supported":
                return report
            if (checked["key"] == r["key"] and all(t.get("dst") == step["dst"]
                                                   for t, step in zip(chain, report["steps"], strict=True))):
                return report
        return super().receipt(kb, r)

    def verify(self, kb, sid, f):
        # Bypass the overlay during a challenge. Do not query a question
        # containing the proposed answer, and never use a guessed neighbour.
        row = kb.t.execute("select id from art where sid=?", (sid,)).fetchone()
        if not row or kb.graph() is None or f not in kb.concept_types():
            return dict(status="unavailable", steps=[])
        return self.run(kb, "", row[0], [f], verify=True)["research"]

    def check(self, kb, sid, f, oid=None, *, revalidate=False):
        old = self.memory.current(sid, f)
        step = self.memory.revalidate(kb, sid, f, old) if revalidate and old else None
        if step:
            report = dict(status="supported", steps=[step])
        else:
            report = self.verify(kb, sid, f)
            step = report["steps"][0] if report["status"] == "supported" else None
            if step and not self.memory.save(kb, step):
                step = None
                report = dict(status="unverified", steps=[])
            if not step:
                self.memory.retire(sid, f, report["status"])
        if oid is not None and (old and old["id"]) == (step and step["proof"]):
            return report, self.memory.assess(oid, step, report["status"])
        notes = self.memory.db.execute("""select id from observation where owner=?
            and subject=? and concept=? and withdrawn is null order by id""",
            (self.memory.owner, sid, f)).fetchall()
        decision = None
        for note in notes:
            result = self.memory.assess(note["id"], step, report["status"])
            if note["id"] == oid:
                decision = result
        return report, decision

    def before_turn(self, kb, text):
        # An explicit review runs in statement() and reports its own changes.
        # An earlier silent pass would consume the invalidations on restart.
        if text is not None and self.language.control(text)[0] == "check":
            return None
        return self.refresh(kb)

    def refresh(self, kb, force=False):
        memory = self.memory
        db = memory.db
        revision = self.journal.revision(kb)
        current = db.execute("select revision from generation where owner=?", (memory.owner,)).fetchone()
        # SQLite's data_version is comparable only on the same connection.
        # A withdrawal may still be in the WAL when a new session starts.
        if not force and current and self.reviewed == current[0] == revision:
            return None
        with db:
            db.execute("insert or replace into generation values(?,?)", (memory.owner, revision))
            slots = db.execute("""select subject,concept from proof where owner=? and retired is null
                union select subject,concept from observation where owner=? and subject is not null
                and withdrawn is null""", (memory.owner, memory.owner)).fetchall()
            before = memory.active_paths()
            # Old journals grouped unrelated concepts by a hand-written topic.
            db.execute("update observation set domain=concept where owner=? and domain!=concept",
                       (memory.owner,))
            for sid, f in slots:
                memory.measure(kb, f, sid, f)
            for sid, f in slots:
                self.check(kb, sid, f, revalidate=not force)
            retired = before.keys() - memory.active_paths().keys()
            rebuilt = 0
            for i, old in sorted(before.items()):
                # A new namesake can invalidate the reading of a question
                # even if every fact about the original subject still holds.
                ref = old["binding"] and json.loads(old["binding"])
                if ref and binding(kb, ref["title"], ref["cls"], ref["verbatim"]) != ref:
                    db.execute("update inference set checked_plan=0 where owner=? and id=?", (memory.owner, i))
                    retired.add(i)
                elif i in retired:
                    rebuilt += self.rebuild(kb, old)
        self.reviewed = revision
        return {"from": "review", "checked": len(slots), "invalidated": len(retired),
                "rebuilt": rebuilt}

    def rebuild(self, kb, old):
        sid, concepts = self.memory.plan(old["path"])
        ids = []
        for f in concepts:
            if sid is None:
                return False
            step = self.memory.recall(kb, sid, f)
            if not step:
                report = self.verify(kb, sid, f)
                if report["status"] != "supported":
                    return False
                step = report["steps"][0]
                if not self.memory.save(kb, step):
                    return False
            ids.append(step["proof"])
            sid = step["object"]
        return self.memory.link(old["question"], step["key"], ids, old["binding"]) is not None

    def statement(self, kb, text, previous=None):
        action, arg = self.language.control(text)
        if action == "withdraw":
            return {"from": "review", "withdrawn": self.memory.withdraw(arg)}
        if action == "check":
            return self.refresh(kb, force=True)
        citation = action == "cite"
        with self.memory.db:
            if citation:
                oid = (previous or {}).get("observation")
                row = self.memory.db.execute("""select subject,concept,domain from observation
                        where id=? and owner=? and withdrawn is null""", (oid, self.memory.owner)).fetchone()
                if not row:
                    return None
                sid, concept, domain = row
                self.memory.db.execute("insert into citation(observation,body) values(?,?)",
                                       (oid, arg))
            else:
                claim = self.language.assertion(self.reader, kb.concept_types(), text)
                if not claim:
                    return None
                concept, domain = claim["concept"], claim["domain"]
                sid = stable(kb, resolve_name(kb, claim["subject"]))
                obj = None if claim["value"].isdigit() else stable(kb, resolve_name(kb, claim["value"]))
                oid = self.memory.observe(text, claim, sid, obj)
            if sid is None:
                report = dict(status="ambiguous", steps=[])
                decision = self.memory.assess(oid, None, "ambiguous")
            else:
                self.memory.measure(kb, domain, sid, concept)
                report, decision = self.check(kb, sid, concept, oid)
            report["observation"] = oid
            step = report["steps"][0] if report["status"] == "supported" else None
            return {"from": "review", "assessment": decision, "research": report, "citation": bool(citation),
                    "level": "doubt" if step else "none", "key": step["key"] if step else "",
                    "confirmed": None}
