"""Connect public conversation to the private proof journal on the Hub's worker."""
from copy import copy

from dialog_research import Investigator
from learning import Memory


def resolve_name(kb, text):
    # Full titles and complete aliases only. Never choose an arbitrary substring.
    titles = kb.t.execute("select num from thing where title=? limit 2", (text,)).fetchall()
    if len(titles) == 1:
        return titles[0][0]
    rows = kb.t.execute("select art,n from name where name=? order by n desc limit 513",
                        (text.lower(),)).fetchall()
    if (rows and len(rows) <= 512 and rows[0][1] >= 3
            and rows[0][1] >= .8 * sum(n for _, n in rows)):
        return rows[0][0]


def stable(kb, num):
    if num is not None:
        row = kb.t.execute("select sid from art where id=?", (num,)).fetchone()
        if row:
            return row[0]


class Critical(Investigator):
    def __init__(self, language, journal):
        super().__init__(language)
        self.journal = journal

    def bind(self, user):
        agent = copy(self)
        agent.memory = Memory(self.journal, user)
        return agent

    def close(self):
        self.journal.close()

    def commit(self, kb, question, answer):
        if answer and answer.get("research"):
            self.memory.remember(kb, question, answer["research"])

    def receipt(self, kb, r):
        if not r.get("research") and r.get("thing") is not None and r.get("bond"):
            sid = stable(kb, r["thing"])
            step = self.memory.recall(kb, sid, r["bond"])
            if step and step["key"] == r.get("key"):
                return dict(status="supported", steps=[step])
        return super().receipt(kb, r)

    def verify(self, kb, sid, f):
        # Bypass the overlay during a challenge. Do not query a question
        # containing the proposed answer, and never use a guessed neighbour.
        row = kb.t.execute("select id from art where sid=?", (sid,)).fetchone()
        if not row or kb.graph() is None or not kb.school():
            return dict(status="unavailable", steps=[])
        return self.run(kb, "", row[0], [f], verify=True)["research"]

    def check(self, kb, sid, f, oid=None):
        old = self.memory.current(sid, f)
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

    def refresh(self, kb, force=False):
        memory = self.memory
        db = memory.db
        revision = self.journal.revision(kb)
        current = db.execute("select revision from generation where owner=?", (memory.owner,)).fetchone()
        if not force and current and current[0] == revision:
            return None
        with db:
            db.execute("insert or replace into generation values(?,?)", (memory.owner, revision))
            slots = db.execute("""select subject,concept from proof where owner=? and retired is null
                union select subject,concept from observation where owner=? and subject is not null
                and withdrawn is null""", (memory.owner, memory.owner)).fetchall()
            before = memory.active_paths()
            for sid, f in slots:
                if f in self.language.DOMAIN:
                    memory.measure(kb, self.language.DOMAIN[f], sid, f)
            for sid, f in slots:
                self.check(kb, sid, f)
            retired = before.keys() - memory.active_paths().keys()
            rebuilt = sum(self.rebuild(kb, before[i]) for i in sorted(retired))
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
        self.memory.link(old["question"], step["key"], ids)
        return True

    def statement(self, kb, text, previous=None):
        retract = self.language.RETRACT.fullmatch(text.strip())
        if retract:
            return {"from": "review", "withdrawn": self.memory.withdraw(int(retract[1]))}
        if text.strip().casefold().rstrip(".!") == "перевір знання":
            return self.refresh(kb, force=True)
        citation = self.language.CITATION.fullmatch(text.strip())
        with self.memory.db:
            if citation:
                oid = (previous or {}).get("observation")
                row = self.memory.db.execute("""select subject,concept,domain from observation
                        where id=? and owner=? and withdrawn is null""", (oid, self.memory.owner)).fetchone()
                if not row:
                    return None
                sid, concept, domain = row
                self.memory.db.execute("insert into citation(observation,body) values(?,?)",
                                       (oid, citation[1]))
            else:
                claim = self.language.assertion(text)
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
