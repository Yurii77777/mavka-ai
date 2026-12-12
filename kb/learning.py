"""Private, revisable knowledge from conversations. Only live world events can be evidence."""
import json
import os
import sqlite3
from collections import defaultdict
from pathlib import Path

import belief


# A conclusion depends on every premise, never the reverse. Flatten paths to
# primitive proofs, so that withdrawal is transitive even across reused paths.
SCHEMA = """
create table if not exists generation(owner text primary key, revision text not null);
create table if not exists comparison(
    owner text not null, domain text not null, subject text not null, concept text not null,
    root text not null, correct integer not null, evidence text not null,
    primary key(owner,subject,concept,root));
create table if not exists observation(
    id integer primary key autoincrement, owner text not null, at text default current_timestamp,
    utterance text not null, basis text, domain text not null, subject text, concept text not null,
    proposed text not null, object text, exposed integer not null, withdrawn text);
create table if not exists citation(
    id integer primary key, observation integer references observation(id) on delete cascade,
    at text default current_timestamp, body text not null);
create index if not exists observed on observation(owner, subject, concept);
create table if not exists proof(
    id integer primary key autoincrement, owner text not null, at text default current_timestamp,
    subject text not null, concept text not null, payload text not null,
    retired text, reason text);
create unique index if not exists current_proof on proof(owner,subject,concept) where retired is null;
create table if not exists assessment(
    id integer primary key, observation integer references observation(id) on delete cascade,
    at text default current_timestamp, verdict text not null, proof integer references proof(id),
    detail text not null);
create index if not exists evaluations on assessment(observation,id);
create view if not exists latest as
    select o.*, a.verdict, a.proof, a.detail from observation o join assessment a
    on a.id=(select max(id) from assessment where observation=o.id);
create table if not exists inference(
    id integer primary key, owner text not null, at text default current_timestamp,
    question text not null, answer text not null, path text not null, unique(owner,path,question));
create table if not exists premise(
    inference integer references inference(id) on delete cascade,
    proof integer references proof(id), primary key(inference,proof));
create view if not exists conclusions as
    select i.*, not exists(select 1 from premise m join proof p on p.id=m.proof
        where m.inference=i.id and p.retired is not null) as active from inference i;
"""


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(user):
    # An authenticated caller chooses this identifier. A display name in a
    # sentence cannot become the identity of an independent witness.
    if type(user) not in (str, int):
        raise TypeError("persistent conversations need a string or integer user id")
    return encode(user)


class Journal:
    def __init__(self, path, families=None):
        if str(path) != ":memory:":
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.db = sqlite3.connect(path, timeout=2)
        self.db.row_factory = sqlite3.Row
        self.families = dict({"ukwiki": "ukwiki", "wikidata": "wikidata"} if families is None else families)
        self.roots = self.families.copy()
        self._revision = None
        try:
            self.db.execute("pragma foreign_keys=on")
            app = self.db.execute("pragma application_id").fetchone()[0]
            if app != 0x4d564b41 and (app or self.db.execute("select 1 from sqlite_master").fetchone()):
                raise ValueError("not a Mavka conversation journal")
            version = self.db.execute("pragma user_version").fetchone()[0]
            if version not in (0, 1):
                raise ValueError("unsupported conversation memory version")
            self.db.executescript("begin immediate;\n" + SCHEMA +
                                  "pragma application_id=0x4d564b41; pragma user_version=1; commit;")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def revision(self, kb):
        # A replaced store can reuse numeric article ids. Stable ids and the
        # event digests are checked again when rebuilding, even on restart.
        files = []
        for db in (kb.t, kb.graph()):
            if db is None:
                continue
            path = db.execute("pragma database_list").fetchone()[2]
            if path:
                stat = Path(path).stat()
                files.append((path, stat.st_ino, stat.st_size, stat.st_mtime_ns,
                              db.execute("pragma data_version").fetchone()[0]))
            else:
                files.append((id(db), db.total_changes))
        revision = encode([1, files, self.families])
        if revision != self._revision:
            self.roots = self.families.copy()
            graph = kb.graph()
            if graph is not None and graph.execute(
                    "select 1 from sqlite_master where type='table' and name='copies'").fetchone():
                # Merge known source families transitively. Extractor-only
                # correlations cannot identify a new independent publisher.
                for a, b in graph.execute(
                        "select a,b from copies where dep>=.95 and (ab>=.5 or ba>=.5)"):
                    if a in self.roots and b in self.roots:
                        first, other = sorted((self.roots[a], self.roots[b]))
                        self.roots = {s: first if r == other else r for s, r in self.roots.items()}
            self._revision = revision
        return revision

    def family(self, source, witness):
        reserved = {"teacher", "experience", "user", "mavka"}
        if source not in reserved and witness not in reserved:
            return self.roots.get(source)

    def origins(self, kb, step):
        # Never trust ids, claims about independence, or weights in user text.
        # The accepted import sources and their common roots are deployment data.
        if step.get("via") not in ("graph", "passage", "inverse"):
            return []
        records = []
        for eid in sorted(set(step.get("events", ()))):
            row = kb.t.execute("""select e.type,e.origin,hex(e.digest),c.witness,
                c.thing,c.concept,c.obj,c.held,c.sign,e.n
                from event e left join claim c on c.ev=e.n where e.id=? and e.live""", (eid,)).fetchone()
            if not row:
                return []
            kind, raw, digest, witness, sid, f, obj, held, sign, n = row
            origin = json.loads(raw)
            family = self.family(origin["source"], witness)
            if not family:
                continue
            if step["via"] == "passage":
                if kind != "text" or not kb.t.execute(
                        "select 1 from passage where id=? and ev=? and thing=? and ord=?",
                        (step["passage"] + 1, n, step["subject"], step["paragraph"] - 1)).fetchone():
                    return []
            elif kind != "claim" or not witness or sign != 1:
                return []
            elif step["via"] == "inverse":
                if (sid, f, obj) != (step["object"], step["inverse"], step["subject"]):
                    return []
            elif ((sid, f) != (step["subject"], step["concept"]) or
                  (obj != step["object"] if obj else held != step["key"].lower())):
                return []
            records.append(dict(event=eid, digest=digest, origin=origin, witness=witness, root=family))
        return records


class Memory:
    def __init__(self, journal, user):
        self.journal = journal
        self.db = journal.db
        self.owner = identity(user)

    def forget(self):
        with self.db:
            for table in ("observation", "inference", "proof", "comparison", "generation"):
                self.db.execute("delete from " + table + " where owner=?", (self.owner,))

    def current(self, sid, concept):
        return self.db.execute("""select id,payload from proof where owner=? and subject=?
            and concept=? and retired is null""", (self.owner, sid, concept)).fetchone()

    def recall(self, kb, sid, concept):
        row = self.current(sid, concept)
        if row:
            step = json.loads(row["payload"])
            if (step["subject"] == sid and step["concept"] == concept and step["origins"]
                    and self.journal.origins(kb, step) == step["origins"]):
                return dict(step, recalled=True, proof=row["id"])

    def retire(self, sid, concept, reason):
        self.db.execute("""update proof set retired=current_timestamp,reason=?
            where owner=? and subject=? and concept=? and retired is null""",
            (reason, self.owner, sid, concept))

    def save(self, kb, step):
        sid, f = step["subject"], step["concept"]
        sources = self.journal.origins(kb, step)
        if not sources:
            return None
        clean = {k: v for k, v in step.items() if k not in ("proof", "recalled", "origins", "roots")}
        clean["origins"] = sources
        clean["roots"] = sorted({s["root"] for s in sources})
        clean["events"] = [s["event"] for s in sources]
        if "witnesses" in clean:
            clean["witnesses"] = sorted({s["witness"] for s in sources})
        payload = encode(clean)
        existing = self.current(sid, f)
        if existing and existing["payload"] == payload:
            pid = existing["id"]
        else:
            self.retire(sid, f, "revised")
            pid = self.db.execute("insert into proof(owner,subject,concept,payload) values(?,?,?,?)",
                                  (self.owner, sid, f, payload)).lastrowid
        step.update(clean, proof=pid)
        return pid

    def remember(self, kb, question, report):
        if report.get("status") != "supported":
            return
        steps = report["steps"]
        with self.db:
            ids = [self.save(kb, step) for step in steps]
            if ids and all(ids):
                report["inference"] = self.link(question, steps[-1]["key"], ids)

    def link(self, question, answer, ids):
        path = encode(ids)
        self.db.execute("insert or ignore into inference(owner,question,answer,path) values(?,?,?,?)",
                        (self.owner, question, answer, path))
        i = self.db.execute("select id from inference where owner=? and path=? and question=?",
                            (self.owner, path, question)).fetchone()[0]
        self.db.executemany("insert or ignore into premise values(?,?)", [(i, p) for p in ids])
        return i

    def active_paths(self):
        return {r["id"]: r for r in self.db.execute(
            "select id,question,path from conclusions where owner=? and active", (self.owner,))}

    def plan(self, path):
        # Recover what was asked. Old answers may not participate in re-derivation.
        rows = [self.db.execute("select subject,concept from proof where owner=? and id=?",
                                (self.owner, pid)).fetchone() for pid in json.loads(path)]
        return rows[0]["subject"], [row["concept"] for row in rows]

    def measure(self, kb, domain, sid, concept):
        """Grade an imported family only against two *other* agreeing families."""
        self.db.execute("delete from comparison where owner=? and subject=? and concept=?",
                        (self.owner, sid, concept))
        rows = kb.t.execute("""select e.id,e.origin,c.witness,c.obj,c.held,c.sign from claim c
            join event e on e.n=c.ev where c.thing=? and c.concept=? and e.live
            and c.valid_from is null and c.valid_to is null limit 65""", (sid, concept)).fetchall()
        if len(rows) > 64:
            return
        votes = defaultdict(set)
        ids = []
        for eid, origin, witness, obj, held, sign in rows:
            root = self.journal.family(json.loads(origin)["source"], witness)
            if root:
                if sign != 1:
                    return
                votes[root].add((obj, held if obj is None else None))
                ids.append(eid)
        if len(votes) < 3 or any(len(v) != 1 for v in votes.values()):
            return
        for root, value in votes.items():
            others = set().union(*(v for r, v in votes.items() if r != root))
            if len(others) == 1:
                self.db.execute("insert into comparison values(?,?,?,?,?,?,?)",
                                (self.owner, domain, sid, concept, root, value == others, encode(sorted(ids))))

    def sources(self, domain, exclude):
        return {root: dict(right=n, checked=k, rate=belief.rate(n, k)) for root, n, k in
                self.db.execute("""select root,sum(correct),count(*) from comparison
                    where owner=? and domain=? and (subject,concept) != (?,?) group by root""",
                                (self.owner, domain, *exclude))}

    def trust(self, domain, exclude=None):
        # One first independently graded prediction per slot. No reward for
        # correcting a value after seeing the answer, or for repeating it.
        rows = self.db.execute("""select l.subject,l.concept,l.verdict from latest l
            join proof p on p.id=l.proof where l.owner=? and l.domain=? and p.retired is null
            and l.verdict in ('accepted','rejected','challenged') and l.basis is null
            and l.exposed=0 and l.withdrawn is null order by l.id""",
            (self.owner, domain))
        trials = {}
        for sid, f, state in rows:
            if (sid, f) != exclude:
                trials.setdefault((sid, f), state == "accepted")
        hits = sum(trials.values())
        return dict(domain=domain, right=hits, checked=len(trials), rate=belief.rate(hits, len(trials)))

    def observe(self, text, claim, sid, obj):
        exposed = self.current(sid, claim["concept"]) is not None
        return self.db.execute("""insert into observation(owner,utterance,basis,domain,subject,
            concept,proposed,object,exposed) values(?,?,?,?,?,?,?,?,?)""", (self.owner, text, claim.get("basis"),
            claim["domain"], sid, claim["concept"], claim["value"], obj, exposed)).lastrowid

    def assess(self, oid, step, status):
        row = self.db.execute("select * from observation where owner=? and id=?", (self.owner, oid)).fetchone()
        prior = self.trust(row["domain"], (row["subject"], row["concept"]))
        pid, verdict = None, "uncertain"
        sources = self.sources(row["domain"], (row["subject"], row["concept"]))
        if step and step.get("proof"):
            pid = step["proof"]
            if row["object"] and step["object"]:
                same = row["object"] == step["object"]
            else:
                same = row["proposed"].casefold() == step["key"].casefold()
            eligible = [r for r in step["roots"] if sources.get(r, {}).get("rate", .5) >= .5]
            comparable = same or (row["object"] and step["object"]) or row["proposed"].isdigit()
            if len(eligible) >= 2 and comparable:
                verdict = "accepted" if same else "rejected"
                if not same and prior["rate"] >= .75 and len(eligible) == 2:
                    verdict = "challenged"  # a strong track record warrants a third source
            elif not same:
                verdict = "disputed"
        detail = dict(status=status, prior=prior, sources=sources)
        latest = self.db.execute("""select verdict,proof,detail from assessment
            where observation=? order by id desc limit 1""", (oid,)).fetchone()
        assessment = (verdict, pid, encode(detail))
        if latest is None or tuple(latest) != assessment:
            self.db.execute("insert into assessment(observation,verdict,proof,detail) values(?,?,?,?)",
                            (oid, *assessment))
        return dict(id=oid, verdict=verdict, proposed=row["proposed"], concept=row["concept"],
                    trust=self.trust(row["domain"]), **detail)

    def withdraw(self, oid):
        with self.db:
            return bool(self.db.execute("""update observation set withdrawn=current_timestamp
                where id=? and owner=? and withdrawn is null""", (oid, self.owner)).rowcount)

    def inspect(self):
        def fetch(table, order="id"):
            return [dict(r) for r in self.db.execute("select * from " + table +
                                                     " where owner=? order by " + order, (self.owner,))]
        notes, proofs = fetch("latest"), fetch("proof")
        for row in notes:
            row["detail"] = json.loads(row["detail"])
            row["history"] = [dict(r) for r in self.db.execute(
                "select at,verdict,proof,detail from assessment where observation=? order by id", (row["id"],))]
            for entry in row["history"]:
                entry["detail"] = json.loads(entry["detail"])
            row["citations"] = [dict(r) for r in self.db.execute(
                "select at,body from citation where observation=? order by id", (row["id"],))]
        for row in proofs:
            row["payload"] = json.loads(row["payload"])
        domains = {r["domain"] for r in notes}
        return dict(observations=notes, proofs=proofs, conclusions=fetch("conclusions"),
                    comparisons=fetch("comparison", "subject,concept,root"),
                    trust={d: self.trust(d) for d in domains},
                    sources={d: self.sources(d, ("", "")) for d in domains})
