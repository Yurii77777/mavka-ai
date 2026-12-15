"""Private, revisable knowledge from conversations. Only live world events can be evidence."""
import json
import os
import sqlite3
from collections import defaultdict, namedtuple
from pathlib import Path

import belief
import bonds
import typed
import provenance

VERSION = 5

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
    question text not null, answer text not null, path text not null,
    checked_plan integer not null default 0, binding text, unique(owner,path,question));
create table if not exists premise(
    inference integer references inference(id) on delete cascade,
    proof integer references proof(id), primary key(inference,proof));
create view if not exists conclusions as
    select i.*, i.checked_plan and exists(select 1 from premise where inference=i.id limit 1 offset 1)
        and not exists(select 1 from premise m join proof p on p.id=m.proof
        where m.inference=i.id and p.retired is not null) as active from inference i;
"""


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identity(user):
    # An authenticated caller chooses this identifier. A display name in a
    # sentence cannot become the identity of an independent witness.
    # JSON arrays preserve type and boundaries, even for ids containing quotes
    # or separators. Existing JSON string and integer owners stay unchanged.
    if type(user) not in (str, int) and not (type(user) is tuple and len(user) == 2
                                             and all(type(v) in (str, int) for v in user)):
        raise TypeError("invalid conversation owner")
    return encode(user)


Claim = namedtuple("Claim", "obj held sign witness event origin digest cell alternatives")


def live_claims(kb, sid, concept, limit=provenance.LIMIT):
    """The same bounded, current evidence for search, reassessment and calibration."""
    rows = kb.t.execute("""select c.obj,c.held,c.sign,c.witness,e.id,e.origin,hex(e.digest),c.stage
        from claim c join event e on e.n=c.ev where c.thing=? and c.concept=?
        and e.live and e.type='claim' and c.valid_from is null and c.valid_to is null
        order by c.ev limit ?""", (sid, concept, limit+1)).fetchall()
    if len(rows) > limit:
        return None  # never certify a truncated set
    graph = kb.graph()
    off = {r[0] for r in graph.execute("select name from stageoff")} if graph is not None else set()
    result = []
    for obj, held, sign, witness, eid, raw, digest, stage in rows:
        if stage in off:
            continue
        origin = json.loads(raw)
        cell = None
        alternatives = ()
        if origin.get("by") == "kb/bonds.py":
            # Until the next drawing the graph can still score a withdrawn
            # cell. Its old score must not be credited to the surviving source.
            row = kb.t.execute("""select hex(e.digest), e.origin, o.body from event e
                join other o on o.ev=e.n where e.id=? and e.live and e.type='field'""",
                (origin.get("at"),)).fetchone()
            if not row:
                return []
            parent, field = json.loads(row[1]), json.loads(row[2])
            if parent["source"] != origin["source"] or field["thing"] != sid:
                return []
            # A graph edge for a single-valued property may have taken
            # the first of several values. Order is not a vote for that value.
            kind = kb.concept_types().get(concept)
            if not kind:
                return []
            choices = {typed.held(v, kind) for v, _, _ in bonds.takes(field.get("values", ()), kind, True)
                       if ("thing" in v) == bool(obj)}
            if (obj or held) not in choices:
                return []
            if len(choices) > 1:
                alternatives = tuple(sorted(choices))
            cell = dict(event=origin["at"], digest=row[0], origin=parent,
                        card=field["card"], field=field["field"])
        result.append(Claim(obj, held, sign, witness, eid, origin, digest, cell, alternatives))
    return result


class Journal:
    def __init__(self, path, families=None):
        if str(path) != ":memory:":
            os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
        self.db = sqlite3.connect(path, timeout=2)
        self.db.row_factory = sqlite3.Row
        self.families = None if families is None else dict(families)
        self.owners, self.roots = {}, {}
        self._revision = None
        try:
            self.db.execute("pragma foreign_keys=on")
            app = self.db.execute("pragma application_id").fetchone()[0]
            if app != 0x4d564b41 and (app or self.db.execute("select 1 from sqlite_master").fetchone()):
                raise ValueError("not a Mavka conversation journal")
            version = self.db.execute("pragma user_version").fetchone()[0]
            if not 0 <= version <= VERSION:
                raise ValueError("unsupported conversation memory version")
            # Rechecking individual facts cannot verify how an old question was
            # parsed. Keep those paths as history until the reader sees the question again.
            migrate = ""
            columns = {r[1] for r in self.db.execute("pragma table_info(inference)")}
            if version and "checked_plan" not in columns:
                migrate = ("drop view if exists conclusions;\n"
                           "alter table inference add column checked_plan integer not null default 0;\n")
            elif 0 < version < VERSION:
                # Earlier readers could select a namesake because it had the missing edge.
                migrate = "update inference set checked_plan=0;\n"
            if version and "binding" not in columns:
                migrate += "alter table inference add column binding text;\n"
            self.db.executescript("begin immediate;\n" + migrate + SCHEMA +
                                  f"pragma application_id=0x4d564b41; pragma user_version={VERSION}; commit;")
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
        revision = encode([VERSION, files, self.families])
        if revision != self._revision:
            self.owners, self.roots = provenance.publishers(kb.t, kb.graph(), self.families)
            self._revision = revision
        return revision

    def lineages(self, claims):
        """Only declared sources or explicit aliases may participate."""
        reports, owners = [], {}
        for c in claims:
            source = c.origin["source"]
            if (source not in self.roots or c.witness in provenance.PRIVATE or not c.witness or
                    (self.families is None and self.owners.get(c.witness) != source)):
                continue
            owners[c.event] = source
            upstream = c.cell["origin"].get("derived_from") if c.cell else None
            reports.append((source, upstream))
        paths = provenance.ancestry(reports, self.roots)
        return {e: (self.roots[s], paths[s]) for e, s in owners.items() if s in paths}

    def origins(self, kb, step, claims=None):
        if step.get("via") not in ("graph", "claims"):
            return []
        if claims is None:
            claims = live_claims(kb, step["subject"], step["concept"])
        events = set(step.get("events", ()))
        if not claims or events - {c.event for c in claims}:
            return []
        records = []
        paths = self.lineages(claims)
        for c in claims:
            matches = c.obj == step["object"] if c.obj else c.held == step["key"].lower()
            if c.sign != 1 or not matches:
                return []
            if not c.alternatives and c.event in events and c.event in paths:
                root, lineage = paths[c.event]
                record = dict(event=c.event, digest=c.digest, origin=c.origin, witness=c.witness, root=root)
                if len(lineage) > 1:
                    record["lineage"] = sorted(lineage)
                if c.cell:
                    record["cell"] = c.cell
                records.append(record)
        if step["via"] == "claims" and len(provenance.votes(records)) < 2:
            return []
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

    def recall(self, kb, sid, concept, claims=None):
        row = self.current(sid, concept)
        if row:
            step = json.loads(row["payload"])
            if (step["subject"] == sid and step["concept"] == concept and step["origins"]
                    and self.journal.origins(kb, step, claims) == step["origins"]):
                return dict(step, recalled=True, proof=row["id"])

    def revalidate(self, kb, sid, concept, row):
        """Replay an existing derivation only while its entire support is unchanged."""
        step = json.loads(row["payload"])
        if step.get("via") != "claims" or kb.graph() is None or concept not in kb.concept_types():
            return None  # the current graph always decides graph-backed steps
        # A local numeric address or a name may now designate something else.
        src = kb.t.execute("select id,title from art where sid=?", (sid,)).fetchone()
        dst = kb.t.execute("select sid from art where id=?", (step["dst"],)).fetchone()
        if (not src or src[1] != step["title"] or not dst or dst[0] != step["object"]
                or kb.label(step["dst"]) != step["key"]):
            return None
        if kb.graph().execute("select 1 from edge where src=? and concept=? limit 1",
                              (src[0], concept)).fetchone():
            return None
        claims = live_claims(kb, sid, concept)
        if not claims or step["events"] != [c.event for c in claims]:
            return None  # include new agreement and disagreement in a fresh decision
        return self.recall(kb, sid, concept, claims)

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
        clean["roots"] = provenance.votes(sources)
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

    def remember(self, kb, question, report, binding=None):
        if report.get("status") != "supported":
            return
        steps = report["steps"]
        with self.db:
            ids = [self.save(kb, step) for step in steps]
            # An individual claim supports its own slot. It cannot establish
            # that the reader understood the question or inferred anything.
            if steps and all(a["object"] == b["subject"] for a, b in zip(steps, steps[1:])):
                inference = self.link(question, steps[-1]["key"], ids, binding)
                if inference is not None:
                    report["inference"] = inference

    def link(self, question, answer, ids, binding=None):
        # A replacement may turn a formerly valid path back on itself.
        # Rebuilding and the first reading require the same distinct proofs.
        if len(ids) < 2 or not all(ids) or len(set(ids)) != len(ids):
            return None
        path = encode(ids)
        self.db.execute("""insert into inference(owner,question,answer,path,checked_plan,binding) values(?,?,?,?,1,?)
            on conflict(owner,path,question) do update set checked_plan=1,binding=excluded.binding""",
            (self.owner, question, answer, path, binding))
        i = self.db.execute("select id from inference where owner=? and path=? and question=?",
                            (self.owner, path, question)).fetchone()[0]
        self.db.executemany("insert or ignore into premise values(?,?)", [(i, p) for p in ids])
        return i

    def active_paths(self):
        return {r["id"]: r for r in self.db.execute(
            "select id,question,path,binding from conclusions where owner=? and active", (self.owner,))}

    def plan(self, path):
        # Recover what was asked. Old answers may not participate in re-derivation.
        rows = [self.db.execute("select subject,concept from proof where owner=? and id=?",
                                (self.owner, pid)).fetchone() for pid in json.loads(path)]
        return rows[0]["subject"], [row["concept"] for row in rows]

    def measure(self, kb, domain, sid, concept):
        """Grade an imported family only against two *other* agreeing families."""
        self.db.execute("delete from comparison where owner=? and subject=? and concept=?",
                        (self.owner, sid, concept))
        votes = defaultdict(set)
        ids = []
        claims = live_claims(kb, sid, concept, limit=64) or ()
        paths = self.journal.lineages(claims)
        groups = defaultdict(set)
        for c in claims:
            if not c.alternatives and c.event in paths:
                root, lineage = paths[c.event]
                groups[root].update(lineage)
                if c.sign != 1:
                    return
                votes[root].add((c.obj, c.held if c.obj is None else None))
                ids.append(c.event)
        if len(votes) < 3 or any(len(v) != 1 for v in votes.values()):
            return
        for root, value in votes.items():
            others = set().union(*(votes[r] for r in provenance.controls(groups, root)))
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
            # A spelling on its own does not identify one of several namesakes.
            identified = step["object"] and row["object"]
            same = (row["object"] == step["object"] if identified else
                    row["proposed"].casefold() == step["key"].casefold())
            eligible = provenance.votes(step["origins"], {r for r, s in sources.items() if s["rate"] < .5})
            comparable = identified or (not step["object"] and (same or row["proposed"].isdigit()))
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
