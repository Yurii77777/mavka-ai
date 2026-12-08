# world.py - a store of the world where one update changes every way of finding a record, or none. A PILOT (step 3 of
# docs/lang.md): it is proved on a closed subset; the model still reads the old store (kb/pour.py, kb/kb.py).
#
# The store of today is four books and a row of flat files, each committed apart: a crash between them leaves an event
# known and its indexes half made. Here everything that can change is ONE SQLite database, and a batch of typed
# events (kb/typed.py) is ONE transaction.
#
#   a record     one saying of one source: an event. It has an address for ever (its id), its origin (source, document,
#                revision, place, tool), and it OWNS every row it brought: a thing, a claim, the passages of a text, the
#                names and the links it counted, the words of the search. Withdrawn or replaced, its rows go - and only
#                its rows: the same fact said by another witness stays.
#   three ways   by the exact key   thing(sid), alias(name), claim(thing, concept)
#   to find it   by the links       claim(obj), link(src), link(dst): followed in both directions
#                by the content     the search of words over the passages (FTS5, keyed by the passage); the vectors of
#                                   passages are not here yet (step 4)
#   one update   begin immediate; every event of the batch; the check that nothing points at what is not there; commit.
#                A refused event, a dangling pointer or a crash leaves the store as it was before the batch.
#   validity     a claim has valid_from and valid_to; both are unknown (null) until a source says them (step 5).
# What is believed (the edge of kb/graph.py: witnesses weighed) is a conclusion drawn from these records; it is not
# here yet.
#
# usage: python3 -I kb/world.py                                    the self-test
#        python3 -I kb/world.py subset EVENTS_DIR N OUT.jsonl [SIDS]   a closed subset: the first N things (and those named in the file SIDS) with all that is said of them
#        python3 -I kb/world.py pilot OUT.jsonl DIR                the proofs and the measures of step 3
#        python3 -I kb/world.py build EVENTS_DIR STORE.sqlite      every event of the directory into one store (it goes on where it was stopped)
#        python3 -I kb/world.py today STORE.sqlite [f]             a store built before: the numbers of things and the search of today's shape, in place
#        python3 -I kb/world.py rest JOURNAL.sqlite EVENTS_ROOT STORE.sqlite   the events poured after the encyclopedia, in the order of the journal
import sys, os, json, sqlite3, time, random, subprocess, collections, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typed
from common import stems
SCHEMA = """
create table event(n integer primary key, id text unique not null, op text, target integer, digest blob, origin text, type text, live integer, batch integer, thing text);      -- thing: the thing its record speaks of, kept when the rows of the event are gone
create table thing(sid text primary key, title text, label text, ev integer not null, num integer, p0 integer default 0, np integer default 0) without rowid;      -- num: the number of a thing, given once in the order the things came; the flat files of the model are laid by it; p0, np: its first passage in the whole store and how many it has, kept as its text comes and goes
create table concept(name text primary key, kind text, many integer, changes integer, ev integer not null) without rowid;
create table witness(name text primary key, body text, ev integer not null) without rowid;
create table claim(ev integer primary key, thing text, concept text, obj text, held text, value text, key text, said text, sign integer, witness text, stage text, way text, p real, valid_from text, valid_to text);
create table passage(id integer primary key, ev integer not null, thing text, ord integer, body blob, sorts text);      -- body: the sentences as JSON, packed (zlib): the texts are most of a store
create table proof(claim integer, thing text, ord integer);
create table alias(ev integer, thing text, name text, n integer, key text);      -- key: the name in the keys of the language (lang/): all its forms are one name
create table link(ev integer, src text, dst text, n integer);
create table other(ev integer primary key, type text, body text);
create table seq(passage integer); insert into seq values (0);
create table batch(n integer primary key, files text, events integer, at text, first integer, tokens integer, passages integer, state integer);      -- a pour of the loader (kb/pour.py): its files, its first event, how long the files of the texts were before it; state 0 - the events are here and the books of the model are not written, 1 - written, 2 - finished
      -- the number of the last passage ever given: a number is not given twice, though the passage is gone (the flat files of the model keep its place)
create table form(surface text, use text, target text, gender text, number text, eid integer); create index form_e on form(eid);
create table refer(ev integer primary key, thing text, kinds text, gender text, number text); create index refer_t on refer(thing);
create table construction(eid integer primary key, lang text, words text, emit text, kinds text, cls text);
create view referent as select thing.num art, refer.kinds kinds, refer.gender gender, refer.number number, refer.ev eid from refer join thing on thing.sid = refer.thing;      -- the records of the language the model reads at every question, in the columns it reads them by; the whole record stays in `other`
create index claim_s on claim(thing, concept); create index claim_h on claim(concept, held) where valid_from is not null or valid_to is not null; create index claim_o on claim(obj) where obj is not null;
create unique index passage_a on passage(thing, ord); create index passage_e on passage(ev);
create index proof_c on proof(claim); create index proof_p on proof(thing, ord);
create index alias_n on alias(name); create index alias_e on alias(ev); create index alias_t on alias(thing); create index alias_k on alias(key) where key is not null;
create index link_s on link(src); create index link_d on link(dst); create index link_e on link(ev);
create unique index thing_n on thing(num); create index thing_t on thing(title);
create view art as select num id, sid, title, label, p0, np from thing; create view name as select alias.name name, thing.num art, sum(alias.n) n from alias join thing on thing.sid = alias.thing group by alias.name, thing.num; create view sname as select alias.key key, thing.num art, sum(alias.n) n from alias join thing on thing.sid = alias.thing where alias.key is not null group by alias.key, thing.num;      -- a thing as the readers of the model ask for it: by its number, under the names they know
create virtual table f using fts5(title, body, content='', contentless_delete=1, tokenize="unicode61 remove_diacritics 0");      -- a passage is found by the words of its thing's title too; its rowid is the number of the passage in the whole store, from 1
"""
class Refused(Exception): pass
class World:
    def __init__(s, path, write=False):
        new = not os.path.exists(path); s.c = sqlite3.connect(path if write else f"file:{path}?mode=ro", uri=not write, isolation_level=None); s.crash = None
        if write:
            s.c.execute("pragma journal_mode=wal"); s.c.execute("pragma synchronous=full")
            if new: s.c.executescript("pragma page_size=8192;" + SCHEMA)
    # ---- one batch, one transaction
    def apply(s, events, pour=None):                 # pour: (files, how many events, tokens, passages) of the loader - written down with the events, in the same transaction                            # -> {"taken": how many were new, "known": how many were known already}; Refused: nothing of the batch is kept
        c = s.c; c.execute("begin immediate")
        try:
            batch = (c.execute("select max(batch) from event").fetchone()[0] or 0) + 1; taken = known = 0; things = set(); texts = set(); s.said = set(); s.kept = {}; s.na = None; first = None
            for e in events:
                why = typed.check(e)
                if why: raise Refused(f"{e.get('id') if isinstance(e, dict) else None}: {why}")
                d = typed.digest(e); old = c.execute("select digest from event where id = ?", (e["id"],)).fetchone()
                if old:
                    if bytes(old[0]) == d: known += 1; continue                # the same event again: a retry
                    raise Refused(f"{e['id']}: the id is taken by another event")
                target = None
                if e["op"] != "assert":
                    t = c.execute("select n, type, live from event where id = ?", (e["target"],)).fetchone()
                    if not t or not t[2]: raise Refused(f"{e['id']}: the target «{e['target']}» is not a live event")
                    if "record" in e and e["record"]["type"] != t[1]: raise Refused(f"{e['id']}: a record «{t[1]}» is replaced by a record of its own type")
                    target = t[0]; s.drop(target, things, texts); c.execute("update event set live = 0 where n = ?", (target,))
                r = e.get("record"); n = c.execute("insert into event(id, op, target, digest, origin, type, live, batch, thing) values (?,?,?,?,?,?,?,?,?)", (e["id"], e["op"], target, d, json.dumps(e["origin"], ensure_ascii=False, sort_keys=True), r["type"] if r else None, int(r is not None), batch, r.get("thing") if r else None)).lastrowid; first = first or n
                if r: s.put(n, r, things, texts)
                taken += 1
            s.whole(things, texts)                   # nothing points at what is not there
            if pour and taken: c.execute("insert into batch values (?,?,?,datetime('now'),?,?,?,0)", (batch, pour[0], pour[1], first - 1, pour[2], pour[3]))
            if s.crash == "before commit": os._exit(9)
            c.execute("commit")
            if s.crash == "after commit": os._exit(9)
            return {"taken": taken, "known": known}
        except BaseException:
            if c.in_transaction: c.execute("rollback")
            raise
    def put(s, n, r, things, texts):                 # the rows an event brings; every one is owned by it
        c = s.c; t = r["type"]
        if t == "thing":
            if c.execute("select 1 from thing where sid = ?", (r["thing"],)).fetchone(): raise Refused(f"the thing «{r['thing']}» is there already")
            was = s.kept.pop(r["thing"], None); num = was[0] if was else (c.execute("select max(num) from thing").fetchone()[0] or -1) + 1 if s.na is None else s.na      # a thing under a new title keeps its number
            if not was: s.na = num + 1
            c.execute("insert into thing values (?,?,?,?,?,?,?)", (r["thing"], r["title"], r.get("label", r["title"]), n, num) + s.span(r["thing"]))
            if not was or stems(was[1]) != stems(r["title"]): s.retitle(r["thing"], r["title"])
        elif t == "concept":
            if c.execute("select 1 from concept where name = ?", (r["concept"],)).fetchone(): raise Refused(f"the concept «{r['concept']}» is known already")
            c.execute("insert into concept values (?,?,?,?,?)", (r["concept"], r["kind"], int(bool(r.get("many"))), int(bool(r.get("changes"))), n))
        elif t == "witness":
            if c.execute("select 1 from witness where name = ?", (r["witness"],)).fetchone(): raise Refused(f"the witness «{r['witness']}» is known already")
            c.execute("insert into witness values (?,?,?)", (r["witness"], json.dumps(r, ensure_ascii=False, sort_keys=True), n))
        elif t == "claim":
            v = r["value"]; obj = v.get("thing"); k = c.execute("select kind from concept where name = ?", (r["concept"],)).fetchone()
            if r["concept"] != typed.IS and not k: raise Refused(f"there is no concept «{r['concept']}»")
            held = (v.get("text") if r["concept"] == typed.IS else typed.held(v, k[0]))
            if held is None: raise Refused(f"the concept «{r['concept']}» does not take such a value")
            c.execute("insert into claim values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (n, r["thing"], r["concept"], obj, held, json.dumps(v, ensure_ascii=False, sort_keys=True), r["key"], r.get("said"), r.get("sign", 1), r["witness"], r["stage"], r.get("way"), r.get("p"), (r.get("valid") or {}).get("from"), (r.get("valid") or {}).get("to")))
            c.executemany("insert into proof values (?,?,?)", [(n, x["thing"], x["passage"]) for x in r.get("evidence", ())])
            s.said.add(r["concept"]); things.add(r["thing"]); things.add(obj) if obj else None; texts.update((x["thing"], x["passage"]) for x in r.get("evidence", ()))
        elif t == "text":
            if c.execute("select 1 from passage where thing = ? limit 1", (r["thing"],)).fetchone(): raise Refused(f"the thing «{r['thing']}» has a text: replace it")
            ts = c.execute("select title from thing where sid = ?", (r["thing"],)).fetchone(); ts = " ".join(stems(ts[0])) if ts else ""      # the thing may come later in the batch: its passages are put under its title then (retitle)
            p0 = c.execute("select passage from seq").fetchone()[0]; c.execute("update seq set passage = ?", (p0 + len(r["passages"]),))
            for i, (p, so) in enumerate(zip(r["passages"], r["sorts"])):
                pid = p0 + 1 + i; c.execute("insert into passage(id, ev, thing, ord, body, sorts) values (?,?,?,?,?,?)", (pid, n, r["thing"], i, zlib.compress(json.dumps(p, ensure_ascii=False).encode("utf-8"), 1), "\n".join(so)))
                c.execute("insert into f(rowid, title, body) values (?,?,?)", (pid, ts, " ".join(stems(" ".join(p)))))      # the keys of the search are the language's (lang/): the legacy keys, as the store of today
            c.execute("update thing set p0 = ?, np = ? where sid = ?", s.span(r["thing"]) + (r["thing"],)); things.add(r["thing"])
        elif t == "names": c.executemany("insert into alias values (?,?,?,?,?)", [(n, r["thing"], k, v, " ".join(stems(k)) or None) for k, v in r["names"].items()]); things.add(r["thing"])
        elif t == "links": c.executemany("insert into link values (?,?,?,?)", [(n, r["thing"], k, v) for k, v in r["to"].items()]); things.add(r["thing"]); things.update(r["to"])
        else: c.execute("insert into other values (?,?,?)", (n, t, json.dumps(r, ensure_ascii=False, sort_keys=True))); s.read(n, t, r); things.add(r["thing"]) if t == "referent" else None      # kept and owned; not indexed in the pilot
    def span(s, sid): lo, k = s.c.execute("select min(id), count(*) from passage where thing = ?", (sid,)).fetchone(); return (lo - 1 if k else 0, k)      # the first passage of a thing in the whole store, and how many it has
    def read(s, n, t, r):                            # a form, a referent, a construction: in the columns the model reads
        c = s.c; j = lambda x, k, by: by.join(x.get("agree", {}).get(k, ()))
        if t == "form": c.executemany("insert into form values (?,?,?,?,?,?)", [(r["surface"], x["use"], x["target"], j(x, "gender", ""), j(x, "number", ","), n) for x in r["readings"]])
        elif t == "referent": c.execute("insert into refer values (?,?,?,?,?)", (n, r["thing"], ",".join(r.get("kinds", ())), j(r, "gender", ""), j(r, "number", ",")))
        elif t == "construction": c.execute("insert into construction values (?,?,?,?,?,?)", (n, r["lang"], " ".join(r["match"]), json.dumps(r["emit"], ensure_ascii=False), ",".join(r.get("is", ())), r.get("class")))
    def retitle(s, sid, title):                      # the passages of a thing are found by the words of its title: under these words now
        c = s.c; ts = " ".join(stems(title))
        for pid, body in c.execute("select id, body from passage where thing = ?", (sid,)).fetchall():
            c.execute("delete from f where rowid = ?", (pid,)); c.execute("insert into f(rowid, title, body) values (?,?,?)", (pid, ts, " ".join(stems(" ".join(json.loads(zlib.decompress(body)))))))
    def drop(s, n, things, texts):                   # every row an event owns goes, in every index
        c = s.c; t = c.execute("select type from event where n = ?", (n,)).fetchone()[0]
        if t == "thing": sid, num, title = c.execute("select sid, num, title from thing where ev = ?", (n,)).fetchone(); s.kept[sid] = (num, title); c.execute("delete from thing where ev = ?", (n,)); things.add(sid)
        elif t == "concept": s.said.add(c.execute("select name from concept where ev = ?", (n,)).fetchone()[0]); c.execute("delete from concept where ev = ?", (n,))
        elif t == "witness": c.execute("delete from witness where ev = ?", (n,))
        elif t == "claim": c.execute("delete from claim where ev = ?", (n,)); c.execute("delete from proof where claim = ?", (n,))
        elif t == "text":
            had = c.execute("select id, thing, ord from passage where ev = ?", (n,)).fetchall()
            for pid, th, o in had: c.execute("delete from f where rowid = ?", (pid,)); texts.add((th, o))
            c.execute("delete from passage where ev = ?", (n,))
            for th in {th for _, th, _ in had}: c.execute("update thing set p0 = ?, np = ? where sid = ?", s.span(th) + (th,))
        elif t == "names": c.execute("delete from alias where ev = ?", (n,))
        elif t == "links": c.execute("delete from link where ev = ?", (n,))
        else:
            c.execute("delete from other where ev = ?", (n,))
            if t in ("form", "referent", "construction"): c.execute({"form": "delete from form where eid = ?", "referent": "delete from refer where ev = ?", "construction": "delete from construction where eid = ?"}[t], (n,))
    def whole(s, things, texts):                     # of what the batch touched: does anything point at a thing or a passage that is not there?
        c = s.c
        for sid in things:
            if c.execute("select 1 from thing where sid = ?", (sid,)).fetchone(): continue
            for what, sql in (("a claim on it", "select 1 from claim where thing = ? limit 1"), ("a claim with it as the value", "select 1 from claim where obj = ? limit 1"), ("a text of it", "select 1 from passage where thing = ? limit 1"),
                              ("names of it", "select 1 from alias where thing = ? limit 1"), ("links from it", "select 1 from link where src = ? limit 1"), ("links to it", "select 1 from link where dst = ? limit 1")):
                if c.execute(sql, (sid,)).fetchone(): raise Refused(f"there is no thing «{sid}», and there is {what}")
        for th, o in texts:
            if c.execute("select 1 from proof where thing = ? and ord = ? limit 1", (th, o)).fetchone() and not c.execute("select 1 from passage where thing = ? and ord = ?", (th, o)).fetchone(): raise Refused(f"a claim stands on the passage {o} of «{th}», and it is not there")
        for k in s.said - {typed.IS}:                 # the concepts the batch said claims of, or took back
            if not c.execute("select 1 from concept where name = ?", (k,)).fetchone() and c.execute("select 1 from claim where concept = ? limit 1", (k,)).fetchone(): raise Refused(f"claims are said of the concept «{k}», and it is not there")
    # ---- the three ways to a record, and where it is from
    def by_name(s, name): return s.c.execute("select thing, sum(n) from alias where name = ? group by thing order by 2 desc", (name,)).fetchall()
    def claims(s, thing, concept=None): return s.c.execute("select ev, concept, value, witness, sign from claim where thing = ?" + (" and concept = ?" if concept else ""), (thing, concept) if concept else (thing,)).fetchall()
    def at(s, thing, concept, date):                 # what a thing has at a date -> [(the claim, its value, "yes" | "part" | "unknown")]: a claim that says no period is given apart, never as an answer of that date
        out = []
        for ev, value, f, t in s.c.execute("select ev, value, valid_from, valid_to from claim where thing = ? and concept = ? and sign = 1 order by ev", (thing, concept)):
            v = typed.covers({k: x for k, x in (("from", f), ("to", t)) if x} or None, date)
            if v != "no": out.append((ev, json.loads(value), v))
        return out
    def who(s, value, concept, date):                # the question turned round: which things had this value at a date -> [(the claim, the thing, "yes" | "part")]. The value: a thing, or the words as the store keeps them
        out = []
        for ev, thing, f, t in s.c.execute("select ev, thing, valid_from, valid_to from claim where concept = ? and (obj = ? or held = ?) and sign = 1 order by ev", (concept, value, value)):
            v = typed.covers({k: x for k, x in (("from", f), ("to", t)) if x} or None, date)
            if v in ("yes", "part"): out.append((ev, thing, v))
        return out
    # ---- what the loader (kb/pour.py) asks of the events
    def known(s, id): r = s.c.execute("select n, type, live, digest from event where id = ?", (id,)).fetchone(); return r and (r[0], r[1], bool(r[2]), bytes(r[3]))      # an event by its name -> (its number, its type, is it alive, its digest)
    def subject(s, n): return s.c.execute("select type, thing from event where n = ?", (n,)).fetchone()      # an event by its number -> (its type, the thing it speaks of)
    def about(s, sid, only=None):                    # the names of the events that are alive and speak of a thing, its own event apart (only: of one type)
        q = {"claim": "select ev from claim where thing = ?", "text": "select distinct ev from passage where thing = ?", "names": "select distinct ev from alias where thing = ?", "links": "select distinct ev from link where src = ?", "referent": "select ev from refer where thing = ?"}
        return [i for t, x in q.items() if only in (None, t) for i, in s.c.execute(f"select id from event where n in ({x}) order by n", (sid,))]
    def staged(s, stage):                            # the events of a stage that are alive -> [(number, name)]
        return s.c.execute("select n, id from event where live and (n in (select ev from claim where stage = ?1) or n in (select ev from other where type in ('lesson', 'dialog', 'composition') and json_extract(body, '$.stage') = ?1)) order by n", (stage,)).fetchall()
    def pointing(s, thing): return s.c.execute("select ev, thing, concept from claim where obj = ?", (thing,)).fetchall()
    def search(s, words, k=8): return s.c.execute("select passage.thing, passage.ord from f join passage on passage.id = f.rowid where f match ? order by rank limit ?", (" ".join(stems(words)), k)).fetchall()
    def find(s, q, n=40): return [(r[0] - 1, -r[1]) for r in s.c.execute("select rowid, bm25(f, 4.0, 1.0) from f where f match ? order by 2 limit ?", (q, n))]      # the search of the model (kb/kb.py search): the number of a passage in the whole store and its weight
    def art(s, num): return s.c.execute("select sid, title, label, p0, np from thing where num = ?", (num,)).fetchone()      # a thing by its number: its name, title, label, its first passage and how many it has
    def passage(s, thing, ord): r = s.c.execute("select body from passage where thing = ? and ord = ?", (thing, ord)).fetchone(); return r and json.loads(zlib.decompress(r[0]))      # the sentences of a passage
    def origin(s, ev): r = s.c.execute("select id, origin from event where n = ?", (ev,)).fetchone(); return r and (r[0], json.loads(r[1]))
    def dangling(s):                                 # the whole store: every pointer that leads nowhere (the check of a test; a batch checks only what it touched)
        q = ("select 'claim', ev from claim where thing not in (select sid from thing)", "select 'value', ev from claim where obj is not null and obj not in (select sid from thing)", "select 'passage', ev from passage where thing not in (select sid from thing)",
             "select 'alias', ev from alias where thing not in (select sid from thing)", "select 'link', ev from link where src not in (select sid from thing) or dst not in (select sid from thing)",
             "select 'proof', claim from proof where not exists (select 1 from passage where passage.thing = proof.thing and passage.ord = proof.ord)", "select 'proof of no claim', claim from proof where claim not in (select ev from claim)",
             "select 'search', rowid from f where rowid not in (select id from passage)" if False else "select 'row of a dead event', claim.ev from claim join event on event.n = claim.ev where event.live = 0")
        return [r for x in q for r in s.c.execute(x + " limit 5")]
    def logical(s):                                  # all that the store says, with no number of its own in it: two stores that say the same give the same lines
        c = s.c; out = []
        out += [("thing",) + r for r in c.execute("select sid, title, label from thing order by 1")]
        out += [("concept",) + r for r in c.execute("select name, kind, many, changes from concept order by 1")] + [("witness",) + r for r in c.execute("select name, body from witness order by 1")]
        out += [("claim",) + r for r in c.execute("select thing, concept, value, key, said, sign, witness, stage, way, p, obj, held, valid_from, valid_to, (select group_concat(thing || '#' || ord, ' ') from (select thing, ord from proof where claim = claim.ev order by 1, 2)) from claim order by 1, 2, 3, 7, 8, 4, 5, 6, 9, 10")]
        out += [("passage", a, b, zlib.decompress(x).decode("utf-8"), y) for a, b, x, y in c.execute("select thing, ord, body, sorts from passage order by 1, 2")]
        out += [("alias",) + r for r in c.execute("select name, thing, sum(n) from alias group by 1, 2 order by 1, 2")] + [("link",) + r for r in c.execute("select src, dst, sum(n) from link group by 1, 2 order by 1, 2")]
        out += [("other",) + r for r in c.execute("select type, body from other order by 1, 2")]
        return out
    def found(s, words):                             # what the search finds for each word, as (thing, passage): the index of words must agree with the passages
        return [(w, sorted(s.c.execute("select passage.thing, passage.ord from f join passage on passage.id = f.rowid where f match ?", (w,)).fetchall())) for w in words]
def read(path):
    for l in open(path, encoding="utf-8"):
        if l.strip(): yield json.loads(l)
def batches(E, k=2000):
    for i in range(0, len(E), k): yield E[i:i + k]
def subset(d, N, out, also=()):                      # a closed subset: the first N things that have a text and the things named in `also`, all that is said of them, and the things that is said with (as bare things)
    S = set(); keep = []; t0 = time.time(); bare = {}; also = set(also)
    for f in sorted(x for x in os.listdir(d) if x.startswith("text-")):
        first = f == "text-0.jsonl"
        for l in open(os.path.join(d, f), encoding="utf-8"):
            i = l.find('"thing": "', 0, 600) + 10; sid = l[i:l.index('"', i)]
            if sid in also or sid in S or (first and len(S) < N): S.add(sid); keep.append(json.loads(l))
    passages = {e["record"]["thing"]: len(e["record"]["passages"]) for e in keep if e["record"]["type"] == "text"}; outside = set(); lost = collections.Counter(); more = []
    for f in ("claims.jsonl", "read.jsonl", "links.jsonl"):
        for l in open(os.path.join(d, f), encoding="utf-8"):
            if '"thing": "' in l[:400]:               # a line of another thing is not read further
                i = l.index('"thing": "', 0, 400) + 10; sid = l[i:l.index('"', i)]
                if sid not in S: continue
            e = json.loads(l); r = e.get("record") or {}; t = r.get("type")
            if t in ("concept", "witness"): more.append(e); continue
            if r.get("thing") not in S: continue
            if t == "claim":
                if any(x["thing"] not in passages or x["passage"] >= passages[x["thing"]] for x in r.get("evidence", ())): lost["a claim that stands on a text outside the subset"] += 1; continue
                if "thing" in r["value"] and r["value"]["thing"] not in S: outside.add(r["value"]["thing"])
            if t == "links": r["to"] = {k: v for k, v in r["to"].items() if k in S}; lost["links that lead outside the subset, cut"] += 1
            if t == "links" and not r["to"]: continue
            more.append(e)
    for f in sorted(x for x in os.listdir(d) if x.startswith("text-")):      # the things outside that a claim leads to come in as bare things: a name and no more
        for l in open(os.path.join(d, f), encoding="utf-8"):
            if '"type": "thing"' in l[:400]:
                e = json.loads(l)
                if e["record"]["thing"] in outside: bare[e["record"]["thing"]] = e
    more = [e for e in more if not (e["record"]["type"] == "claim" and "thing" in e["record"]["value"] and e["record"]["value"]["thing"] not in S and e["record"]["value"]["thing"] not in bare)]
    order = {"concept": 0, "witness": 0}; E = sorted([e for e in more if e["record"]["type"] in order], key=lambda e: e["id"]) + keep + list(bare.values()) + [e for e in more if e["record"]["type"] not in order]
    with open(out, "w", encoding="utf-8") as o:
        for e in E: o.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"{out}: {len(E)} events: " + ", ".join(f"{k} {v}" for k, v in collections.Counter(e['record']['type'] for e in E).items()) + f"; {len(S)} things with all said of them, {len(bare)} bare things; {dict(lost)}; {time.time() - t0:.0f} s")
def build(d, out):                                   # every event of a directory into one store, batch by batch. Stopped and started again, it goes on: an event known already is passed by
    W = World(out, write=True); t0 = time.time(); n = known = 0; files = ["claims.head"] + sorted(x for x in os.listdir(d) if x.startswith("text-")) + ["links.jsonl", "claims.jsonl", "read.jsonl"]
    for f in files:
        b = []; head = f == "claims.head"       # the concepts and the witnesses stand at the head of claims.jsonl and are needed first
        for l in open(os.path.join(d, "claims.jsonl" if head else f), encoding="utf-8"):
            if head and '"type": "claim"' in l[:600]: break
            b.append(json.loads(l))
            if len(b) == 5000: r = W.apply(b); n += r["taken"]; known += r["known"]; b = []
        if b: r = W.apply(b); n += r["taken"]; known += r["known"]
        print(f"  {f}: {n} events taken, {known} known already, {time.time() - t0:.0f} s, the store {os.path.getsize(out) / 1e9:.2f} GB", flush=True)
    W.c.execute("pragma wal_checkpoint(truncate)"); k = {t: W.c.execute(f"select count(*) from {t}").fetchone()[0] for t in ("event", "thing", "claim", "passage", "alias", "link")}
    print(f"{out}: {k}; {os.path.getsize(out) / 1e9:.2f} GB; {time.time() - t0:.0f} s; pointers that lead nowhere: {len(W.dangling())}")
def rest(journal, root, out):                        # the events the store of today took after the encyclopedia (lessons, forms, referents, dialogs, constructions, compositions), in the order its journal wrote them down
    W = World(out, write=True); t0 = time.time(); where = {f: os.path.join(r, f) for r, _, fs in os.walk(root) for f in fs}; n = known = 0
    for (files,) in sqlite3.connect("file:" + journal + "?mode=ro", uri=True).execute("select files from batch order by n"):
        for f in files.split(", "):
            if f.startswith("text-") or f in ("links.jsonl", "claims.jsonl", "read.jsonl"): continue
            for b in batches(list(read(where[f])), 5000): r = W.apply(b); n += r["taken"]; known += r["known"]
            print(f"  {f}: {n} events taken, {known} known already, {time.time() - t0:.0f} s", flush=True)
    W.c.execute("pragma wal_checkpoint(truncate)"); k = dict(W.c.execute("select type, count(*) from event where live group by 1"))
    print(f"{out}: live {k}; {os.path.getsize(out) / 1e9:.2f} GB; {time.time() - t0:.0f} s; pointers that lead nowhere: {len(W.dangling())}")
def today(out):                                      # a store built before the things had numbers and the search had the title: given both, in place
    W = World(out, write=True); c = W.c; t0 = time.time()
    if "num" not in [r[1] for r in c.execute("pragma table_info(thing)")]:
        c.execute("begin immediate"); c.execute("alter table thing add column num integer")
        c.executemany("update thing set num = ? where sid = ?", [(k, sid) for k, (sid,) in enumerate(c.execute("select sid from thing order by ev").fetchall())])
        c.execute("create unique index thing_n on thing(num)"); c.execute("commit"); print(f"  the things are numbered  [{time.time() - t0:.0f} s]", flush=True)
    if "p0" not in [r[1] for r in c.execute("pragma table_info(thing)")]:
        c.execute("begin immediate"); c.execute("alter table thing add column p0 integer default 0"); c.execute("alter table thing add column np integer default 0")
        c.executemany("update thing set p0 = ?, np = ? where sid = ?", [(lo - 1, k, th) for th, lo, k in c.execute("select thing, min(id), count(*) from passage group by thing").fetchall()]); c.execute("commit"); print(f"  the first passage of every thing is kept  [{time.time() - t0:.0f} s]", flush=True)
    if "key" not in [r[1] for r in c.execute("pragma table_info(alias)")]:
        c.create_function("skey", 1, lambda w: " ".join(stems(w)) or None, deterministic=True); c.execute("begin immediate"); c.execute("alter table alias add column key text"); c.execute("update alias set key = skey(name)")
        c.execute("create index alias_k on alias(key) where key is not null"); c.execute("commit"); print(f"  the names have their keys  [{time.time() - t0:.0f} s]", flush=True)
    if not c.execute("select 1 from sqlite_master where name = 'refer'").fetchone():
        c.execute("begin immediate"); [c.execute(x) for t in ('create table form(surface text, use text, target text, gender text, number text, eid integer); create index form_e on form(eid);', 'create table refer(ev integer primary key, thing text, kinds text, gender text, number text); create index refer_t on refer(thing);', 'create table construction(eid integer primary key, lang text, words text, emit text, kinds text, cls text);', 'create view referent as select thing.num art, refer.kinds kinds, refer.gender gender, refer.number number, refer.ev eid from refer join thing on thing.sid = refer.thing;') for x in t.split(";") if x.strip()]
        for n, t, body in c.execute("select ev, type, body from other where type in ('form', 'referent', 'construction') order by ev").fetchall(): W.read(n, t, json.loads(body))
        c.execute("commit"); print(f"  the forms, the referents and the constructions are laid in columns  [{time.time() - t0:.0f} s]", flush=True)
    if not c.execute("select 1 from sqlite_master where name = 'seq'").fetchone(): c.execute("create table seq(passage integer)"); c.execute("insert into seq select coalesce(max(id), 0) from passage")
    c.execute("create index if not exists claim_h on claim(concept, held) where valid_from is not null or valid_to is not null")
    if "thing" not in [r[1] for r in c.execute("pragma table_info(event)")]:
        c.execute("begin immediate"); c.execute("alter table event add column thing text"); c.executemany("update event set thing = ? where n = ?", [(sid, ev) for ev, sid in c.execute("select ev, sid from thing").fetchall()])
        for t, q in (("claim", "select thing from claim where ev = n"), ("text", "select thing from passage where ev = n limit 1"), ("names", "select thing from alias where ev = n limit 1"), ("links", "select src from link where ev = n limit 1"), ("referent", "select thing from refer where ev = n")): c.execute(f"update event set thing = ({q}) where type = ? and live", (t,))
        c.execute("commit"); print(f"  every event that is alive knows its thing  [{time.time() - t0:.0f} s]", flush=True)
    if not c.execute("select 1 from sqlite_master where name = 'batch'").fetchone(): c.execute("create table batch(n integer primary key, files text, events integer, at text, first integer, tokens integer, passages integer, state integer);")
    c.execute("create index if not exists thing_t on thing(title)"); c.execute("drop view if exists sname"); c.execute("create view sname as select alias.key key, thing.num art, sum(alias.n) n from alias join thing on thing.sid = alias.thing where alias.key is not null group by alias.key, thing.num;"); c.execute("drop view if exists name"); c.execute("create view name as select alias.name name, thing.num art, sum(alias.n) n from alias join thing on thing.sid = alias.thing group by alias.name, thing.num;"); c.execute("drop view if exists art"); c.execute("create view art as select num id, sid, title, label, p0, np from thing;")
    if "f" not in sys.argv[3:]: print(f"{out}: the things are given as the readers ask"); return
    c.execute("drop table f"); c.execute('create virtual table f using fts5(title, body, content=\'\', contentless_delete=1, tokenize="unicode61 remove_diacritics 0")')
    r = sqlite3.connect(out); n = 0; b = []; c.execute("begin immediate")
    for pid, title, body in r.execute("select passage.id, thing.title, passage.body from passage left join thing on thing.sid = passage.thing order by passage.id"):
        b.append((pid, " ".join(stems(title or "")), " ".join(stems(" ".join(json.loads(zlib.decompress(body))))))); n += 1
        if len(b) == 20000: c.executemany("insert into f(rowid, title, body) values (?,?,?)", b); b = []
        if n % 1000000 == 0: c.execute("commit"); c.execute("begin immediate"); print(f"  {n} passages in the search  [{time.time() - t0:.0f} s]", flush=True)
    c.executemany("insert into f(rowid, title, body) values (?,?,?)", b); c.execute("commit"); c.execute("insert into f(f) values ('optimize')"); c.execute("pragma wal_checkpoint(truncate)")
    print(f"{out}: {n} passages in the search of today's shape; {os.path.getsize(out) / 1e9:.2f} GB; {time.time() - t0:.0f} s")
def pilot(src, d):
    os.makedirs(d, exist_ok=True); E = list(read(src)); say = lambda *a: print(*a, flush=True); P = lambda n: os.path.join(d, n)
    for f in os.listdir(d): os.remove(P(f))
    # 1. the whole subset, batch by batch
    t0 = time.time(); A = World(P("a.sqlite"), write=True); n = 0
    for b in batches(E): n += A.apply(b)["taken"]
    dt = time.time() - t0; A.c.execute("pragma wal_checkpoint(truncate)"); size = os.path.getsize(P("a.sqlite")); raw = os.path.getsize(src)
    say(f"1. built: {n} events in {dt:.1f} s ({n / dt:.0f} events a second); the store {size / 1e6:.1f} MB for {raw / 1e6:.1f} MB of events ({size / n:.0f} bytes an event); pointers that lead nowhere: {len(A.dangling())}")
    full = A.logical(); words = [w for e in E if e["record"]["type"] == "text" for w in e["record"]["passages"][0][0].split()[:1]][::400][:8]      # words of the texts themselves: the first word of every 400th text
    # 2. a retry changes nothing; another event under a taken id is refused and nothing of its batch is kept
    r = A.apply(E[:5000]); ok = r == {"taken": 0, "known": 5000} and A.logical() == full; fake = dict(E[10], record=dict(E[10]["record"], title="x")) if E[10]["record"]["type"] == "thing" else None
    bad = [e for e in E if e["record"]["type"] == "thing"][0]; other = json.loads(json.dumps(bad)); other["record"]["title"] += " (another)"; fresh = {"id": "pilot/new-thing", "op": "assert", "origin": {"source": "pilot"}, "record": {"type": "thing", "thing": "pilot:1", "title": "a new thing"}}
    try: A.apply([fresh, other]); refused = False
    except Refused: refused = True
    say(f"2. the same 5000 events again: {'nothing changes' if ok else 'THE STORE CHANGED'}; a batch with another event under a taken id: {'refused, nothing of it kept' if refused and A.logical() == full else 'NOT refused whole'}")
    # 3. a pointer that leads nowhere is refused with its whole batch
    dang = {"id": "pilot/dangling", "op": "assert", "origin": {"source": "pilot"}, "record": {"type": "claim", "thing": bad["record"]["thing"], "concept": next(e["record"]["concept"] for e in E if e["record"]["type"] == "concept"), "value": {"thing": "pilot:nowhere"}, "key": "x", "witness": "card", "stage": "pilot"}}
    kind = {e["record"]["concept"]: e["record"]["kind"] for e in E if e["record"]["type"] == "concept"}; dang["record"]["concept"] = next(k for k, v in kind.items() if v in ("name", "word"))
    try: A.apply([fresh, dang]); refused = False
    except Refused as x: refused = str(x)
    say(f"3. a claim that leads to a thing that is not there: {'refused (' + refused[:70] + '), nothing of its batch kept' if refused and A.logical() == full else 'NOT refused'}")
    # 4. things are taken back and said anew; then the same store is built from what survives alone
    rnd = random.Random(7); cited = {(x["thing"]) for e in E if e["record"]["type"] == "claim" for x in e["record"].get("evidence", ())}; C = [e for e in E if e["record"]["type"] == "claim"]; NM = [e for e in E if e["record"]["type"] in ("names", "links")]; TX = [e for e in E if e["record"]["type"] == "text" and e["record"]["thing"] not in cited]
    gone = rnd.sample(C, len(C) // 10) + rnd.sample(NM, len(NM) // 10) + rnd.sample(TX, max(1, len(TX) // 10)); gid = {e["id"] for e in gone}; rest = [e for e in C if e["id"] not in gid]; again = rnd.sample(rest, len(rest) // 20); edits = []; new = {}
    for i, e in enumerate(gone): edits.append({"id": f"pilot/w{i}", "op": "withdraw", "target": e["id"], "origin": {"source": "pilot"}})
    for i, e in enumerate(again): r = dict(e["record"], key=e["record"]["key"] + " (said anew)"); edits.append({"id": f"pilot/r{i}", "op": "replace", "target": e["id"], "origin": {"source": "pilot", "at": "correction"}, "record": r}); new[e["id"]] = r
    t0 = time.time(); w0 = A.c.execute("select total_changes()").fetchone()[0]
    for b in batches(edits, 500): A.apply(b)
    dt = time.time() - t0; rows = A.c.execute("select total_changes()").fetchone()[0] - w0
    S = [dict(e, record=new[e["id"]]) if e["id"] in new else e for e in E if e["id"] not in gid]; B = World(P("b.sqlite"), write=True)
    for b in batches(S): B.apply(b)
    la, lb = A.logical(), B.logical(); fa, fb = A.found([w for w in stems(" ".join(words))]), B.found([w for w in stems(" ".join(words))])
    say(f"4. {len(gone)} events taken back ({len(C) // 10} claims, {len(NM) // 10} names and links, {max(1, len(TX) // 10)} texts) and {len(again)} claims said anew, in {dt:.1f} s, {rows / len(edits):.1f} rows changed an event")
    say(f"   the store after them against a store built from what survives alone: {len(la)} and {len(lb)} lines, {'the same' if la == lb else 'DIFFERENT: ' + str(next((x, y) for x, y in zip(la, lb) if x != y))[:300]}; the search of {len(fa)} words: {'the same passages' if fa == fb else 'DIFFERENT'}; pointers that lead nowhere: {len(A.dangling())}")
    # 5. two witnesses say one value: one is taken back, the other stays
    two = collections.defaultdict(list)
    for th, co, va, wi, ev in A.c.execute("select thing, concept, held, witness, ev from claim where sign = 1"): two[(th, co, va)].append((wi, ev))
    pair = next((k, v) for k, v in two.items() if len({w for w, _ in v}) > 1); (th, co, va), v = pair; ident = A.origin(v[0][1])[0]; A.apply([{"id": "pilot/one-witness", "op": "withdraw", "target": ident, "origin": {"source": "pilot"}}])
    left = A.c.execute("select witness from claim where thing = ? and concept = ? and held = ?", (th, co, va)).fetchall()
    say(f"5. «{th}» {co} = {va}: said by {sorted(w for w, _ in v)}; {v[0][0]} taken back: {'still said by ' + ', '.join(w for w, in left) if left else 'THE FACT IS GONE'}")
    # 6. where a record is from
    k = A.c.execute("select count(*) from claim").fetchone()[0]; src = A.c.execute("select count(*) from claim join event on event.n = claim.ev where json_extract(event.origin, '$.source') is not null").fetchone()[0]
    ev = A.c.execute("select ev from claim limit 1 offset 100").fetchone()[0]; say(f"6. the origin: {src} of {k} claims lead to their source; for example {A.origin(ev)}")
    # 7. a reader beside a writer sees the whole old store or the whole new one
    R = World(P("a.sqlite")); R.c.execute("begin"); before = R.c.execute("select count(*) from event").fetchone()[0]; A.apply([fresh]); during = R.c.execute("select count(*) from event").fetchone()[0]; R.c.execute("commit"); after = R.c.execute("select count(*) from event").fetchone()[0]
    say(f"7. a reader that began before a batch: {before} events, still {during} after the batch was kept, {after} when it looks anew: {'one whole store or the other' if before == during and after == before + 1 else 'A MIX'}")
    # 8. the writer is killed inside a batch and right after it is kept
    A.c.execute("pragma wal_checkpoint(truncate)"); A.c.close(); R.c.close(); base = World(P("a.sqlite")).logical(); kill = [{"id": f"pilot/k{i}", "op": "assert", "origin": {"source": "pilot"}, "record": {"type": "thing", "thing": f"pilot:k{i}", "title": f"thing {i}"}} for i in range(500)]
    json.dump(kill, open(P("kill.json"), "w")); res = []
    for when in ("before commit", "after commit"):
        code = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "die", P("a.sqlite"), P("kill.json"), when]).returncode; now = World(P("a.sqlite")).logical()
        res.append(f"killed {when} (the process ended with {code}): " + ("the store is as before the batch" if now == base else f"the whole batch is there ({len(now) - len(base)} things)" if len(now) - len(base) == len(kill) else "A PART OF THE BATCH"))
    W2 = World(P("a.sqlite"), write=True); r = W2.apply(kill); say("8. " + "; ".join(res) + f"; the batch given again: {r}")
    say(f"   pointers that lead nowhere at the end: {len(W2.dangling())}")
def selftest():
    import tempfile
    d = tempfile.mkdtemp(); W = World(d + "/w.sqlite", write=True); o = {"source": "t", "doc": "7"}; ev = lambda i, r=None, op="assert", target=None: {"id": i, "op": op, "origin": o, **({"target": target} if target else {}), **({"record": r} if r else {})}
    th = lambda t, title: {"type": "thing", "thing": t, "title": title}; cl = lambda t, c, v, w="book": {"type": "claim", "thing": t, "concept": c, "value": v, "key": "k", "witness": w, "stage": "s"}
    assert W.apply([ev("c", {"type": "concept", "concept": "столиця", "kind": "name"}), ev("a", th("t:1", "Італія")), ev("b", th("t:2", "Рим")), ev("1", cl("t:1", "столиця", {"thing": "t:2"})), ev("2", cl("t:1", "столиця", {"thing": "t:2"}, "card")),
                    ev("n", {"type": "names", "thing": "t:2", "names": {"рим": 3}}), ev("x", {"type": "text", "thing": "t:2", "passages": [["Рим стоїть на Тибрі."]], "sorts": [["NwwP"]]})]) == {"taken": 7, "known": 0}
    assert W.by_name("рим") == [("t:2", 3)] and len(W.claims("t:1", "столиця")) == 2 and len(W.pointing("t:2")) == 2 and W.search("Тибр") == [("t:2", 0)] and W.origin(W.claims("t:1")[0][0]) == ("1", o) and W.dangling() == []
    L = W.logical()
    for bad in ([ev("d", cl("t:1", "столиця", {"thing": "t:9"}))], [ev("e", th("t:3", "Мілан")), ev("a", th("t:1", "Інша"))], [ev("w", op="withdraw", target="b")], [ev("w", op="withdraw", target="zz")], [ev("f", cl("t:1", "площа", {"number": "1"}))]):
        try: W.apply(bad); assert False, bad
        except Refused: assert W.logical() == L   # a thing that is pointed at is not taken back; a batch is kept whole or not at all
    assert W.apply([ev("w1", op="withdraw", target="1")]) == {"taken": 1, "known": 0} and [r[3] for r in W.claims("t:1")] == ["card"] and W.apply([ev("w1", op="withdraw", target="1")]) == {"taken": 0, "known": 1}      # the other witness stays; a retry
    assert W.apply([ev("x2", {"type": "text", "thing": "t:2", "passages": [["Рим стоїть на семи пагорбах."]], "sorts": [["Nwwww"]]}, "replace", "x")])["taken"] == 1 and W.search("Тибр") == [] and W.search("пагорб") == [("t:2", 0)] and W.dangling() == []
    V = lambda f, t: {"from": f, **({"to": t} if t else {})}; H = lambda i, who, f, t=None: ev(i, {**cl("t:1", "голова", {"text": who}), "valid": V(f, t)})      # a period of validity: who held a place, and when
    assert W.apply([ev("c2", {"type": "concept", "concept": "голова", "kind": "name", "many": True}), H("h1", "перший", "1991-12-05", "1994-07-19"), H("h2", "другий", "1994-07-19", "2005-01-23"), H("h3", "третій", "2005-01-23", "2010"), H("h4", "нинішній", "2019-05-20", "open"), ev("h5", cl("t:1", "голова", {"text": "без дати"}))])["taken"] == 6
    who = lambda d: [(v["text"], how) for _, v, how in W.at("t:1", "голова", d)]
    assert who("1993") == [("перший", "yes"), ("без дати", "unknown")] and who("1994") == [("перший", "part"), ("другий", "part"), ("без дати", "unknown")] and who("1994-07-19") == [("другий", "yes"), ("без дати", "unknown")] and who("2010-06") == [("третій", "part"), ("без дати", "unknown")]
    assert who("2015") == [("без дати", "unknown")] and who("2024") == [("нинішній", "yes"), ("без дати", "unknown")] and W.apply([ev("h2b", {**cl("t:1", "голова", {"text": "другий"}), "valid": V("1994-07-19", "2005-01-22")}, "replace", "h2")])["taken"] == 1 and [x for x in who("2005-01-22") if x[1] != "unknown"] == []      # a period said anew; a gap is a gap; a claim with no period answers no date
    print("world: one update changes every way of finding a record, or none")
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "subset": subset(sys.argv[2], int(sys.argv[3]), sys.argv[4], [l.strip() for l in open(sys.argv[5])] if len(sys.argv) > 5 else ())
    elif len(sys.argv) > 1 and sys.argv[1] == "pilot": pilot(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "build": build(sys.argv[2], sys.argv[3])
    elif len(sys.argv) > 1 and sys.argv[1] == "rest": rest(sys.argv[2], sys.argv[3], sys.argv[4])
    elif len(sys.argv) > 1 and sys.argv[1] == "today": today(sys.argv[2])
    elif len(sys.argv) > 1 and sys.argv[1] == "die": W = World(sys.argv[2], write=True); W.crash = sys.argv[4]; W.apply(json.load(open(sys.argv[3])))
    else: selftest()
