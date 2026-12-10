# world.py - the store of the world: one update changes every way of finding a record, or none. The loader (kb/pour.py)
# gives it the typed events (kb/typed.py) first; the model (kb/kb.py) reads its records from it.
#
# Everything of it that can change is ONE SQLite database, and a batch of typed events is ONE transaction. The books of
# the model (kb.sqlite, graph.sqlite and the files of kb/pour.py) are written after it, apart: not in that transaction.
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
# usage: python3 -I kb/world.py          the self-test
import sys, os, json, sqlite3, zlib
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
create table seq(passage integer, thing integer); insert into seq values (0, 0);
create table batch(n integer primary key, files text, events integer, at text, first integer, tokens integer, passages integer, state integer);      -- a pour of the loader (kb/pour.py): its files, its first event, how long the files of the texts were before it; state 0 - the events are here and the books of the model are not written, 1 - written, 2 - finished
      -- the number of the last passage ever given: a number is not given twice, though the passage is gone (the flat files of the model keep its place)
create table form(surface text, use text, target text, gender text, number text, eid integer); create index form_e on form(eid);
create table refer(ev integer primary key, thing text, kinds text, gender text, number text); create index refer_t on refer(thing);
create table construction(eid integer primary key, lang text, words text, emit text, kinds text, cls text);
create view referent as select thing.num art, refer.kinds kinds, refer.gender gender, refer.number number, refer.ev eid from refer join thing on thing.sid = refer.thing;      -- the records of the language the model reads at every question, in the columns it reads them by; the whole record stays in `other`
create index claim_s on claim(thing, concept); create index claim_o on claim(obj) where obj is not null;
create unique index passage_a on passage(thing, ord); create index passage_e on passage(ev);
create index proof_c on proof(claim); create index proof_p on proof(thing, ord);
create index alias_n on alias(name); create index alias_e on alias(ev); create index alias_t on alias(thing); create index alias_k on alias(key) where key is not null;
create index link_s on link(src); create index link_d on link(dst); create index link_e on link(ev);
create unique index thing_n on thing(num); create index thing_t on thing(title);
create view art as select num id, sid, title, label, p0, np from thing; create view name as select alias.name name, thing.num art, sum(alias.n) n from alias join thing on thing.sid = alias.thing group by alias.name, thing.num; create view sname as select alias.key key, thing.num art, sum(alias.n) n from alias join thing on thing.sid = alias.thing where alias.key is not null group by alias.key, thing.num;      -- a thing as the readers of the model ask for it: by its number, under the names they know
create virtual table f using fts5(title, body, content='', contentless_delete=1, tokenize="unicode61 remove_diacritics 0");      -- a passage is found by the words of its thing's title too; its rowid is the number of the passage in the whole store, from 1
"""
class Refused(Exception): pass
def named(t, r):                                     # the things a record of the language or of a lesson names: how a thing is pointed at, the subjects of a dialog, the anchor and the steps of a nested question
    if t == "referent": return [r["thing"]]
    if t == "field": return [r["thing"]] + [x["thing"] for x in r["values"] if "thing" in x]
    if t == "dialog": return [x["subject"] for x in r["turns"] if x.get("subject") is not None]
    return [r["anchor"]] + [y["thing"] for y in r["steps"] if "thing" in y] if t == "composition" and "anchor" in r else []
class World:
    def __init__(s, path, write=False, still=False):
        # still: a short look of the loader before it writes. To read a store kept in a write-ahead log SQLite makes two files beside it. Where no log lies
        # beside the store, nobody writes it and the file is whole by itself: it is read as it lies (immutable), and no file is made.
        # Where a log lies there, a writer is at work or one was stopped, and the log is a part of the store: it is read through the log, to read
        # what was written last, and SQLite may then make its file of shared memory (-shm) beside the store. That one file is the whole of what a look may leave.
        new = not os.path.exists(path); s.c = sqlite3.connect(path if write else f"file:{path}?mode=ro" + ("&immutable=1" if still and not os.path.exists(path + "-wal") else ""), uri=not write, isolation_level=None)
        if write:
            s.c.execute("pragma journal_mode=wal"); s.c.execute("pragma synchronous=full")
            if new: s.c.executescript("pragma page_size=8192;" + SCHEMA)
            elif not s.counted(): s.migrate()
    def counted(s): return "thing" in [r[1] for r in s.c.execute("pragma table_info(seq)")]
    def migrate(s):
        # A store made before the numbers of things had a counter of their own. It gave a new thing the largest live number + 1 and
        # did not write down the number of a thing that was withdrawn. What can be derived: every number it ever gave is below the
        # count of the things ever asserted, and below the largest live number + 1 where the numbers have gaps. The counter starts
        # at the larger of the two. The column and its value come in one transaction.
        c = s.c; c.execute("begin immediate")
        try:
            if not s.counted(): c.execute("alter table seq add column thing integer"); c.execute("update seq set thing = max((select coalesce(max(num), -1) + 1 from thing), (select count(*) from event where type = 'thing' and op = 'assert'))")
            c.execute("commit")
        except BaseException:
            if c.in_transaction: c.execute("rollback")
            raise
    # ---- one batch, one transaction
    def apply(s, events, pour=None):                 # pour: (files, how many events, tokens, passages) of the loader - written down with the events, in the same transaction                            # -> {"taken": how many were new, "known": how many were known already}, and for a pour that took events "batch" (its number) and "first" (the number of the last event before it); Refused: nothing of the batch is kept
        c = s.c; c.execute("begin immediate")
        try:
            batch = (c.execute("select max(batch) from event").fetchone()[0] or 0) + 1; taken = known = 0; things = set(); texts = set(); s.said = set(); s.left = set(); s.kept = {}; first = None
            for e in events:
                why = typed.check(e)
                if why and not (isinstance(e, dict) and isinstance(e.get("id"), str) and typed.same(e, (c.execute("select digest from event where id = ?", (e["id"],)).fetchone() or (None,))[0])): raise Refused(f"{e.get('id') if isinstance(e, dict) else None}: {why}")      # an event this store took under an older template is known by its digest: it is counted as known, not judged again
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
                s.kept.clear(); taken += 1           # a number is kept by the record that replaces a thing, in the same event, and by nothing after it
            s.whole(things, texts)                   # nothing points at what is not there
            if pour and taken: c.execute("insert into batch values (?,?,?,datetime('now'),?,?,?,0)", (batch, pour[0], pour[1], first - 1, pour[2], pour[3]))
            c.execute("commit")
            return {"taken": taken, "known": known, **({"batch": batch, "first": first - 1} if pour and taken else {})}
        except BaseException:
            if c.in_transaction: c.execute("rollback")
            raise
    def put(s, n, r, things, texts):                 # the rows an event brings; every one is owned by it
        c = s.c; t = r["type"]
        if t == "thing":
            if c.execute("select 1 from thing where sid = ?", (r["thing"],)).fetchone(): raise Refused(f"the thing «{r['thing']}» is there already")
            was = s.kept.pop(r["thing"], None); num = was[0] if was else c.execute("update seq set thing = thing + 1 returning thing - 1").fetchone()[0]      # a thing that is replaced keeps its number; a thing that is asserted takes the next one, also when it was withdrawn before, in this batch or in an older one: a number is never given twice, and it does not depend on where a batch is cut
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
            if r["witness"] not in typed.OWN and not c.execute("select 1 from witness where name = ?", (r["witness"],)).fetchone(): raise Refused(f"there is no witness «{r['witness']}»")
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
        else: c.execute("insert into other values (?,?,?)", (n, t, json.dumps(r, ensure_ascii=False, sort_keys=True))); s.read(n, t, r); things.update(named(t, r))      # kept and owned; not indexed in the pilot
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
        elif t == "witness": s.left.add(c.execute("select name from witness where ev = ?", (n,)).fetchone()[0]); c.execute("delete from witness where ev = ?", (n,))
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
        c = s.c; gone = set()
        for sid in things:
            if c.execute("select 1 from thing where sid = ?", (sid,)).fetchone(): continue
            gone.add(sid)
            for what, sql in (("a claim on it", "select 1 from claim where thing = ? limit 1"), ("a claim with it as the value", "select 1 from claim where obj = ? limit 1"), ("a text of it", "select 1 from passage where thing = ? limit 1"),
                              ("names of it", "select 1 from alias where thing = ? limit 1"), ("links from it", "select 1 from link where src = ? limit 1"), ("links to it", "select 1 from link where dst = ? limit 1"), ("a saying of how it is pointed at", "select 1 from refer where thing = ? limit 1")):
                if c.execute(sql, (sid,)).fetchone(): raise Refused(f"there is no thing «{sid}», and there is {what}")
        for n, t, body in c.execute("select ev, type, body from other where type in ('dialog', 'composition')") if gone else ():      # the dialogs and the nested questions are few and name their things inside: they are read whole, once, when a thing has gone
            for sid in gone.intersection(named(t, json.loads(body))): raise Refused(f"there is no thing «{sid}», and a {t} names it («{s.origin(n)[0]}»)")
        for k in s.left:                             # the witnesses the batch took back
            if not c.execute("select 1 from witness where name = ?", (k,)).fetchone() and c.execute("select 1 from claim where witness = ? limit 1", (k,)).fetchone(): raise Refused(f"claims are said by the witness «{k}», and it is not there")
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
    # ---- what the loader (kb/pour.py) asks of the events
    def known(s, id): r = s.c.execute("select n, type, live, digest from event where id = ?", (id,)).fetchone(); return r and (r[0], r[1], bool(r[2]), bytes(r[3]))      # an event by its name -> (its number, its type, is it alive, its digest)
    def subject(s, n): return s.c.execute("select type, thing from event where n = ?", (n,)).fetchone()      # an event by its number -> (its type, the thing it speaks of)
    def about(s, sid, only=None):                    # the names of the events that are alive and speak of a thing, its own event apart (only: of one type)
        q = {"claim": "select ev from claim where thing = ?", "text": "select distinct ev from passage where thing = ?", "names": "select distinct ev from alias where thing = ?", "links": "select distinct ev from link where src = ?", "referent": "select ev from refer where thing = ?"}
        return [i for t, x in q.items() if only in (None, t) for i, in s.c.execute(f"select id from event where n in ({x}) order by n", (sid,))]
    def staged(s, stage):                            # the events of a stage that are alive -> [(number, name)]
        return s.c.execute("select n, id from event where live and (n in (select ev from claim where stage = ?1) or n in (select ev from other where type in ('lesson', 'dialog', 'composition') and json_extract(body, '$.stage') = ?1)) order by n", (stage,)).fetchall()
    def strange(s, d):                               # are the books of the store d (kb/pour.py) there, and do they number the events as this store does? -> None, or what is wrong
        # A book keeps, beside a row, the number of the event that owns it, and the row is taken out by that number. Books made by another
        # journal carry other numbers: a withdrawal would take out the rows of other events. Nothing is written: the books are opened to read.
        # Three looks, in this order:
        #   1. the two books are there. A store of the world with events needs kb.sqlite with its table art and graph.sqlite with its table
        #      source: a book that is gone, empty or without that table is refused, and not made anew.
        #   2. a sample of rows. Of say, feel, dialog and composition: for each of the first 64 stages (by name), five places between the first
        #      and the last row of the stage (the first, the last, three at equal steps of the row number; the row at a place or the next one
        #      after it, so two places may give one row). Of told, proof, form, referent and construction: five such places of the whole table.
        #      At most 5 * 64 * 4 + 5 * 5 rows; a row with no number of an event is passed over. For a row: the event of that number is of the
        #      type the table holds (say: a claim, or for a line of experience a lesson too; told, feel: a lesson). Where the event is alive, what
        #      it says is compared: say - the thing, the concept and the key of the claim, or the stage of the lesson; told, feel - the question
        #      and the stage; dialog - the stage and the name; composition - the stage and the question. Of proof, form, referent and construction
        #      the type alone is looked at; of an ended event too. Every look is one step in an index: the tables are not read.
        #   3. the counts, where no pour was stopped before its books were written: as many concepts and witnesses in the books as here; a claim
        #      here - a line in say; a lesson here - a row in told; and where every pour is finished, the first and the last number of a thing.
        # A sample: it finds books of another journal, it does not prove that every row is right.
        W = s.c; said = lambda n, *k: (lambda b: tuple(b.get(x) for x in k))(json.loads((W.execute("select body from other where ev = ?", (n,)).fetchone() or ("{}",))[0]))
        claim = lambda n, *r: W.execute("select thing.num, claim.concept, claim.key from claim join thing on thing.sid = claim.thing where claim.ev = ?", (n,)).fetchone() == r
        def ok(n, want, same=None):                  # an ended event has no rows here to compare with: a stopped pour takes its rows out of the books when it is finished
            e = W.execute("select type, live from event where n = ?", (n,)).fetchone(); return bool(e) and e[0] == want and (not e[1] or same is None or same())
        lesson = lambda r: ok(r[0], "lesson", lambda: said(r[0], "question", "stage") == r[1:])
        line = lambda r: ok(r[0], "claim", lambda: claim(*r[:4])) or (r[4] == typed.OWN[1] and ok(r[0], "lesson", lambda: said(r[0], "stage") == r[5:]))      # a line of experience carries the number of its lesson (kb/exp.py), or of the claim that names this witness
        tables = (("graph.sqlite", "say", "eid, src, concept, key, who, stage", True, line),
                  ("graph.sqlite", "told", "eid, q, stage", False, lesson), ("graph.sqlite", "feel", "eid, q, stage", True, lesson),
                  ("graph.sqlite", "dialog", "eid, stage, dialog", True, lambda r: ok(r[0], "dialog", lambda: said(r[0], "stage", "dialog") == r[1:])), ("graph.sqlite", "composition", "eid, stage, q", True, lambda r: ok(r[0], "composition", lambda: said(r[0], "stage", "q") == r[1:])),
                  ("graph.sqlite", "proof", "eid", False, lambda r: ok(r[0], "claim")), ("kb.sqlite", "form", "eid", False, lambda r: ok(r[0], "form")), ("kb.sqlite", "referent", "eid", False, lambda r: ok(r[0], "referent")), ("kb.sqlite", "construction", "eid", False, lambda r: ok(r[0], "construction")))
        some = W.execute("select 1 from event limit 1").fetchone(); B = {}; one = lambda c, q, a=(): c.execute(q, a).fetchone()
        def book(f, tb):                             # a book opened to read, or None: the file is not there, is empty or is no database, or has no such table
            if not os.path.exists(d + "/" + f) or not os.path.getsize(d + "/" + f): return None
            c = sqlite3.connect(f"file:{d}/{f}?mode=ro", uri=True)
            try:
                if one(c, "select 1 from sqlite_master where name = ?", (tb,)): return c
            except sqlite3.DatabaseError: pass
            c.close(); return None
        try:
            for f, tb in (("kb.sqlite", "art"), ("graph.sqlite", "source")):
                B[f] = book(f, tb)
                if some and not B[f]: return f"{d}: the store of the world holds events, and the book {f} of this store is not there, or is empty. It is not made anew, empty: put it back, or pour the events into a new folder"
            for f, tb, cols, staged, right in tables:
                c = B[f]
                if not c or not one(c, "select 1 from sqlite_master where name = ?", (tb,)): continue
                parts = [("", ())]
                if staged: parts = [("stage = ? and ", st) for st in c.execute(f"with recursive t(s) as (select min(stage) from {tb} union all select (select min(stage) from {tb} where stage > t.s) from t where t.s is not null) select s from t where s is not null limit 64")]
                for w, a in parts:
                    ends = [one(c, f"select rowid from {tb} where {w}1 order by rowid {o} limit 1", a) for o in ("", "desc")]
                    for at in sorted({ends[0][0] + (ends[1][0] - ends[0][0]) * k // 4 for k in range(5)}) if ends[0] else ():
                        r = one(c, f"select {cols} from {tb} where {w}rowid >= ? order by rowid limit 1", a + (at,))
                        if r[0] is not None and not right(r): return f"{d}: the books number the events otherwise than the store of the world: a row of the table {tb} ({f}) is of the event {r[0]}, and the store of the world has another event under that number, or none. Nothing may be written into such a store: pour its events into a new folder"
            if some and not one(W, "select 1 from batch where state = 0"):      # a pour stopped before its books were written: the store of the world is ahead of the books by that pour, and the loader finishes it
                K, G = B["kb.sqlite"], B["graph.sqlite"]; has = lambda c, tb: bool(one(c, "select 1 from sqlite_master where name = ?", (tb,)) and one(c, f"select 1 from {tb} limit 1")); cl = bool(one(W, "select 1 from sqlite_master where name = 'claim'") and one(W, "select 1 from claim where valid_from is null and valid_to is null limit 1")); ls = bool(one(W, "select 1 from other where type = 'lesson' limit 1"))
                pairs = [("concepts", one(W, "select count(*) from concept"), one(K, "select count(*) from concept") if has(K, "concept") else (0,)), ("witnesses", one(W, "select count(*) from witness"), one(G, "select count(*) from source where who not in (?, ?)", typed.OWN)),
                         ("claims", cl, cl and has(G, "say")), ("lessons", ls, ls and has(G, "told"))]
                if not one(W, "select 1 from batch where state < 2"): pairs.append(("things", one(W, "select min(num), max(num) from thing"), one(K, "select min(id), max(id) from art")))      # a thing taken back leaves the book when the pour is finished
                for what, here, there in pairs:
                    if here != there: return f"{d}: the books do not hold what the store of the world says was written into them: the {what} differ. A book was lost or put in the place of another. Nothing may be written into such a store: pour its events into a new folder"
        finally:
            for c in B.values(): c.close() if c else None
        return None
    def pointing(s, thing): return s.c.execute("select ev, thing, concept from claim where obj = ?", (thing,)).fetchall()
    def search(s, words, k=8): return s.c.execute("select passage.thing, passage.ord from f join passage on passage.id = f.rowid where f match ? order by rank limit ?", (" ".join(stems(words)), k)).fetchall()
    def origin(s, ev): r = s.c.execute("select id, origin from event where n = ?", (ev,)).fetchone(); return r and (r[0], json.loads(r[1]))
    def dangling(s):                                 # the whole store: every pointer that leads nowhere (the check of a test; a batch checks only what it touched)
        q = ("select 'claim', ev from claim where thing not in (select sid from thing)", "select 'value', ev from claim where obj is not null and obj not in (select sid from thing)", "select 'passage', ev from passage where thing not in (select sid from thing)",
             "select 'alias', ev from alias where thing not in (select sid from thing)", "select 'link', ev from link where src not in (select sid from thing) or dst not in (select sid from thing)",
             "select 'proof', claim from proof where not exists (select 1 from passage where passage.thing = proof.thing and passage.ord = proof.ord)", "select 'proof of no claim', claim from proof where claim not in (select ev from claim)",
             "select 'row of a dead event', claim.ev from claim join event on event.n = claim.ev where event.live = 0", "select 'referent', ev from refer where thing not in (select sid from thing)", "select 'witness', ev from claim where witness not in (select name from witness) and witness not in (%s)" % ", ".join("'%s'" % x for x in typed.OWN))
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
def selftest():
    import tempfile, shutil
    d = tempfile.mkdtemp(); W = World(d + "/w.sqlite", write=True); o = {"source": "t", "doc": "7"}; ev = lambda i, r=None, op="assert", target=None: {"id": i, "op": op, "origin": o, **({"target": target} if target else {}), **({"record": r} if r else {})}
    th = lambda t, title: {"type": "thing", "thing": t, "title": title}; cl = lambda t, c, v, w="book": {"type": "claim", "thing": t, "concept": c, "value": v, "key": "k", "witness": w, "stage": "s"}
    wt = lambda n: ev("w:" + n, {"type": "witness", "witness": n, "of": n}); RF = lambda t: {"type": "referent", "thing": t, "lang": "uk", "kinds": ["place"]}; DG = lambda t: {"type": "dialog", "stage": "s", "dialog": "d", "turns": [{"q": "Де?", "key": "Рим", "subject": t}]}
    assert W.apply([wt("book"), wt("card")])["taken"] == 2
    assert W.apply([ev("c", {"type": "concept", "concept": "столиця", "kind": "name"}), ev("a", th("t:1", "Італія")), ev("b", th("t:2", "Рим")), ev("1", cl("t:1", "столиця", {"thing": "t:2"})), ev("2", cl("t:1", "столиця", {"thing": "t:2"}, "card")),
                    ev("n", {"type": "names", "thing": "t:2", "names": {"рим": 3}}), ev("x", {"type": "text", "thing": "t:2", "passages": [["Рим стоїть на Тибрі."]], "sorts": [["NwwP"]]})]) == {"taken": 7, "known": 0}
    assert W.apply([ev("n9", {"type": "names", "thing": "t:2", "names": {"вічне місто": typed.MOST}}), ev("n9w", op="withdraw", target="n9")])["taken"] == 2      # the largest count of the template is a number the store holds
    assert W.by_name("рим") == [("t:2", 3)] and len(W.claims("t:1", "столиця")) == 2 and len(W.pointing("t:2")) == 2 and W.search("Тибр") == [("t:2", 0)] and W.origin(W.claims("t:1")[0][0]) == ("1", o) and W.dangling() == []
    L = W.logical()
    for bad in ([ev("d", cl("t:1", "столиця", {"thing": "t:9"}))], [ev("e", th("t:3", "Мілан")), ev("a", th("t:1", "Інша"))], [ev("w", op="withdraw", target="b")], [ev("w", op="withdraw", target="zz")], [ev("f", cl("t:1", "площа", {"number": "1"}))],
                [ev("g", cl("t:1", "столиця", {"text": "x"}, "nobody"))], [ev("w", op="withdraw", target="w:card")], [ev("r", RF("t:9"))], [ev("q", DG("t:9"))], [ev("e", th("t:3", "Мілан")), ev("r", RF("t:3")), ev("w", op="withdraw", target="e")],
                [ev("e", th("t:3", "Мілан")), ev("q", DG("t:3")), ev("w", op="withdraw", target="e")], [ev("e", th("t:3", "Мілан")), ev("q", {"type": "composition", "stage": "s", "q": "Де?", "reading": "flat", "key": "Рим", "anchor": "t:1", "steps": [{"concept": "столиця", "thing": "t:3"}]}), ev("w", op="withdraw", target="e")]):
        try: W.apply(bad); assert False, bad
        except Refused: assert W.logical() == L   # a thing that is pointed at or named is not taken back, a claim has its witness, nothing is said of a thing that is not there; a batch is kept whole or not at all
    assert W.apply([ev("e", th("t:3", "Мілан")), ev("r", RF("t:3")), ev("q", DG("t:3")), ev("rw", op="withdraw", target="r"), ev("qw", op="withdraw", target="q"), ev("ew", op="withdraw", target="e")])["taken"] == 6 and W.logical() == L and W.dangling() == []      # what names a thing is taken back first, in the same batch: then the thing goes
    assert W.apply([ev("w1", op="withdraw", target="1")]) == {"taken": 1, "known": 0} and [r[3] for r in W.claims("t:1")] == ["card"] and W.apply([ev("w1", op="withdraw", target="1")]) == {"taken": 0, "known": 1}      # the other witness stays; a retry
    assert W.apply([ev("x2", {"type": "text", "thing": "t:2", "passages": [["Рим стоїть на семи пагорбах."]], "sorts": [["Nwwww"]]}, "replace", "x")])["taken"] == 1 and W.search("Тибр") == [] and W.search("пагорб") == [("t:2", 0)] and W.dangling() == []
    V = lambda f, t: {"from": f, **({"to": t} if t else {})}; H = lambda i, who, f, t=None: ev(i, {**cl("t:1", "голова", {"text": who}), "valid": V(f, t)})      # a period of validity: who held a place, and when
    assert W.apply([ev("c2", {"type": "concept", "concept": "голова", "kind": "name", "many": True}), H("h1", "перший", "1991-12-05", "1994-07-19"), H("h2", "другий", "1994-07-19", "2005-01-23"), H("h3", "третій", "2005-01-23", "2010"), H("h4", "нинішній", "2019-05-20", "open"), ev("h5", cl("t:1", "голова", {"text": "без дати"}))])["taken"] == 6
    who = lambda d: [(v["text"], how) for _, v, how in W.at("t:1", "голова", d)]
    assert who("1993") == [("перший", "yes"), ("без дати", "unknown")] and who("1994") == [("перший", "part"), ("другий", "part"), ("без дати", "unknown")] and who("1994-07-19") == [("другий", "yes"), ("без дати", "unknown")] and who("2010-06") == [("третій", "part"), ("без дати", "unknown")]
    assert who("2015") == [("без дати", "unknown")] and who("2024") == [("нинішній", "yes"), ("без дати", "unknown")] and W.apply([ev("h2b", {**cl("t:1", "голова", {"text": "другий"}), "valid": V("1994-07-19", "2005-01-22")}, "replace", "h2")])["taken"] == 1 and [x for x in who("2005-01-22") if x[1] != "unknown"] == []      # a period said anew; a gap is a gap; a claim with no period answers no date
    assert W.apply([ev("o1", cl("t:1", "столиця", {"text": "own"}, typed.OWN[0]))])["taken"] == 1 and W.dangling() == []      # the model's own witness says a claim with no declaration (kb/graph.py has it by itself)
    try: W.apply([wt(typed.OWN[0])]); assert False
    except Refused: pass
    p = d + "/old.sqlite"; O = World(p, write=True); O.apply([ev("a", th("t:0", "A")), ev("b", th("t:1", "B"))]); O.apply([ev("bw", op="withdraw", target="b")]); O.c.execute("alter table seq drop column thing"); O.c.close()      # a store of the old form: the thing 1 was withdrawn, and its number is written nowhere
    O = World(p, write=True); O.apply([ev("c", th("t:2", "C"))]); assert O.c.execute("select sid, num from thing order by 2").fetchall() == [("t:0", 0), ("t:2", 2)] and O.c.execute("select thing from seq").fetchone() == (3,)      # the counter starts above every number ever given: 1 is not given again
    r = O.apply([ev("d", th("t:3", "D"))], pour=("f", 1, 0, 0)); assert r == {"taken": 1, "known": 0, "batch": 4, "first": 4} and O.c.execute("select n, first from batch").fetchall() == [(4, 4)]      # a pour is told its own batch
    two = lambda p, *parts: (lambda N: ([N.apply(x) for x in parts], N.c.execute("select sid, num from thing order by 2").fetchall(), N.c.close())[1])(World(d + "/" + p, write=True))
    evs = [ev("a", th("t:0", "A")), ev("aw", op="withdraw", target="a"), ev("b", th("t:1", "B")), ev("a2", th("t:0", "A")), ev("b2", th("t:1", "B2"), "replace", "b")]
    assert two("n1.sqlite", evs) == two("n2.sqlite", evs[:2], evs[2:]) == two("n3.sqlite", evs[:3], evs[3:]) == [("t:1", 1), ("t:0", 2)]      # a thing said again after it was withdrawn has a new number, wherever the batch is cut; a thing that is replaced keeps its own
    W.c.close(); O.c.close(); shutil.rmtree(d)
    print("world: one update changes every way of finding a record, or none")
if __name__ == "__main__": selftest()
