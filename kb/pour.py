# pour.py - the one way knowledge enters the model. A file of events (kb/typed.py) is poured into the store; nothing
# else writes knowledge into it. New knowledge is added, known knowledge is replaced or taken back, by the same file.
#
# How a file is poured:
#   1. it is read whole and checked: every line is an event of the template, every thing, concept and witness it
#      names is known, no name of an event is taken, every target is alive. One bad line and nothing of the knowledge is
#      written (what a refused pour may leave beside the knowledge is said below).
#   2. the store of the world (kb/world.py) takes every event first, all or none. It is the journal of the events, the
#      book of names and the search of words. Then every event is written into the part of the store its record belongs to:
#        thing    -> the things (kb.sqlite, art)                  text  -> the passages (tok.u16, pass.u32)
#                                                                          and the sort of every word (sort.u8, a byte a token)
#        names    -> the store of the world only                  links -> the links between things (links/*.i64, *.i32, *.u8)
#        concept  -> the concepts (kb.sqlite, concept)            witness -> the witnesses (graph.sqlite, source)
#        claim    -> the log of testimonies (graph.sqlite, say)   lesson -> what the model was told (graph.sqlite, told)
#                    and the passages it stands on (proof)
#   3. what depends on the new knowledge is computed anew: the witnesses are measured and the bonds are judged
#      (kb/graph.py, settle).
# Pouring gives the model knowledge. What it learns from that knowledge is its own work, done by its own commands:
# the words of the concepts (kb/school.py), the answers to the lessons (kb/exp.py feed), the reader (kb/reader_train.py),
# the vectors (kb/vec.py).
# The same event poured twice changes nothing. "replace" puts a record in the place of an older one, "withdraw" takes
# one back; the older event stays in the journal, marked as ended.
# A pour that was stopped is finished when its files are given again: the store of the world knows how far it came.
# The files are read three times (the check, the store of the world, the books): the three readings are of one stream of
# events, or the pour is refused. One pours at a time: a second pourer of the same store of the world is refused at once.
#
# A store has a file `world`: one line, the path of the store of the world from the folder of the store. A new store gets it (w.sqlite).
# It has a file `tok.sha` too: the digest of the tokenizer its texts are cut by; a pour with another tokenizer is refused.
# It is written when the store of the world has taken the first pour, not before: a refused pour records no tokenizer.
# Before anything is opened to write, the store is looked at, opened to read (check): the books are there and number the
# events as the store of the world does (kb/world.py, strange), the files of the texts are as long as the store of the
# world says. A store that fails is refused with every file as it was: no table, no counter, no file is made in it.
# (One file may come: where a write-ahead log lies beside the store of the world - a writer is at work, or one was stopped -
# the store is read through the log, and SQLite may make its file of shared memory, -shm, beside it. kb/world.py, World.)
# The files of events are looked at after that: a name that is no file is refused before the store is opened to write; a
# bad line is found by the check (1), when the store is open. So what a pour that passed the look and is refused later
# (a bad line of a file) may leave: the tables and the counter of things that an older store did not have, the empty
# books of a new store. Nothing of the knowledge.
#
# What was fitted on what a pour changed is taken away (finish). kinds.json (kb/session.py, kinds) is counted from two things:
# the kinds of the referents, and which thing has a bond of which concept believed at 0.5 or more (BONDS). It is written with
# the two other files of the fit of the working state, and the reading of nested questions (compose.npz) is fitted on it. So
# all four go when a referent changed, or when the judging of the bonds added or took away one such pair of a concept and a
# thing - by a claim, a witness, a lesson taken back. A changed form or dialog takes session.npz alone, a changed construction
# or nested question compose.npz alone. With a file goes what a fit that was stopped left beside it (.new., .old., .none.: kb/choose.py, put):
# the next fit would put the old file back. Bonds moved outside a pour (kb/graph.py off, on; kb/exp.py feed) are judged by the same rule (kb/graph.py, renew).
#
# What is not undone in place: the tokens of a text taken back stay in tok.u16, unreachable, until the store is built again.
# What the model learned from the texts (the vectors of words, the near words, the reader) is not learned again by
# pouring: it is learned by its own commands, when the texts have changed much.
#
# usage: python3 -I kb/pour.py data/kb data/tok.json FILE.jsonl [FILE.jsonl ...]   pour the files, in this order, as one batch
#        python3 -I kb/pour.py data/kb data/tok.json journal                       what was poured
import sys, os, re, json, time, array, sqlite3, fcntl, hashlib
from contextlib import contextmanager
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import Tok, PIECE, WORD, L, language, tokenizer
import typed
import disk, world
from typed import IS, Bad
DEAD = 0xFFFFFFFF                                    # the article of a passage that was taken back
LANG = L.__name__.split(".")[-1]                     # the language of the pack this store is built and read with
LINK3 = ("off.i64", "dst.i32", "cnt.u8")              # the links of the things: where the links of a thing begin, where they lead, how many times
CODE = {ch: i + 1 for i, ch in enumerate(typed.SORTS)}   # the sort of a word as a byte of sort.u8; 0 - the token does not begin a word
TEXTS = ("tok.u16", "pass.u32", "sort.u8")            # the files of the texts: the tokens, where a passage begins and whose it is, the sort of every word
def unfinished(wp):                                  # the pour the store of the world took and whose books are not finished -> (its number,), or None; read, not written
    if not os.path.exists(wp): return None
    W = world.World(wp, still=True)
    try: return W.c.execute("select n from batch where state < 2 order by n limit 1").fetchone()
    finally: W.c.close()
def journal(d):                                      # what was poured: the store of the world is read; nothing is opened to write
    wp = disk.world(d)
    if not os.path.exists(wp): sys.exit(f"{d}: its file `world` names the store of the world {wp}, and that is not there")
    W = world.World(wp, still=True); c = W.c
    for n, files, ev, at, st in c.execute("select n, files, events, at, state from batch order by n"): print(f"batch {n} ({at}): {ev} events from {files}" + ("" if st == 2 else "  NOT FINISHED: pour its files again"))
    for t, live, ended in c.execute("select coalesce(type, '-'), sum(live = 1), sum(live = 0) from event where op != 'withdraw' group by 1 order by 1"): print(f"  {t}: {live} alive, {ended} ended")
    c.close()
@contextmanager
def classroom(paths, allowed):
    """Apply a restricted batch in isolation, including replacements and withdrawals."""
    def events():
        for path in paths:
            for line, event in typed.read(path):
                if "record" in event and event["record"]["type"] not in allowed:
                    raise Bad(f"{path}:{line}: unexpected classroom record")
                yield event

    school = world.World(":memory:", write=True)
    try:
        school.apply(events())
        yield school
    finally:
        school.c.close()


def practice(paths):
    with classroom(paths, {"lesson"}) as school:
        rows = school.c.execute("select ev, body from other where type='lesson' order by ev")
        return tuple((school.origin(ev), json.loads(body)) for ev, body in rows)


class Store:
    def __init__(s, d, tokp): s.d = d; s.tokp = tokp; s.W = None; s.ids = None; s.tk = None; s.whole = {}      # nothing is opened here: pour() looks at the store first (check), then opens it to write (open)
    def check(s):                                    # may this store be written into? It is opened to read; nothing is written and no file is made. Bad: it may not
        d = s.d; has = [f for f in ("kb.sqlite", "graph.sqlite") if os.path.exists(d + "/" + f)]; size = lambda f: os.path.getsize(d + "/" + f) if os.path.exists(d + "/" + f) else None
        s.wp = wp = disk.world(d) if has or os.path.exists(d + "/world") else d + "/w.sqlite"      # a folder with books and no file `world` is no store (kb/disk.py says so)
        language(d); tokenizer(d, s.tokp, pour=True)
        if not os.path.exists(wp):
            if has: raise Bad(f"{d}: its file `world` names the store of the world {wp}, and that is not there. The books are numbered by it: it is not made anew, empty. Put it back, or write its path into the file `world`")
            return                                   # a new store
        W = world.World(wp, still=True)
        try:
            if "kb.sqlite" in has and size("kb.sqlite"):
                c = disk.ro(d + "/kb.sqlite"); cols = [r[1] for r in c.execute("pragma table_info(art)")]; c.close()
                if cols and "sid" not in cols: raise Bad(f"{d}: this store was built before the template (kb/typed.py); pour into a new folder")
            n = W.c.execute("select passage from seq").fetchone()[0]
            for f in TEXTS:                          # a file that is gone from a store with passages is a loss, and is not made anew
                if n and size(f) is None: raise Bad(f"{d}: the store of the world has passages, and the file {f} of their texts is not there. It is not made anew, empty: put it back, or pour the events into a new folder")
            if not W.c.execute("select 1 from batch where state = 0").fetchone() and size("tok.u16") is not None:      # a pour stopped while it wrote the texts: their files are cut back to their lengths before it (run), not judged here
                if size("tok.u16") != 2 * (size("sort.u8") or 0): raise Bad(f"{d}: the texts of this store have no sorts of words (kb/typed.py); pour into a new folder")
                # The store of the world numbers the passages by its counter, and the loader lays a passage at its number: pass.u32 has a row for every number ever given, and the last row begins inside tok.u16
                if size("pass.u32") != 8 * n or (n and int(np.fromfile(d + "/pass.u32", np.uint32, 1, offset=8 * (n - 1))[0]) >= size("tok.u16") // 2):
                    raise Bad(f"{d}: the store of the world has given {n} numbers of passages, and pass.u32 holds {(size('pass.u32') or 0) / 8:g} passages, or its last one begins past the end of tok.u16: a part of the texts is lost. The next text would be laid at the number of another: put the files back, or pour the events into a new folder")
            odd = W.strange(d)                       # books that are gone, or numbered by another journal: a withdrawal would take out the rows of other events
            if odd: raise Bad(odd)
        finally: W.c.close()
    def open(s):                                     # the store is opened to write, after the look; a new one is made here
        d = s.d; new = not os.path.exists(d + "/kb.sqlite"); os.makedirs(d + "/links", exist_ok=True); disk.world(d, True)
        language(d, write=new)                       # a new store is of the language it is built with; an old one is read with its own
        s.W = world.World(s.wp, write=True); s.c = c = sqlite3.connect(d + "/kb.sqlite")      # the store of the world: the journal of the events, the book of names and the search of words are there, not here
        if new: c.executescript("pragma page_size=8192;")
        c.executescript("pragma cache_size=-400000; create table if not exists art(id integer primary key, sid text, title text, label text, p0 integer, np integer);"
                        "create unique index if not exists art_sid on art(sid); create index if not exists art_title on art(title);"
                        "create table if not exists concept(name text primary key, shape text, n integer, told real);")
        for f in TEXTS:                              # a store that has no passage yet gets the files of the texts, empty (check has refused a store with passages and no file)
            if not os.path.exists(d + "/" + f): open(d + "/" + f, "wb").close()
        c.executescript("create table if not exists form(surface text, use text, target text, gender text, number text, eid integer); create index if not exists form_s on form(surface);"
                        "create table if not exists construction(eid integer primary key, lang text, words text, emit text);"
                        "create table if not exists referent(art integer primary key, kinds text, gender text, number text, eid integer);")
        import graph as G
        for col in ("kinds", "cls"):
            if not any(r[1] == col for r in c.execute("pragma table_info(construction)")): c.execute(f"alter table construction add column {col} text")
        s.G = G; s.g = G.opened(d); s.g.executescript("create table if not exists dialog(eid integer, stage text, dialog text, turn integer, q text, key text, subject integer, concept text, fsub text, fcon text, full text); create index if not exists dialog_stage on dialog(stage);"
                                           "create table if not exists composition(eid integer primary key, stage text, q text, key text, reading text, anchor integer, steps text); create index if not exists composition_stage on composition(stage);")
    def close(s):
        for c in (s.c, s.g, s.W.c) if s.W else (): c.close()
        s.W = None
    def art(s, sid):                                 # the number of a thing in the store, or None
        if s.ids is not None: return s.ids.get(sid)
        r = s.c.execute("select id from art where sid = ?", (sid,)).fetchone(); return r[0] if r else None
    def all_ids(s):
        if s.ids is None: s.ids = dict(s.c.execute("select sid, id from art"))
    # ---- 1. the check: nothing is written here
    def plan(s, files):
        kinds = dict(s.c.execute("select name, shape from concept")); wit = dict(s.g.execute("select who, mode from source")); heavy = sum(os.path.getsize(f) for f in files) > 50e6
        if heavy: s.all_ids()
        new = {}; ended = set(); things = set(); gone = set(); texts = {}; cited = {}; held = {}; old = 0; todo = 0  # new: id -> (type, thing) of the events of this batch; texts: thing -> its passages; cited: thing -> the claims that stand on its text
        def alive(t):                                # an event that may be replaced or taken back -> (type, the name of its thing)
            if t in ended: return None
            if t in new: return new[t]
            k = s.W.known(t); return (k[1], s.W.subject(k[0])[1], k[0]) if k and k[2] else None
        def known(t): return (t in things or s.art(t) is not None) and t not in gone
        def passes(t):                               # how many passages the text of a thing has
            if t in texts: return texts[t]
            a = s.art(t); return s.c.execute("select np from art where id = ?", (a,)).fetchone()[0] if a is not None else 0
        name = lambda n_: (s.W.c.execute("select id from event where n = ?", (n_,)).fetchone() or (None,))[0]      # the name of an event by its number, as the books keep it
        def still(db, q, a): return any(name(x) not in ended for x, in db.execute(q, a))      # do the books hold a row that no event of this batch has taken back? q gives the numbers of the events of the rows
        def stood(t):                                # the claims that are alive and stand on the text of a thing
            a = s.art(t); had = [name(n_) for n_, in s.g.execute("select distinct eid from proof where art = ?", (a,))] if a is not None else []
            return [i for i in had + sorted(cited.get(t, ())) if i not in ended]
        def taken(kind, k, id, db=None, q=None, a=()):      # a key that is said once: is it held by an event of this batch that is alive, or by a row of the books that no event of this batch has ended? If not, the event takes it: a key ended above in the batch is free again
            h = held.get((kind, k))
            if (h is not None and h not in ended) or (db is not None and still(db, q, a)): return True
            held[(kind, k)] = id; return False
        for path, n, e in s.events(files):
            bad = lambda why: Bad(f"{path}, line {n}: {why}\n  {json.dumps(e, ensure_ascii=False)[:300]}")
            had = s.W.known(e["id"])
            if had:
                if had[3] != typed.digest(e): raise bad(f"the name «{e['id']}» is taken by another event")
                old += 1; continue                # poured already: it changes nothing
            if e["id"] in new or e["id"] in ended: raise bad(f"the name «{e['id']}» stands twice in this batch")
            todo += 1; r = e.get("record"); t = r["type"] if r else None; tg = None
            if r and r.get("lang", LANG) != LANG: raise bad(f"a record of the language «{r['lang']}»: this store is of the language «{LANG}», and its books keep no language beside a record")
            if e["op"] != "assert":
                tg = alive(e["target"])
                if not tg: raise bad(f"the target «{e['target']}» is not an event that is alive")
                if r and t != tg[0]: raise bad(f"a {tg[0]} is replaced by a {tg[0]}, not by a {t}")
                if r and t in ("thing", "text", "referent") and r["thing"] != tg[1]: raise bad("the record that replaces speaks of the same thing")
                if tg[0] == "thing" and not r:
                    a = s.art(tg[1]); left = s.W.about(tg[1]) if a is not None else []
                    if [i for i in left if i not in ended] or any(v[1] == tg[1] and v[0] != "thing" for k, v in new.items() if k not in ended): raise bad(f"the thing «{tg[1]}» still has knowledge about it: take that back first")
                    if a is not None and still(s.g, "select distinct eid from say where obj = ?", ("#%d" % a,)): raise bad(f"other things lead to the thing «{tg[1]}»: take those claims back first")      # the links to it, and what else names it, are refused by the store of the world, which sees the batch whole
                    if a is not None and still(s.g, "select distinct eid from say where src = ?", (a,)): raise bad(f"a lesson that is alive speaks of the thing «{tg[1]}» (a line of experience, kb/exp.py): take the lesson back first")      # as a dialog that names it holds it: no line of the log is left about a thing that is gone
                    gone.add(tg[1])
                if tg[0] in ("concept", "witness"): raise bad(f"a {tg[0]} is not replaced or taken back: the log of testimonies stands on it")
                if tg[0] == "text":
                    on = stood(tg[1])
                    if on: raise bad(f"{len(on)} claims stand on the text of «{tg[1]}» (the first: «{on[0]}»): take them back first")
                    if not r: texts[tg[1]] = 0
                ended.add(e["target"])
            if not r: new[e["id"]] = (tg[0], tg[1]); ended.add(e["id"]); continue
            if t == "thing":
                if e["op"] == "assert" and known(r["thing"]): raise bad(f"the thing «{r['thing']}» is known already")
                things.add(r["thing"]); gone.discard(r["thing"])
            elif not t in ("concept", "witness", "lesson", "form", "dialog", "construction", "composition", "means") and not known(r["thing"]): raise bad(f"there is no thing «{r['thing']}»")
            if t == "text" and e["op"] == "assert":
                a = s.art(r["thing"])
                if texts.get(r["thing"]) or (a is not None and r["thing"] not in texts and any(i not in ended for i in s.W.about(r["thing"], "text"))): raise bad(f"the thing «{r['thing']}» has a text: replace it")
            if t == "text": texts[r["thing"]] = len(r["passages"])
            if t == "links":
                for x in r["to"]:
                    if not known(x): raise bad(f"there is no thing «{x}»")
            if t == "concept":
                if r["concept"] in kinds: raise bad(f"the concept «{r['concept']}» is known already")
                if r.get("changes"): raise bad(f"the concept «{r['concept']}» changes by succession: the store of the world holds no order of sayings, such a concept is of a talk (docs/own.md)")
                kinds[r["concept"]] = r["kind"]
            if t == "witness":
                if r["witness"] in wit: raise bad(f"the witness «{r['witness']}» is known already")
                if r.get("reference") and "reference" in wit.values(): raise bad("there is a reference witness already")
                wit[r["witness"]] = "reference" if r.get("reference") else "declared" if "p" in r else r.get("measure")
            if t == "claim":
                f = r["concept"]; v = r["value"]
                if f != IS and f not in kinds: raise bad(f"there is no concept «{f}»")
                if r["witness"] not in wit: raise bad(f"there is no witness «{r['witness']}»")
                if "thing" in v and not known(v["thing"]): raise bad(f"there is no thing «{v['thing']}»")
                if f == IS and "text" not in v: raise bad("a mark is a text")
                if f != IS and typed.held(v, kinds[f]) is None: raise bad(f"the concept «{f}» is of the kind «{kinds[f]}»: it does not take a {next(iter(v))}")
                for x in r.get("evidence", ()):
                    if not known(x["thing"]) or x["passage"] >= passes(x["thing"]): raise bad(f"the text of «{x['thing']}» has no passage {x['passage']}")
                    cited.setdefault(x["thing"], set()).add(e["id"])
                m = wit[r["witness"]]
                if f == IS:                      # a mark is not judged: any witness may say it, and it carries no measure
                    if not re.fullmatch(r"\S+", v["text"]) or r["key"] != v["text"] or v["text"] != v["text"].lower() or "p" in r or "way" in r: raise bad("a mark is one word in small letters, as the search keeps it, with no p and no way")
                else:
                    if m == "marks": raise bad(f"the witness «{r['witness']}» says marks only")
                    if (m == "lines") != ("p" in r): raise bad(f"the witness «{r['witness']}» " + ("is measured line by line: the claim carries its p" if m == "lines" else "is not measured line by line: the claim carries no p"))
                    if m == "ways" and "way" not in r: raise bad(f"the witness «{r['witness']}» is measured by its ways: the claim names its way")
            if t == "field":
                for x in r["values"]:
                    if "thing" in x and not known(x["thing"]): raise bad(f"there is no thing «{x['thing']}»")
            if t == "means":
                if r["concept"] not in kinds: raise bad(f"there is no concept «{r['concept']}»")
                if wit.get(r["witness"], "-") in ("-", "marks", "lines"): raise bad(f"«{r['witness']}» is no witness a field can speak by: one that is declared, the reference, one measured as a whole or by its ways (the way is the name of the field)")
            if t == "form":                      # a form of the language is said once; another saying of it replaces the first
                if taken(t, r["surface"], e["id"], s.c, "select distinct eid from form where surface = ?", (r["surface"],)): raise bad(f"the form «{r['surface']}» is said already: replace it")
            if t == "referent":
                a = s.art(r["thing"])
                if taken(t, r["thing"], e["id"], s.c if a is not None else None, "select eid from referent where art = ?", (a,)): raise bad(f"how «{r['thing']}» is pointed at is said already: replace it")
            if t == "construction":              # a run of words is said once; its bonds are concepts of the textbook
                k = (r["lang"], " ".join(r["match"]), json.dumps(r["emit"], ensure_ascii=False))      # a run may be said twice when it means two things: with a bond, and as a noun of a class
                if taken(t, k, e["id"], s.c, "select eid from construction where lang = ? and words = ? and emit = ?", k): raise bad(f"the construction «{k[1]}» with these bonds is said already: replace it")
                for f in r["emit"]:
                    if f not in kinds: raise bad(f"there is no concept «{f}»")
            if t == "composition":
                k = (r["q"], r["stage"])
                if taken(t, k, e["id"], s.g, "select eid from composition where q = ? and stage = ?", k): raise bad("the stage has this question already")
                for x in [r["anchor"]] + [y["thing"] for y in r["steps"] if "thing" in y] if "anchor" in r else []:
                    if not known(x): raise bad(f"there is no thing «{x}»")
                for y in r.get("steps", ()):
                    if y["concept"] not in kinds: raise bad(f"there is no concept «{y['concept']}»")
            if t == "dialog":
                k = (r["dialog"], r["stage"])
                if taken(t, k, e["id"], s.g, "select distinct eid from dialog where dialog = ? and stage = ?", k): raise bad("the stage has this dialog already")
                for x in r["turns"]:
                    if x.get("subject") is not None and not known(x["subject"]): raise bad(f"there is no thing «{x['subject']}»")
                    if x.get("concept") is not None and x["concept"] not in kinds: raise bad(f"there is no concept «{x['concept']}»")
            if t == "lesson":
                k = (r["question"], r["stage"])
                if taken(t, k, e["id"], s.g, "select eid from told where q = ? and stage = ?", k): raise bad("the stage has this question already")      # the lesson this one replaces, or one taken back above, does not stand in its way
            new[e["id"]] = (t, r.get("thing"))
        return todo, old, s.seal                     # seal: the stream that was checked; the store of the world is given the same one, or takes nothing
    # ---- 2. the writing
    def events(s, files):                            # the events of the files, in their order -> (file, line, event); s.seal after the last one: the hash of the name and the digest of every one, in the order read
        h = hashlib.blake2b(digest_size=16)
        for f in files:
            for n, e in typed.read(f, s.held): h.update(e["id"].encode("utf-8") + b"\0" + typed.digest(e)); yield f, n, e
        s.seal = h.digest()
    def held(s, e): return isinstance(e, dict) and isinstance(e.get("id"), str) and typed.same(e, (s.W.known(e["id"]) or (None,) * 4)[3])      # the store of the world took this very event, maybe under an older template: it is read as it is, and a pour stopped on it is finished
    def same(s, files, seal):                        # the files read again for the store of the world: the very stream that was checked, or the store of the world keeps nothing of it
        for _, _, e in s.events(files): yield e
        if s.seal != seal: raise Bad("the files were changed while they were poured: the events read for the store of the world are not the events that were checked")
    def mine(s, b, n0, files):                       # the events of the pour b as the files hold them now, in step with what the store of the world took -> (number, event). The first difference, a missing event or an extra one is refused: a pour is written, and a stopped one finished, by its own events only, in their order
        W = s.W; want = W.c.execute("select n, id, digest from event where n > ? order by n", (n0,)); k = 0
        bad = lambda why: Bad(f"the pour {b}: {why}. Give its own files again, as they were ({W.c.execute('select files from batch where n = ?', (b,)).fetchone()[0]})")
        for f, _, e in s.events(files):
            had = W.known(e["id"])
            if had and had[0] <= n0:                 # known before this pour
                if had[3] != typed.digest(e): raise bad(f"{f}: the event «{e['id']}» was changed")
                continue
            w = want.fetchone()
            if not w: raise bad(f"{f}: the event «{e['id']}» is not of it: the files hold more than the store of the world took")
            if w[1] != e["id"]: raise bad(f"{f}: the event «{e['id']}» stands where the store of the world took «{w[1]}»: the events are in another order, or are not its events")
            if bytes(w[2]) != typed.digest(e): raise bad(f"{f}: the event «{e['id']}» is not what the store of the world took: the file was changed")
            k += 1; yield w[0], e
        w = want.fetchone()
        if w: raise bad(f"these files hold {k} of its events; the next one the store of the world took, «{w[1]}», is not in them")
    def marked(s, b): return [bool(db.execute("select 1 from poured where batch = ?", (b,)).fetchone()) for db in (s.c, s.g)]      # which of the two books hold the pour b: a book takes the mark of a pour in the one transaction that writes the pour into it
    def pour(s, files):                              # one pours at a time, from the check to the last mark: the lock lies beside the store of the world
        s.check(); os.makedirs(s.d, exist_ok=True)   # the look comes first, before the lock: a store that is refused does not get even the file of the lock
        lock = open(s.wp + ".lock", "w")
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError: lock.close(); raise Bad(f"another pour writes into the store of the world {s.wp} now: one pours at a time")
        try:
            if s.W is None: s.open()
            s.run(files)
        finally: fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
    def run(s, files):
        t0 = time.time(); todo, old, seal = s.plan(files)
        print(f"checked {todo + old} events: {todo} to pour, {old} poured already  [{time.time()-t0:.0f} s]", flush=True)
        c = s.c; sizes = lambda: (os.path.getsize(s.d + "/tok.u16") // 2, os.path.getsize(s.d + "/pass.u32") // 8)
        W = s.W; left = W.c.execute("select n, first, tokens, passages, state from batch where state < 2 order by n limit 1").fetchone()      # the store of the world takes the events first, all or none, and writes the pour down with them: the books below are made from what it took
        if left and todo: raise Bad(f"the pour {left[0]} was stopped before its books were made: give its files again first")
        if not left and not todo: return
        if left:
            b, n0, nt, npass = left[:4]
            for _ in s.mine(b, n0, files): pass      # its own files, whole, before anything is done
            if left[4] == 1: return s.again(left, t0)
            if not all(db.execute("select 1 from sqlite_master where name = 'poured'").fetchone() for db in (c, s.g)): raise Bad(f"the pour {b} was stopped by a loader that left no mark of a pour in the books: what they hold of it cannot be told. Pour the events into a new folder")
            m = s.marked(b)
            if all(m): W.c.execute("update batch set state = 1 where n = ?", (b,)); return s.again(left, t0)      # both books took it whole: only the mark of the store of the world was not made
            if any(m): raise Bad(f"the pour {b} was stopped while its books were being written: they hold a part of it. The store of the world is whole; the books of this store are not to be trusted: pour the events into a new folder")
            for f, k in (("tok.u16", 2 * nt), ("sort.u8", nt), ("pass.u32", 8 * npass)):      # the books hold none of it: what it had put at the end of the files of the texts is cut off. A file is cut back, never made longer
                if os.path.getsize(s.d + "/" + f) < k: raise Bad(f"{s.d}/{f} is shorter than it was before the pour {b} ({os.path.getsize(s.d + '/' + f)} bytes of {k}): a part of the texts of this store is lost. Nothing is cut and nothing is added")
            print(f"the pour {b} was stopped: its books are made now", flush=True)
            for f, k in (("tok.u16", 2 * nt), ("sort.u8", nt), ("pass.u32", 8 * npass)): os.truncate(s.d + "/" + f, k)
        else:
            for db in (c, s.g): db.execute("create table if not exists poured(batch integer)"); db.commit()      # the last pour a book took whole
            try: r = W.apply(s.same(files, seal), pour=(", ".join(os.path.basename(f) for f in files), todo) + sizes())
            except world.Refused as x: raise Bad(f"the store of the world refuses: {x}")
            if r["taken"] != todo: raise Bad(f"the store of the world took {r['taken']} events, and {todo} were checked")
            b, n0 = r["batch"], r["first"]           # the pour is known by what the store of the world says it took, in the same transaction
            if os.environ.get("POUR_DIES") == "between": os._exit(9)      # the trial of a pour stopped here (kb/pour_test.py)
        tokenizer(s.d, s.tokp, write=True)           # the store of the world holds the pour: from here tokens are written, and the store says by which tokenizer. A store that had no such record takes the one of this pour
        s.all_ids(); s.left = set()
        s.ntok, s.np = sizes(); s.ft = open(s.d + "/tok.u16", "ab"); s.fp = open(s.d + "/pass.u32", "ab"); s.fs = open(s.d + "/sort.u8", "ab")
        s.say = []; s.proof = []; s.told = []; s.touched = set(); s.relink = set(); s.retitle = False; s.fresh = []; s.dead = []; s.added = 0; s.graphed = False; s.untold = False; s.every = False; s.unfit = False; s.uncomposed = False; s.rekind = False; s.vec = s.vectors()
        try: k = s.books(b, n0, files)
        except BaseException:                        # a file was changed, or the writing failed: the books keep nothing of the pour, and it is finished by its own files (the texts are cut back then)
            c.rollback(); s.g.rollback(); s.ft.close(); s.fp.close(); s.fs.close(); raise
        print(f"written: {k} events, {s.added} passages  [{time.time()-t0:.0f} s]", flush=True)
        W.c.execute("update batch set state = 1 where n = ?", (b,))
        if os.environ.get("POUR_DIES") == "written": os._exit(9)
        s.finish(t0); W.c.execute("update batch set state = 2 where n = ?", (b,))
    def books(s, b, n0, files):                      # every event of the pour is written into the part of the store its record belongs to; each of the two books takes it in one transaction, with the mark of the pour
        W = s.W; c = s.c; k = 0; kinds = dict(c.execute("select name, shape from concept"))
        s.gone = {n for n, in W.c.execute("select n from event where n > ? and type is not null and not live", (n0,))}      # a record that came and was ended in this very pour: nothing of it is written, but a thing (it may come again) and the places of a text
        for n, e in s.mine(b, n0, files):
            r = e.get("record"); k += 1
            if e["op"] != "assert": s.flush(); s.undo(W.known(e["target"])[0])
            if r:
                t = r["type"]; a = s.ids.get(r["thing"]) if "thing" in r else None
                if t == "thing": s.thing(r, a)
                elif n in s.gone:
                    if t == "text": s.text(None, r["passages"], r["sorts"])
                elif t == "text": s.text(a, r["passages"], r["sorts"])
                elif t == "names": pass                  # the book of names is the store of the world
                elif t == "links": s.relink.add(a)
                elif t == "concept":
                    c.execute("insert into concept values (?, ?, 0, 0)", (r["concept"], r["kind"])); kinds[r["concept"]] = r["kind"]; s.graphed = True
                    if r.get("many"): s.g.execute("insert or ignore into many values (?)", (r["concept"],))
                elif t == "witness":
                    mode = "reference" if r.get("reference") else "declared" if "p" in r else r.get("measure"); s.graphed = True
                    s.g.execute("insert into source(who, origin, p, how, mode) values (?, ?, ?, ?, ?)", (r["witness"], r["of"], r.get("p"), r.get("how") or ("declared" if "p" in r else "not checked yet"), mode))
                    s.g.executemany("insert or ignore into exact values (?, ?)", [(r["witness"], w) for w in r.get("exact", ())])      # a way said twice (an event of an older template) is one way
                elif t in ("field", "means"): pass          # a cell of a source and what its name means are of the store of the world alone; the bonds are drawn from them by kb/bonds.py and come back as claims
                elif t == "claim" and "valid" in r: pass      # a claim with a period of validity is of the store of the world alone (kb/world.py, held): the graph holds no time, nothing of it is written into the books
                elif t == "claim":
                    v = r["value"]; o = "#%d" % s.ids[v["thing"]] if "thing" in v else s.G.lit(typed.held(v, kinds.get(r["concept"], "word")))
                    s.proof += [(n, s.ids[x["thing"]], x["passage"]) for x in r.get("evidence", ())]
                    s.say.append((a, r["concept"], o, r["key"], r.get("said", r["key"]) if r["concept"] != IS else "", r["witness"], r["stage"], r.get("sign", 1), r.get("p"), r.get("way"), n)); s.touched.add(a)
                elif t == "form":
                    j_ = lambda x, k: "".join(x.get("agree", {}).get(k, ())) if k == "gender" else ",".join(x.get("agree", {}).get(k, ()))
                    c.executemany("insert into form values (?,?,?,?,?,?)", [(r["surface"], x["use"], x["target"], j_(x, "gender"), j_(x, "number"), n) for x in r["readings"]]); s.unfit = True
                elif t == "referent":
                    g_ = r.get("agree", {}); c.execute("insert or replace into referent values (?,?,?,?,?)", (a, ",".join(r.get("kinds", ())), "".join(g_.get("gender", ())), ",".join(g_.get("number", ())), n)); s.unfit = s.rekind = True
                elif t == "construction": c.execute("insert into construction values (?,?,?,?,?,?)", (n, r["lang"], " ".join(r["match"]), json.dumps(r["emit"], ensure_ascii=False), ",".join(r.get("is", ())), r.get("class"))); s.uncomposed = True
                elif t == "composition":
                    s.g.execute("insert into composition values (?,?,?,?,?,?,?)", (n, r["stage"], r["q"], r["key"], r["reading"], s.ids.get(r.get("anchor")), json.dumps([[y["concept"], s.ids.get(y.get("thing"))] for y in r.get("steps", ())], ensure_ascii=False))); s.uncomposed = True
                elif t == "dialog":
                    fr = lambda x, k: json.dumps(x.get("from", {}).get(k))
                    s.g.executemany("insert into dialog values (?,?,?,?,?,?,?,?,?,?,?)", [(n, r["stage"], r["dialog"], i, x["q"], x["key"], s.ids.get(x.get("subject")), x.get("concept"), fr(x, "subject"), fr(x, "concept"), x.get("full")) for i, x in enumerate(r["turns"])]); s.unfit = True
                elif t == "lesson": s.told.append((r["question"], r.get("key"), r["stage"], n, r.get("verdict")))
                else: raise Bad(f"the loader does not know the record «{t}»")
        s.flush(); s.ft.close(); s.fp.close(); s.fs.close()
        for db in (c, s.g): db.execute("delete from poured"); db.execute("insert into poured values (?)", (b,))
        c.commit()
        if os.environ.get("POUR_DIES") == "half": os._exit(9)      # the trial of a pour stopped between its two books
        s.g.commit(); return k
    def flush(s):
        s.g.executemany("insert into say values (?,?,?,?,?,?,?,?,?,?,?)", s.say); s.say.clear(); s.g.executemany("insert into proof values (?,?,?)", s.proof); s.proof.clear(); s.g.executemany("insert into told values (?,?,?,?,?)", s.told); s.told.clear()
        s.ft.flush(); s.fp.flush(); s.fs.flush()
    def thing(s, r, a):                              # a new thing, or a known thing under a new title, or a thing said again after it was taken back
        title = r["title"]; lab = r.get("label", title); s.retitle = True; num = s.W.c.execute("select num from thing where sid = ?", (r["thing"],)).fetchone()
        if a is None or (num and num[0] != a):
            if num is None: return                   # it came and was taken back in this very pour: it has no number, and nothing of it is written
            s.c.execute("delete from art where id = ?", (a,))      # said again, it has a new number (kb/world.py, put): its row moves there. What spoke of it was taken back before it; what names it follows it (follow)
            if a is not None: s.follow(a, num[0], r["thing"])
            a = num[0]; s.ids[r["thing"]] = a; s.c.execute("insert into art values (?,?,?,?,0,0)", (a, r["thing"], title, lab))
        else: s.c.execute("update art set title = ?, label = ? where id = ?", (title, lab, a))
    def follow(s, old, new, sid):                    # a thing said again in the pour that took it back: what names it by its old number follows it to the new one, as one pour of the same events writes it
        # What names a thing and may outlive it: a dialog, a nested question, a link to it. What speaks of the thing itself, and a claim that leads to it, was taken back before it (plan).
        if s.g.execute("update dialog set subject = ? where subject = ?", (new, old)).rowcount: s.unfit = True
        for eid, an, st in s.g.execute("select eid, anchor, steps from composition").fetchall():
            st = json.loads(st)
            if an != old and all(x != old for _, x in st): continue
            s.g.execute("update composition set anchor = ?, steps = ? where eid = ?", (new if an == old else an, json.dumps([[f, new if x == old else x] for f, x in st], ensure_ascii=False), eid)); s.uncomposed = True
        s.relink |= {s.ids[x] for x, in s.W.c.execute("select distinct src from link where dst = ?", (sid,)) if x in s.ids}      # the links that lead to it are written anew, to its new number
    def text(s, a, passages, sorts):                 # the passages of a thing go to the end of the store; the sort of a word lies at its first token. a None: a text that came and was taken back in this very pour: its passages keep their places (the store of the world numbered them) and are of no thing
        if s.tk is None: s.tk = Tok(s.tokp)
        piece = s.tk.piece; whole = s.whole; p0 = s.np
        for par, so in zip(passages, sorts):
            t = array.array("H"); m = bytearray()
            for x, marks in zip(par, so):
                k = 0
                for pc in PIECE.findall(x):
                    ids = piece(pc); t.extend(ids); b = bytearray(len(ids))
                    if len(pc) > 1 or WORD.match(pc):                     # a word. The store may not hold its letters (a sign it has no token for cuts the word):
                        n = whole.get(pc)                                 # then what is read back is other words, and they have no sort
                        if n is None:
                            n = len(WORD.findall(s.tk.decode(ids)))
                            if len(whole) < 3_000_000: whole[pc] = n
                        if n == 1: b[0] = CODE[marks[k]]
                        else: b[:min(n, len(b))] = b"\x01" * min(n, len(b))
                        k += 1
                    m += b
                t.append(1); m.append(0)
            if s.ntok >= 1 << 32: sys.exit("the store is full: a passage must begin under 2^32 tokens")
            s.fp.write(np.array([s.ntok, DEAD if a is None else a], dtype=np.uint32).tobytes()); t.tofile(s.ft); s.fs.write(m); s.ntok += len(t)
            s.np += 1
            if s.vec: s.fresh.append((s.np - 1, a, " ".join(par)))
            if s.vec and a is None: s.dead.append(s.np - 1)      # it has a row among the vectors too, of nothing (kb/vec.py, move): the rows stay in step with the passages
        if a is not None: s.c.execute("update art set p0 = ?, np = ? where id = ?", (p0, len(passages), a)); s.added += len(passages)
    def vectors(s): return os.path.exists(s.d + "/pvc.i8")
    def undo(s, tn):                                 # what an event wrote is taken out of the books; the event stays in the journal of the store of the world, ended
        t, sid = s.W.subject(tn); a = s.ids.get(sid)
        if t == "thing": s.left.add(sid)
        elif tn in s.gone: pass                      # it was not written (books)
        elif t == "text":
            p0, n = s.c.execute("select p0, np from art where id = ?", (a,)).fetchone(); s.c.execute("update art set p0 = 0, np = 0 where id = ?", (a,)); s.dead += list(range(p0, p0 + n))
        elif t == "links": s.relink.add(a)
        elif t == "claim":
            s.g.execute("delete from say where eid = ?", (tn,)); s.g.execute("delete from proof where eid = ?", (tn,)); s.touched.add(a)
        elif t == "form": s.c.execute("delete from form where eid = ?", (tn,)); s.unfit = True
        elif t == "referent": s.c.execute("delete from referent where eid = ?", (tn,)); s.unfit = s.rekind = True
        elif t == "dialog": s.g.execute("delete from dialog where eid = ?", (tn,)); s.unfit = True
        elif t == "construction": s.c.execute("delete from construction where eid = ?", (tn,)); s.uncomposed = True
        elif t == "composition": s.g.execute("delete from composition where eid = ?", (tn,)); s.uncomposed = True
        elif t == "lesson":
            s.touched |= {x for x, in s.g.execute("select src from say where eid = ?", (tn,))}; s.untold = True
            for tb in ("say", "feel", "told"): s.g.execute(f"delete from {tb} where eid = ?", (tn,))
    def again(s, left, t0):                          # a pour stopped after its books were written and before what depends on them was made: all of that is made anew, from what the store of the world says
        b, n0 = left[0], left[1]; W = s.W.c; d = s.d; print(f"the pour {b} was stopped after its books were written: what depends on them is made anew", flush=True)
        s.all_ids(); types = {t for t, in W.execute("select distinct type from event where n > ?1 or n in (select target from event where n > ?1)", (n0,))}
        if s.vectors() and "text" in types: raise Bad(f"the pour {b} was stopped after its books were written, and the passages found by meaning were not moved with its texts; they cannot be moved now. Take pvc.i8 out of the store, give the files again, then build the passages found by meaning again (kb/vec.py)")
        P = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r+").reshape(-1, 2) if os.path.getsize(d + "/pass.u32") else None
        if P is not None:                            # a passage that is in the files and not in the store of the world was taken back
            there = np.zeros(len(P), bool); there[[i - 1 for i, in W.execute("select id from passage")]] = True; P[~there, 1] = DEAD; P.flush(); del P
        s.relink = {s.ids[x] for x, in W.execute("select thing from event where type = 'links' and thing is not null and (n > ?1 or n in (select target from event where n > ?1))", (n0,)) if x in s.ids}
        s.relink |= {s.ids[x] for x, in W.execute("select distinct src from link where dst in (select sid from thing where ev > ?)", (n0,)) if x in s.ids}      # the links to a thing said again in this pour (follow)
        anew = W.execute("select 1 from event where n > ?1 and type = 'thing' and op = 'assert' and thing in (select thing from event where type = 'thing' and n <= ?1 and n in (select target from event where n > ?1)) limit 1", (n0,)).fetchone()      # a thing known before the pour was said again in it: the dialogs and the nested questions that name it were moved to its new number
        s.left = {x for x, in W.execute("select thing from event where type = 'thing' and n in (select target from event where n > ?)", (n0,))}
        s.touched = {a for a, in s.g.execute("select distinct src from say where eid > ?", (n0,))} | {s.ids[x] for x, in W.execute("select thing from event where type = 'claim' and n in (select target from event where n > ?)", (n0,)) if x in s.ids}
        s.retitle = True; s.added = 1; s.dead = []; s.fresh = []; s.vec = False; s.graphed = bool(types & {"concept", "witness"}); s.untold = s.every = "lesson" in types; s.rekind = bool(types & {"referent", "claim", "lesson", "concept", "witness"}); s.unfit = s.rekind or bool(anew) or bool(types & {"form", "dialog"}); s.uncomposed = bool(anew) or bool(types & {"construction", "composition"})
        s.finish(t0); W.execute("update batch set state = 2 where n = ?", (b,))      # rekind: the bonds may have been judged before the stop, so what they were before the pour is not known: what may have moved them takes the fit of the kinds away
    def ended_things(s):                             # a thing whose event was taken back and not replaced is no thing any more
        gone = [s.ids[x] for x in s.left if x in s.ids and not s.W.c.execute("select 1 from thing where sid = ?", (x,)).fetchone()]
        gone = [a for a in gone if s.c.execute("select 1 from art where id = ?", (a,)).fetchone()]
        s.c.executemany("delete from art where id = ?", [(a,) for a in gone])
        for x in [x for x in s.left if x in s.ids and not s.W.c.execute("select 1 from thing where sid = ?", (x,)).fetchone()]: del s.ids[x]      # a store that pours again knows it no more
        return gone
    # ---- 3. what depends on the new knowledge
    def finish(s, t0):
        c = s.c; d = s.d
        if s.ended_things(): s.retitle = True
        c.commit()
        # What is counted once from the titles is counted again when it is asked next (kb/disk.py). The count of passages
        # of an article stands in that table too, and a text poured or taken back changes it: before, such a pour left
        # the old count in the index, and the count weighs in the choice of a namesake.
        for f in (disk.TITLES if s.retitle else ("tnp.i32",) if s.added or s.dead else ()):
            if os.path.exists(d + "/" + f): os.remove(d + "/" + f)
        if s.dead:
            P = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r+").reshape(-1, 2); P[s.dead, 1] = DEAD; P.flush(); del P
        if s.vec and (s.dead or s.fresh):
            import vec
            vec.move(d, s.fresh, s.dead); print(f"  the passages found by meaning: {sum(x[1] is not None for x in s.fresh)} added, {len(set(s.dead) - {x[0] for x in s.fresh})} taken out")
        s.mend(); N = c.execute("select coalesce(max(id), -1) + 1 from art").fetchone()[0]; have = os.path.exists(d + "/links/off.i64")      # a store of things with no links has the files of the links too, empty: it opens
        if s.relink or not have or os.path.getsize(d + "/links/off.i64") // 8 != N + 1: s.links(N); print(f"  the links between things: those of {len(s.relink)} things written anew  [{time.time()-t0:.0f} s]", flush=True)
        # A lesson taken back takes its lines of experience with it: the things they spoke of are touched (undo), and what a verdict "wrong" weighs is
        # measured anew with every other measure (kb/graph.py, settle). every: the lines are gone from the log and with them the things they spoke of (again).
        # A store that was never measured is measured by its first pour, whatever that holds: a store of one thing has the measures of an empty log, as it has them after any later pour.
        G = s.G
        if s.touched or s.graphed or s.every or not s.g.execute("select 1 from model limit 1").fetchone():
            fit = not s.rekind and any(os.path.lexists(d + "/" + how + f) for f in G.FITS for how in ("",) + G.BESIDE)      # is there a fit of the kinds to keep or to take away?
            s.g.commit()
            if fit: G.keep(s.g)
            every = G.settle(s.g, None if s.every else s.touched); n, k = s.g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
            print(f"  the graph: the bonds of {'every thing' if every else str(len(s.touched)) + ' things'} judged anew; {n} bonds, {k} of them facts  [{time.time()-t0:.0f} s]", flush=True)
            for w, body in s.W.c.execute("select name, body from witness").fetchall():      # a witness measured as a whole that nobody checks says of itself what its event said (the graph keeps no such word: kb/graph.py, settle)
                s.g.execute("update source set how = ? where who = ? and mode is null and total is null and ?1 is not null", (json.loads(body).get("how"), w))
            s.g.commit()
            if fit and G.moved(s.g): s.rekind = s.unfit = True
        if s.untold: print("  a lesson was taken back: fit the reader again (kb/exp.py refit)")
        # What was fitted on what has changed is no more (the header says what each fit stands on). rekind: a referent changed, or the things that have a
        # bond of a concept (BONDS) are not what they were before the bonds were judged: all four files go. A changed form or dialog takes the weights
        # of the working state alone, a changed construction or nested question the reading of nested questions alone.
        # With a file goes what a fit that was stopped left beside it (kb/graph.py, unfit): the next fit would put the old file back.
        if (s.uncomposed or s.rekind) and G.unfit(d, G.FITS[3:]): print("  the reading of nested questions was fitted on what has changed: fit it again (kb/compose.py fit" + (", after kb/session.py fit)" if s.rekind else ")"))
        if s.unfit and G.unfit(d, G.FITS[:3] if s.rekind else G.FITS[:1]): print("  the working state was fitted on what has changed: fit it again (kb/session.py fit)")
    def mend(s):                                     # the three files of the links are one: a stop while the new ones took the places of the old is finished here, a stop before that is undone
        d = s.d + "/links/"; ready = os.path.exists(d + "new")
        for f in disk.LINKS if ready else ():        # how many links a thing has, and the same links read backwards, are of the old three: they go first, and are made again when they are asked next (kb/disk.py)
            if os.path.exists(d + f): os.remove(d + f)
        for f in LINK3:
            if os.path.exists(d + f + ".new"): os.replace(d + f + ".new", d + f) if ready else os.remove(d + f + ".new")
        if ready: os.remove(d + "new")
    def links(s, N):                                 # the links of a thing are what its events that are alive say, added; the rows of the others stay
        d = s.d + "/links/"; have = os.path.exists(d + "off.i64")
        off = np.fromfile(d + "off.i64", np.int64) if have else np.zeros(1, np.int64); dst = np.fromfile(d + "dst.i32", np.int32) if have else np.zeros(0, np.int32); cnt = np.fromfile(d + "cnt.u8", np.uint8) if have else np.zeros(0, np.uint8)
        old = len(off) - 1; m = min(old, N); was = np.diff(off); mine = {}
        for a in s.relink:
            if a >= N: continue
            to = {}
            for x, v in s.W.c.execute("select dst, n from link where src = (select sid from thing where num = ?) order by rowid", (a,)):      # what the events that are alive say, in the order they said it
                b = s.ids[x]
                if b != a: to[b] = to.get(b, 0) + v
            mine[a] = (list(to), [min(v, 255) for v in to.values()])
        ln = np.zeros(N, np.int64); ln[:m] = was[:m]; keep = np.zeros(N, bool); keep[:m] = True
        for a, (bs, _) in mine.items(): ln[a] = len(bs); keep[a] = False
        noff = np.concatenate([[0], np.cumsum(ln)]).astype(np.int64); ndst = np.zeros(int(noff[-1]), np.int32); ncnt = np.zeros(int(noff[-1]), np.uint8)
        there = np.repeat(np.concatenate([keep[:m], np.zeros(old - m, bool)]), was); here = np.repeat(keep, ln); ndst[here] = dst[there]; ncnt[here] = cnt[there]       # the rows that stay
        for a, (bs, vs) in mine.items(): ndst[noff[a]:noff[a + 1]] = bs; ncnt[noff[a]:noff[a + 1]] = vs
        for f, x in zip(LINK3, (noff, ndst, ncnt)): x.tofile(d + f + ".new")
        open(d + "new", "wb").close()                # the three new files are whole: from here the change is finished, not undone (mend)
        if os.environ.get("POUR_DIES") == "links": os.replace(d + LINK3[0] + ".new", d + LINK3[0]); os._exit(9)      # the trial of a pour stopped between the files of the links
        s.mend()
if __name__ == "__main__":
    USAGE = "usage: pour.py data/kb data/tok.json FILE.jsonl [FILE.jsonl ...] | journal"
    if len(sys.argv) < 4 or (sys.argv[3] == "journal" and len(sys.argv) > 4): sys.exit(USAGE)
    if sys.argv[3] == "journal": journal(sys.argv[1])
    else:
        lost = [f for f in sys.argv[3:] if not os.path.isfile(f)]      # the names are checked before the store is looked at
        if lost: sys.exit(f"nothing was poured.\n{lost[0]}: there is no such file of events\n{USAGE}")
        st = Store(sys.argv[1], sys.argv[2])
        try: st.pour(sys.argv[3:])
        except Bad as x:
            left = unfinished(st.wp)                 # did the store of the world take a pour that is not finished?
            sys.exit((f"the store of the world holds the pour {left[0]}, and its books are not finished: it is finished by its own files, given again." if left else "nothing was poured.") + f"\n{x}")
