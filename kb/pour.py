# pour.py - the one way knowledge enters the model. A file of events (kb/typed.py) is poured into the store; nothing
# else writes knowledge into it. New knowledge is added, known knowledge is replaced or taken back, by the same file.
#
# How a file is poured:
#   1. it is read whole and checked: every line is an event of the template, every thing, concept and witness it
#      names is known, no name of an event is taken, every target is alive. One bad line and nothing is written.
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
#
# A store has a file `world`: one line, the path of the store of the world from the folder of the store. A new store gets it (w.sqlite).
#
# What is not undone in place: the tokens of a text taken back stay in tok.u16, unreachable, until the store is built again.
# What the model learned from the texts (the vectors of words, the near words, the reader) is not learned again by
# pouring: it is learned by its own commands, when the texts have changed much.
#
# usage: python3 -I kb/pour.py data/kb data/tok.json FILE.jsonl [FILE.jsonl ...]   pour the files, in this order, as one batch
#        python3 -I kb/pour.py data/kb data/tok.json journal                       what was poured
import sys, os, re, json, time, array, sqlite3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import Tok, PIECE, WORD, L, language
import typed
import disk, world
from typed import IS, Bad
DEAD = 0xFFFFFFFF                                    # the article of a passage that was taken back
LANG = L.__name__.split(".")[-1]                     # the language of the pack this store is built and read with
CODE = {ch: i + 1 for i, ch in enumerate(typed.SORTS)}   # the sort of a word as a byte of sort.u8; 0 - the token does not begin a word
class Store:
    def __init__(s, d, tokp):
        s.d = d; s.tokp = tokp; os.makedirs(d + "/links", exist_ok=True); new = not os.path.exists(d + "/kb.sqlite"); s.W = world.World(disk.world(d, new), write=True); s.c = c = sqlite3.connect(d + "/kb.sqlite")      # the store of the world: the journal of the events, the book of names and the search of words are there, not here
        language(d, write=new)                       # a new store is of the language it is built with; an old one is read with its own
        if new: c.executescript("pragma page_size=8192;")
        elif "sid" not in [r[1] for r in c.execute("pragma table_info(art)")]: sys.exit(f"{d}: this store was built before the template (kb/typed.py); pour into a new folder")
        c.executescript("pragma cache_size=-400000; create table if not exists art(id integer primary key, sid text, title text, label text, p0 integer, np integer);"
                        "create unique index if not exists art_sid on art(sid); create index if not exists art_title on art(title);"
                        "create table if not exists concept(name text primary key, shape text, n integer, told real);")
        stopped = s.W.c.execute("select 1 from batch where state = 0").fetchone()      # a pour stopped while it wrote the texts: their files are cut back to their lengths before it (pour), not judged here
        if not stopped and os.path.exists(d + "/tok.u16") and os.path.getsize(d + "/tok.u16") != 2 * (os.path.getsize(d + "/sort.u8") if os.path.exists(d + "/sort.u8") else 0):
            sys.exit(f"{d}: the texts of this store have no sorts of words (kb/typed.py); pour into a new folder")
        for f in ("tok.u16", "pass.u32", "sort.u8"):
            if not os.path.exists(d + "/" + f): open(d + "/" + f, "wb").close()
        c.executescript("create table if not exists form(surface text, use text, target text, gender text, number text, eid integer); create index if not exists form_s on form(surface);"
                        "create table if not exists construction(eid integer primary key, lang text, words text, emit text);"
                        "create table if not exists referent(art integer primary key, kinds text, gender text, number text, eid integer);")
        import graph as G
        for col in ("kinds", "cls"):
            if not any(r[1] == col for r in c.execute("pragma table_info(construction)")): c.execute(f"alter table construction add column {col} text")
        s.G = G; s.g = G.opened(d); s.g.executescript("create table if not exists dialog(eid integer, stage text, dialog text, turn integer, q text, key text, subject integer, concept text, fsub text, fcon text, full text); create index if not exists dialog_stage on dialog(stage);"
                                           "create table if not exists composition(eid integer primary key, stage text, q text, key text, reading text, anchor integer, steps text); create index if not exists composition_stage on composition(stage);")
        s.ids = None; s.tk = None; s.whole = {}
    def art(s, sid):                                 # the number of a thing in the store, or None
        if s.ids is not None: return s.ids.get(sid)
        r = s.c.execute("select id from art where sid = ?", (sid,)).fetchone(); return r[0] if r else None
    def all_ids(s):
        if s.ids is None: s.ids = dict(s.c.execute("select sid, id from art"))
    def journal(s):
        c = s.W.c
        for n, files, ev, at, st in c.execute("select n, files, events, at, state from batch order by n"): print(f"batch {n} ({at}): {ev} events from {files}" + ("" if st == 2 else "  NOT FINISHED: pour its files again"))
        for t, live, ended in c.execute("select coalesce(type, '-'), sum(live = 1), sum(live = 0) from event where op != 'withdraw' group by 1 order by 1"): print(f"  {t}: {live} alive, {ended} ended")
    # ---- 1. the check: nothing is written here
    def plan(s, files):
        kinds = dict(s.c.execute("select name, shape from concept")); wit = dict(s.g.execute("select who, mode from source")); heavy = sum(os.path.getsize(f) for f in files) > 50e6
        if heavy: s.all_ids()
        new = {}; ended = set(); things = set(); gone = set(); texts = {}; cited = {}; asked = set(); forms = set(); refs = set(); talks = set(); runs = set(); nests = set(); old = 0; todo = 0  # new: id -> (type, thing) of the events of this batch; texts: thing -> its passages; cited: thing -> the claims that stand on its text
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
        for path in files:
            for n, e in typed.read(path):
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
                elif not t in ("concept", "witness", "lesson", "form", "dialog", "construction", "composition") and not known(r["thing"]): raise bad(f"there is no thing «{r['thing']}»")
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
                    if "valid" in r: raise bad("a claim with a period of validity: this store holds no time, such a claim is of the store of kb/world.py")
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
                if t == "form":                      # a form of the language is said once; another saying of it replaces the first
                    k = (r["lang"], r["surface"])
                    if k in forms or (e["op"] == "assert" and still(s.c, "select distinct eid from form where surface = ?", (r["surface"],))): raise bad(f"the form «{r['surface']}» is said already: replace it")
                    forms.add(k)
                if t == "referent":
                    a = s.art(r["thing"])
                    if r["thing"] in refs or (e["op"] == "assert" and a is not None and still(s.c, "select eid from referent where art = ?", (a,))): raise bad(f"how «{r['thing']}» is pointed at is said already: replace it")
                    refs.add(r["thing"])
                if t == "construction":              # a run of words is said once; its bonds are concepts of the textbook
                    k = (r["lang"], " ".join(r["match"]), json.dumps(r["emit"], ensure_ascii=False))      # a run may be said twice when it means two things: with a bond, and as a noun of a class
                    if k in runs or (e["op"] == "assert" and still(s.c, "select eid from construction where lang = ? and words = ? and emit = ?", k)): raise bad(f"the construction «{k[1]}» with these bonds is said already: replace it")
                    runs.add(k)
                    for f in r["emit"]:
                        if f not in kinds: raise bad(f"there is no concept «{f}»")
                if t == "composition":
                    k = (r["q"], r["stage"])
                    if k in nests or (e["op"] == "assert" and still(s.g, "select eid from composition where q = ? and stage = ?", k)): raise bad("the stage has this question already")
                    nests.add(k)
                    for x in [r["anchor"]] + [y["thing"] for y in r["steps"] if "thing" in y] if "anchor" in r else []:
                        if not known(x): raise bad(f"there is no thing «{x}»")
                    for y in r.get("steps", ()):
                        if y["concept"] not in kinds: raise bad(f"there is no concept «{y['concept']}»")
                if t == "dialog":
                    k = (r["dialog"], r["stage"])
                    if k in talks or (e["op"] == "assert" and still(s.g, "select distinct eid from dialog where dialog = ? and stage = ?", k)): raise bad("the stage has this dialog already")
                    talks.add(k)
                    for x in r["turns"]:
                        if x.get("subject") is not None and not known(x["subject"]): raise bad(f"there is no thing «{x['subject']}»")
                        if x.get("concept") is not None and x["concept"] not in kinds: raise bad(f"there is no concept «{x['concept']}»")
                if t == "lesson":
                    k = (r["question"], r["stage"])
                    if k in asked or still(s.g, "select eid from told where q = ? and stage = ?", k): raise bad("the stage has this question already")      # the lesson this one replaces, or one taken back above, does not stand in its way
                    asked.add(k)
                new[e["id"]] = (t, r.get("thing"))
        return todo, old
    # ---- 2. the writing
    def own(s, b, n0, files):                        # a stopped pour is finished by its own files only: the same events, in the same order, as the store of the world took them
        want = [(i, bytes(d)) for i, d in s.W.c.execute("select id, digest from event where n > ? order by n", (n0,))]
        got = [(e["id"], typed.digest(e)) for f in files for _, e in typed.read(f) if (s.W.known(e["id"]) or (0,))[0] > n0]
        if got != want: raise Bad(f"the pour {b} was stopped: give its own files again, as they were ({s.W.c.execute('select files from batch where n = ?', (b,)).fetchone()[0]}); these hold {len(got)} of its {len(want)} events" + ("" if len(got) != len(want) else ", in another order or changed"))
    def partly(s, n0):                               # do the books hold anything of the events after n0? they are written after the store of the world and are not one transaction with it
        W = s.W.c; c = s.c
        if s.g.execute("select 1 from say where eid > ?1 union all select 1 from told where eid > ?1 union all select 1 from dialog where eid > ?1 union all select 1 from composition where eid > ?1 limit 1", (n0,)).fetchone(): return True
        if c.execute("select 1 from form where eid > ?1 union all select 1 from referent where eid > ?1 union all select 1 from construction where eid > ?1 limit 1", (n0,)).fetchone(): return True
        return any(c.execute("select 1 from art where sid = ?", (x,)).fetchone() for x, in W.execute("select thing from event where n > ? and type = 'thing' and live", (n0,)).fetchall()) or any(c.execute("select 1 from concept where name = ?", (x,)).fetchone() for x, in W.execute("select name from concept where ev > ?", (n0,)).fetchall())
    def pour(s, files):
        t0 = time.time(); todo, old = s.plan(files)
        print(f"checked {todo + old} events: {todo} to pour, {old} poured already  [{time.time()-t0:.0f} s]", flush=True)
        c = s.c; sizes = lambda: (os.path.getsize(s.d + "/tok.u16") // 2, os.path.getsize(s.d + "/pass.u32") // 8)
        W = s.W; left = W.c.execute("select n, first, tokens, passages, state from batch where state < 2 order by n limit 1").fetchone()      # the store of the world takes the events first, all or none, and writes the pour down with them: the books below are made from what it took
        if left and todo: raise Bad(f"the pour {left[0]} was stopped before its books were made: give its files again first")
        if not left and not todo: return
        if left and left[4] == 1: s.own(left[0], left[1], files); return s.again(left, t0)
        if left:                                     # stopped before the books were written: what it had put at the end of the files of the texts is cut off, and the books are made now
            b, n0, nt, npass = left[:4]; s.own(b, n0, files)
            if s.partly(n0): raise Bad(f"the pour {b} was stopped while its books were being written: they hold a part of it. The store of the world is whole; the books of this store are not to be trusted: pour the events into a new folder")
            print(f"the pour {b} was stopped: its books are made now", flush=True)
            for f, k in (("tok.u16", 2 * nt), ("sort.u8", nt), ("pass.u32", 8 * npass)): os.truncate(s.d + "/" + f, k)
        else:
            n0 = W.c.execute("select max(n) from event").fetchone()[0] or 0
            try: W.apply((e for f in files for _, e in typed.read(f)), pour=(", ".join(os.path.basename(f) for f in files), todo) + sizes())
            except world.Refused as x: raise Bad(f"the store of the world refuses: {x}")
            b = W.c.execute("select max(n) from batch").fetchone()[0]
            if os.environ.get("POUR_DIES") == "between": os._exit(9)      # the trial of a pour stopped here (kb/pour_test.py)
        s.all_ids(); s.left = set()
        s.ntok, s.np = sizes(); s.ft = open(s.d + "/tok.u16", "ab"); s.fp = open(s.d + "/pass.u32", "ab"); s.fs = open(s.d + "/sort.u8", "ab")
        s.say = []; s.proof = []; s.told = []; s.touched = set(); s.relink = set(); s.retitle = False; s.fresh = []; s.dead = []; s.added = 0; s.graphed = False; s.untold = False; s.every = False; s.unfit = False; s.uncomposed = False; s.vec = s.vectors()
        kinds = dict(c.execute("select name, shape from concept"))
        for path in files:
            for _, e in typed.read(path):
                n, _, _, dg = W.known(e["id"])
                if n <= n0: continue                 # known before this pour
                if dg != typed.digest(e): raise Bad(f"{path}: the event «{e['id']}» is not what the store of the world took: the file was changed while it was poured")
                r = e.get("record")
                if e["op"] != "assert": s.flush(); s.undo(W.known(e["target"])[0])
                if r:
                    t = r["type"]; a = s.ids.get(r["thing"]) if "thing" in r else None
                    if t == "thing": s.thing(r, a)
                    elif t == "text": s.text(a, r["passages"], r["sorts"])
                    elif t == "names": pass                  # the book of names is the store of the world
                    elif t == "links": s.relink.add(a)
                    elif t == "concept":
                        c.execute("insert into concept values (?, ?, 0, 0)", (r["concept"], r["kind"])); kinds[r["concept"]] = r["kind"]; s.graphed = True
                        if r.get("many"): s.g.execute("insert or ignore into many values (?)", (r["concept"],))
                    elif t == "witness":
                        mode = "reference" if r.get("reference") else "declared" if "p" in r else r.get("measure"); s.graphed = True
                        s.g.execute("insert into source(who, origin, p, how, mode) values (?, ?, ?, ?, ?)", (r["witness"], r["of"], r.get("p"), r.get("how") or ("declared" if "p" in r else "not checked yet"), mode))
                        s.g.executemany("insert into exact values (?, ?)", [(r["witness"], w) for w in r.get("exact", ())])
                    elif t == "claim":
                        v = r["value"]; o = "#%d" % s.ids[v["thing"]] if "thing" in v else typed.held(v, kinds.get(r["concept"], "word"))
                        s.proof += [(n, s.ids[x["thing"]], x["passage"]) for x in r.get("evidence", ())]
                        s.say.append((a, r["concept"], o, r["key"], r.get("said", r["key"]) if r["concept"] != IS else "", r["witness"], r["stage"], r.get("sign", 1), r.get("p"), r.get("way"), n)); s.touched.add(a)
                    elif t == "form":
                        j_ = lambda x, k: "".join(x.get("agree", {}).get(k, ())) if k == "gender" else ",".join(x.get("agree", {}).get(k, ()))
                        c.executemany("insert into form values (?,?,?,?,?,?)", [(r["surface"], x["use"], x["target"], j_(x, "gender"), j_(x, "number"), n) for x in r["readings"]]); s.unfit = True
                    elif t == "referent":
                        g_ = r.get("agree", {}); c.execute("insert or replace into referent values (?,?,?,?,?)", (a, ",".join(r.get("kinds", ())), "".join(g_.get("gender", ())), ",".join(g_.get("number", ())), n)); s.unfit = True
                    elif t == "construction": c.execute("insert into construction values (?,?,?,?,?,?)", (n, r["lang"], " ".join(r["match"]), json.dumps(r["emit"], ensure_ascii=False), ",".join(r.get("is", ())), r.get("class"))); s.uncomposed = True
                    elif t == "composition":
                        s.g.execute("insert into composition values (?,?,?,?,?,?,?)", (n, r["stage"], r["q"], r["key"], r["reading"], s.ids.get(r.get("anchor")), json.dumps([[y["concept"], s.ids.get(y.get("thing"))] for y in r.get("steps", ())], ensure_ascii=False))); s.uncomposed = True
                    elif t == "dialog":
                        fr = lambda x, k: json.dumps(x.get("from", {}).get(k))
                        s.g.executemany("insert into dialog values (?,?,?,?,?,?,?,?,?,?,?)", [(n, r["stage"], r["dialog"], i, x["q"], x["key"], s.ids.get(x.get("subject")), x.get("concept"), fr(x, "subject"), fr(x, "concept"), x.get("full")) for i, x in enumerate(r["turns"])]); s.unfit = True
                    elif t == "lesson": s.told.append((r["question"], r.get("key"), r["stage"], n, r.get("verdict")))
                    else: raise Bad(f"the loader does not know the record «{t}»")
        s.flush(); s.ft.close(); s.fp.close(); s.fs.close(); c.commit(); s.g.commit()
        print(f"written: {todo} events, {s.added} passages  [{time.time()-t0:.0f} s]", flush=True)
        W.c.execute("update batch set state = 1 where n = ?", (b,))
        if os.environ.get("POUR_DIES") == "written": os._exit(9)
        s.finish(t0); W.c.execute("update batch set state = 2 where n = ?", (b,))
    def flush(s):
        s.g.executemany("insert into say values (?,?,?,?,?,?,?,?,?,?,?)", s.say); s.say.clear(); s.g.executemany("insert into proof values (?,?,?)", s.proof); s.proof.clear(); s.g.executemany("insert into told values (?,?,?,?,?)", s.told); s.told.clear()
        s.ft.flush(); s.fp.flush(); s.fs.flush()
    def thing(s, r, a):                              # a new thing, or a known thing under a new title
        title = r["title"]; lab = r.get("label", title); s.retitle = True
        if a is None:
            a = s.W.c.execute("select num from thing where sid = ?", (r["thing"],)).fetchone()[0]; s.ids[r["thing"]] = a; s.c.execute("insert into art values (?,?,?,?,0,0)", (a, r["thing"], title, lab))
        else: s.c.execute("update art set title = ?, label = ? where id = ?", (title, lab, a))
    def text(s, a, passages, sorts):                 # the passages of a thing go to the end of the store; the sort of a word lies at its first token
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
            s.fp.write(np.array([s.ntok, a], dtype=np.uint32).tobytes()); t.tofile(s.ft); s.fs.write(m); s.ntok += len(t)
            s.np += 1
            if s.vec: s.fresh.append((s.np - 1, a, " ".join(par)))
        s.c.execute("update art set p0 = ?, np = ? where id = ?", (p0, len(passages), a)); s.added += len(passages)
    def vectors(s): return os.path.exists(s.d + "/pvc.i8")
    def undo(s, tn):                                 # what an event wrote is taken out of the books; the event stays in the journal of the store of the world, ended
        t, sid = s.W.subject(tn); a = s.ids.get(sid)
        if t == "thing": s.left.add(sid)
        elif t == "text":
            p0, n = s.c.execute("select p0, np from art where id = ?", (a,)).fetchone(); s.c.execute("update art set p0 = 0, np = 0 where id = ?", (a,)); s.dead += list(range(p0, p0 + n))
        elif t == "links": s.relink.add(a)
        elif t == "claim":
            s.g.execute("delete from say where eid = ?", (tn,)); s.g.execute("delete from proof where eid = ?", (tn,)); s.touched.add(a)
        elif t == "form": s.c.execute("delete from form where eid = ?", (tn,)); s.unfit = True
        elif t == "referent": s.c.execute("delete from referent where eid = ?", (tn,)); s.unfit = True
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
        s.left = {x for x, in W.execute("select thing from event where type = 'thing' and n in (select target from event where n > ?)", (n0,))}
        s.touched = {a for a, in s.g.execute("select distinct src from say where eid > ?", (n0,))} | {s.ids[x] for x, in W.execute("select thing from event where type = 'claim' and n in (select target from event where n > ?)", (n0,)) if x in s.ids}
        s.retitle = True; s.added = 1; s.dead = []; s.fresh = []; s.vec = False; s.graphed = bool(types & {"concept", "witness"}); s.untold = s.every = "lesson" in types; s.unfit = bool(types & {"form", "referent", "dialog"}); s.uncomposed = bool(types & {"construction", "composition"})
        s.finish(t0); W.execute("update batch set state = 2 where n = ?", (b,))
    def ended_things(s):                             # a thing whose event was taken back and not replaced is no thing any more
        gone = [s.ids[x] for x in s.left if x in s.ids and not s.W.c.execute("select 1 from thing where sid = ?", (x,)).fetchone()]
        gone = [a for a in gone if s.c.execute("select 1 from art where id = ?", (a,)).fetchone()]
        s.c.executemany("delete from art where id = ?", [(a,) for a in gone]); return gone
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
            vec.move(d, s.fresh, s.dead); print(f"  the passages found by meaning: {len(s.fresh)} added, {len(s.dead)} taken out")
        N = c.execute("select coalesce(max(id), -1) + 1 from art").fetchone()[0]; have = os.path.exists(d + "/links/off.i64")
        if s.relink or (have and os.path.getsize(d + "/links/off.i64") // 8 != N + 1): s.links(N); print(f"  the links between things: those of {len(s.relink)} things written anew  [{time.time()-t0:.0f} s]", flush=True)
        if s.touched or s.graphed:
            s.g.commit(); every = s.G.settle(s.g, s.touched); n, k = s.g.execute("select count(*), sum(fact) from edge where concept != ?", (IS,)).fetchone()
            print(f"  the graph: the bonds of {'every thing' if every else str(len(s.touched)) + ' things'} judged anew; {n} bonds, {k} of them facts  [{time.time()-t0:.0f} s]", flush=True)
        if s.untold:                                 # a lesson was taken back, and its lines with it: the bonds that experience spoke of are judged anew
            s.g.commit(); s.G.verdicts(s.g); s.G.bonds(s.g, None if s.every else s.touched | {a for a, in s.g.execute("select distinct src from say where who = 'experience' and sign < 0")})      # every: the lines of the lesson are gone from the log and with them the things they spoke of (again): every bond is judged
            print("  a lesson was taken back: fit the reader again (kb/exp.py refit)")
        if s.uncomposed and os.path.exists(d + "/compose.npz"):     # the constructions or the nested questions changed: what was fitted on them (kb/compose.py) is no more
            os.remove(d + "/compose.npz"); print("  the reading of nested questions was fitted on what has changed: fit it again (kb/compose.py fit)")
        if s.unfit and os.path.exists(d + "/session.npz"):     # the forms, the referents or the dialogs changed: what was fitted on them (kb/session.py) is no more
            os.remove(d + "/session.npz"); print("  the working state was fitted on what has changed: fit it again (kb/session.py fit)")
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
        for f, x in (("off.i64", noff), ("dst.i32", ndst), ("cnt.u8", ncnt)): x.tofile(d + f + ".new")
        for f in ("off.i64", "dst.i32", "cnt.u8"): os.replace(d + f + ".new", d + f)
        for f in disk.LINKS:                         # how many links a thing has, and the same links read backwards, are made again when they are asked next (kb/disk.py)
            if os.path.exists(d + f): os.remove(d + f)
if __name__ == "__main__":
    if len(sys.argv) < 4: sys.exit("usage: pour.py data/kb data/tok.json FILE.jsonl [FILE.jsonl ...] | journal")
    st = Store(sys.argv[1], sys.argv[2])
    if sys.argv[3] == "journal": st.journal()
    else:
        try: st.pour(sys.argv[3:])
        except Bad as x: sys.exit(f"nothing was poured.\n{x}")
