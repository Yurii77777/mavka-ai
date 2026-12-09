# pour_test.py - the loader is tried on a store of three things: add, pour again, replace, withdraw, the files it must
# refuse, two witnesses that disagree, a value written in two ways, and what the model answers after knowledge is taken back.
# usage: python3 -I kb/pour_test.py data/tok.json
import sys, os, re, json, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import typed
TOK = sys.argv[1]; S = tempfile.mkdtemp(); D = S + "/store"; py = sys.executable
def write(name, evs):
    with open(f"{S}/{name}.jsonl", "w", encoding="utf-8") as f:
        for e in evs: f.write(e)
    return f"{S}/{name}.jsonl"
E = lambda id, rec=None, op="assert", target=None: typed.event(id, "test", rec, op, target, by="tiny_test")
def pour(*files, ok=True):
    r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, *files], capture_output=True, text=True)
    print("   " + (r.stdout + r.stderr).strip().replace("\n", "\n   ")); assert (r.returncode == 0) == ok, r.returncode
    if WORLD: r0 = subprocess.run([py, "-I", HERE + "/pour.py", D0, TOK, *files], capture_output=True, text=True); assert (r0.returncode == 0) == ok, (r0.returncode, r0.stderr); same()
WORLD = bool(os.environ.get("WORLD"))                # WORLD=1: the store of the world takes every pour first (the pointer `world`), and after every pour it must say what the books say
D0 = S + "/before"                                   # the twin: the same files poured with no pointer, by the books of before
if WORLD: os.makedirs(D); open(D + "/world", "w").write("w.sqlite")
def derived(d):                                      # what a pour makes beside the records: the files of the texts, the links, the log of testimonies and what is concluded from it
    import sqlite3, hashlib
    out = {f: hashlib.sha1(open(d + "/" + f, "rb").read()).hexdigest() for f in ("tok.u16", "pass.u32", "sort.u8", "links/off.i64", "links/dst.i32", "links/cnt.u8") if os.path.exists(d + "/" + f)}
    g = sqlite3.connect(d + "/graph.sqlite"); k = sqlite3.connect(d + "/kb.sqlite")
    for t in ("say", "proof", "told", "dialog", "composition", "source", "exact", "edge", "many", "feel"):
        try: out["graph." + t] = sorted(map(repr, g.execute(f"select * from {t}")))
        except sqlite3.OperationalError: pass
    out["concept"] = sorted(map(repr, k.execute("select * from concept"))); return out
def same():
    import sqlite3
    if not os.path.exists(D + "/w.sqlite"): return
    o = sqlite3.connect(D0 + "/kb.sqlite"); nm = sqlite3.connect(D0 + "/links/names.sqlite"); w = sqlite3.connect(D + "/w.sqlite"); j = sqlite3.connect(D0 + "/journal.sqlite")
    a, b = derived(D0), derived(D); assert a == b, [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
    for c, q in ((o, "select id, sid, title, label, p0, np from art order by id"), (nm, "select name, art, n from name order by 1, 2"), (nm, "select key, art, n from sname order by 1, 2"), (o, "select surface, use, target, gender, number from form"),
                 (o, "select art, kinds, gender, number from referent order by art"), (o, "select words, emit, coalesce(kinds, ''), cls from construction order by eid")):
        a = c.execute(q).fetchall(); b = w.execute(q).fetchall(); assert a == b, (q, a, b)
    assert j.execute("select n, id, op, type, state from event order by n").fetchall() == w.execute("select n, id, op, type, live from event order by n").fetchall()
    o.execute("create virtual table temp.fv using fts5vocab(main, f, row)"); w.execute("create virtual table temp.fv using fts5vocab(main, f, row)"); terms = [t for t, in o.execute("select term from temp.fv")]
    assert terms == [t for t, in w.execute("select term from temp.fv")]
    for t in terms:
        q = "select rowid, bm25(f, 4.0, 1.0) from f where f match ? order by 2, 1"; assert o.execute(q, (f'"{t}"',)).fetchall() == w.execute(q, (f'"{t}"',)).fetchall(), t
    SAME.append(len(terms))
SAME = []
T = lambda i: f"t:{i}"
SORT = lambda w: ("y" if 3 <= len(w) <= 4 else "n") if w.isdigit() else "-" if len(w) < 3 else "N" if w[0].isupper() else "w"      # the sorts of the words of a trial text; who writes a real text says them (kb/typed.py)
TX = lambda i, pars: {"type": "text", "thing": T(i), "passages": pars, "sorts": [["".join(SORT(w) for w in re.findall(r"\w+", x)) for x in p] for p in pars]}
def ask(q, live):                                    # what the model answers now: (the key, the level), or None; in a process of its own, as a user asks
    code = "import sys, json; sys.path.insert(0, sys.argv[1]); from kb import KB; r = KB(sys.argv[2], sys.argv[3]).answer(sys.argv[4]); print(json.dumps([r['key'], r['level']] if r else None))"
    env = dict(os.environ, NOREADER="1", NOVEC="1"); env.pop("LIVE", None)
    if live: env["LIVE"] = "1"
    r = subprocess.run([py, "-I", "-c", code, HERE, D, TOK, q], capture_output=True, text=True, env=env); assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])
from common import stems
MARK = stems("збірка")[0]
a = write("a", [
    E("t1", {"type": "thing", "thing": T(1), "title": "Тарас Шевченко", "label": "Тарас Шевченко"}),
    E("t2", {"type": "thing", "thing": T(2), "title": "Моринці", "label": "Моринці"}),
    E("t3", {"type": "thing", "thing": T(3), "title": "Кобзар (збірка)", "label": "Кобзар"}),
    E("x1", TX(1, [["Тарас Шевченко — український поет.", "Народився 1814 року в селі Моринці."], ["Автор збірки «Кобзар»."]])),
    E("x3", TX(3, [["«Кобзар» — збірка віршів Шевченка."]])),
    E("n1", {"type": "names", "thing": T(1), "names": {"шевченко": 5, "кобзар": 1}}),
    E("n3", {"type": "names", "thing": T(3), "names": {"кобзар": 4}}),
    E("l1", {"type": "links", "thing": T(1), "to": {T(2): 1, T(3): 2}}),
    E("l3", {"type": "links", "thing": T(3), "to": {T(1): 1}}),
    E("c1", {"type": "concept", "concept": "дата народження", "kind": "year"}),
    E("c2", {"type": "concept", "concept": "місце народження", "kind": "name"}),
    E("c3", {"type": "concept", "concept": "автор", "kind": "name"}),
    E("w1", {"type": "witness", "witness": "card", "of": "card", "reference": True}),
    E("w2", {"type": "witness", "witness": "lead", "of": "body", "measure": "ways", "exact": ["tpl"]}),
    E("w3", {"type": "witness", "witness": "text", "of": "body", "measure": "lines"}),
    E("w4", {"type": "witness", "witness": "title", "of": "title", "measure": "marks"}),
    E("k1", {"type": "claim", "thing": T(1), "concept": "дата народження", "value": {"text": "1814"}, "key": "1814", "said": "9 березня 1814", "witness": "card", "stage": "school"}),
    E("k2", {"type": "claim", "thing": T(1), "concept": "дата народження", "value": {"text": "1814"}, "key": "1814", "witness": "lead", "way": "tpl", "stage": "school"}),
    E("k3", {"type": "claim", "thing": T(1), "concept": "місце народження", "value": {"thing": T(2)}, "key": "Моринці", "witness": "card", "stage": "school"}),
    E("k4", {"type": "claim", "thing": T(3), "concept": "автор", "value": {"thing": T(1)}, "key": "Тарас Шевченко", "witness": "text", "p": 0.9, "way": "rule", "stage": "school"}),
    E("k5", {"type": "claim", "thing": T(3), "concept": "це", "value": {"text": MARK}, "key": MARK, "witness": "title", "stage": "marks"}),
    E("s1", {"type": "lesson", "question": "Коли народився Тарас Шевченко?", "key": "1814", "stage": "exp:t"}),
])
print("1. the first pour"); pour(a)
Q = "Коли народився Тарас Шевченко?"; r0 = ask(Q, False); r1 = ask(Q, True); print("   the reader:", r0, " the graph:", r1)
assert r0 and r0[0] == "1814" and r1 and r1[0] == "1814"       # the reader finds the year in the text by the sort the teacher gave the word
print("2. the same file again: nothing changes"); pour(a)
b = write("b", [
    E("k1b", {"type": "claim", "thing": T(1), "concept": "дата народження", "value": {"text": "1815"}, "key": "1815", "witness": "card", "stage": "school"}, "replace", "k1"),
    E("x1b", TX(1, [["Тарас Шевченко — поет і художник."]]), "replace", "x1"),
    E("n1b", {"type": "names", "thing": T(1), "names": {"шевченко": 7}}, "replace", "n1"),
    E("l1b", None, "withdraw", "l1"),
    E("t3b", {"type": "thing", "thing": T(3), "title": "Кобзар (книга)", "label": "Кобзар"}, "replace", "t3"),
    E("s1b", None, "withdraw", "s1"),
    E("k4b", None, "withdraw", "k4"),
])
print("3. replace and withdraw"); pour(b)
print("4. refused: a thing that is not there, and nothing is written")
pour(write("c", [E("z1", {"type": "thing", "thing": T(9), "title": "Нове"}), E("z2", {"type": "claim", "thing": T(8), "concept": "автор", "value": {"text": "х"}, "key": "х", "witness": "card", "stage": "school"})]), ok=False)
print("5. refused: a taken name with other words"); pour(write("d", [E("t1", {"type": "thing", "thing": T(1), "title": "Інше"})]), ok=False)
print("6. refused: a thing others lead to is taken back"); pour(write("e", [E("t2w", None, "withdraw", "t2")]), ok=False)
import sqlite3, numpy as np
c = sqlite3.connect(D + "/kb.sqlite"); g = sqlite3.connect(D + "/graph.sqlite"); nm = sqlite3.connect(D + ("/w.sqlite" if WORLD else "/links/names.sqlite")); j = sqlite3.connect(D + ("/w.sqlite" if WORLD else "/journal.sqlite"))      # the names and the journal: the store of the world itself when the pointer names one
cf = sqlite3.connect(D + "/w.sqlite") if WORLD else c      # the search of words: in the store of the world when the pointer names one
print("art", c.execute("select * from art").fetchall())
print("search «поет»", cf.execute("select rowid from f where f match 'поет'").fetchall(), "«народився»", cf.execute("select rowid from f where f match 'народився'").fetchall(), "«книга»", cf.execute("select rowid from f where f match 'title:книга'").fetchall())
print("pass", np.fromfile(D + "/pass.u32", np.uint32).reshape(-1, 2).tolist())
print("name", nm.execute("select * from name order by 1, 2").fetchall(), "sname", nm.execute("select * from sname order by 1, 2").fetchall())
print("links", np.fromfile(D + "/links/off.i64", np.int64).tolist(), np.fromfile(D + "/links/dst.i32", np.int32).tolist(), np.fromfile(D + "/links/cnt.u8", np.uint8).tolist())
print("say", g.execute("select src, concept, obj, key, who, stage, sign, p, way, eid from say order by eid").fetchall())
print("edge", g.execute("select * from edge").fetchall())
print("source", g.execute("select who, origin, p, right, total, mode from source").fetchall(), "told", g.execute("select * from told").fetchall())
print("journal", j.execute("select n, id, op, type, target, live, thing from event" if WORLD else "select n, id, op, type, target, state, by, thing, stage from event").fetchall()); print(j.execute("select * from batch").fetchall())
assert c.execute("select count(*) from art").fetchone()[0] == 3 and not j.execute("select 1 from event where id in ('z1', 'z2', 't2w')").fetchone()
assert nm.execute("select name, art, n from name order by 1, 2").fetchall() == [("кобзар", 2, 4), ("шевченко", 0, 7)]                # names: replaced counts, a name nobody uses left the book
assert np.fromfile(D + "/links/off.i64", np.int64).tolist() == [0, 0, 0, 1] and np.fromfile(D + "/links/dst.i32", np.int32).tolist() == [0]   # links: the withdrawn ones are gone
assert [r[0] for r in g.execute("select key from say where who = 'card' and concept = 'дата народження'")] == ["1815"]                  # a claim replaced
assert not g.execute("select 1 from say where concept = 'автор'").fetchone() and not g.execute("select 1 from told").fetchone()          # a claim and a lesson withdrawn
assert np.fromfile(D + "/pass.u32", np.uint32).reshape(-1, 2)[:2, 1].tolist() == [0xFFFFFFFF] * 2 and c.execute("select p0, np from art where id = 0").fetchone() == (3, 1)   # a text replaced
assert os.path.getsize(D + "/sort.u8") * 2 == os.path.getsize(D + "/tok.u16")                                                         # every token has its byte of the sorts
r0 = ask(Q, False); r1 = ask(Q, True); print("   after the text and the claim were replaced: the reader:", r0, " the graph:", r1)
assert all(not r or r[0] != "1814" for r in (r0, r1))          # the text that said 1814 is gone, and the reader does not say it (the graph of three things has no school: it is checked by its bonds above)
print("7. refused: an event that was replaced already is replaced again (two corrections of one line do not overwrite each other)")
pour(write("f", [E("k1c", {"type": "claim", "thing": T(1), "concept": "дата народження", "value": {"text": "1816"}, "key": "1816", "witness": "card", "stage": "school"}, "replace", "k1")]), ok=False)
print("8. two witnesses that disagree, and one value written in two ways")
pour(write("g", [
    E("w5", {"type": "witness", "witness": "book", "of": "book", "p": 0.9}),
    E("k6", {"type": "claim", "thing": T(1), "concept": "дата народження", "value": {"date": "1814-03-09"}, "key": "9 березня 1814", "witness": "book", "stage": "book", "evidence": [{"thing": T(1), "passage": 0}]}),
]))
rows = dict(g.execute("select key, p from edge where src = 0 and concept = 'дата народження'")); said = sorted(o for o, in g.execute("select distinct obj from say where src = 0 and concept = 'дата народження'"))
print("   bonds:", rows, " values in the log:", said)
assert said == ["1814", "1815"] and len(rows) == 2 and abs(sum(rows.values()) - 1) < 0.5                                               # the date 1814-03-09 and the text "1814" are one value; both values stand, each with its belief
print("9. refused: a number for a year, a passage the text does not have, a text that a claim stands on")
bad = {"type": "claim", "thing": T(1), "concept": "дата народження", "key": "1814", "witness": "book", "stage": "book"}
pour(write("h", [E("k7", {**bad, "value": {"number": "1814"}})]), ok=False)
pour(write("i", [E("k8", {**bad, "value": {"date": "1814"}, "evidence": [{"thing": T(1), "passage": 5}]})]), ok=False)
pour(write("k", [E("x1c", TX(1, [["Тарас Шевченко — поет."]]), "replace", "x1b")]), ok=False)
print("10. the claims are taken back, then the text: the model does not say the old answer by any way")
pour(write("l", [E("k6w", None, "withdraw", "k6"), E("k1w", None, "withdraw", "k1b"), E("k2w", None, "withdraw", "k2"), E("x1w", None, "withdraw", "x1b")]))
r0 = ask(Q, False); r1 = ask(Q, True); print("   the reader:", r0, " the graph:", r1)
assert not g.execute("select 1 from proof").fetchone() and all(not r or r[0] not in ("1814", "1815") for r in (r0, r1))
print("11. a form of the language, how a thing is pointed at, a dialog: poured, replaced, taken back, refused")
c2 = sqlite3.connect(D + "/kb.sqlite"); FM = lambda g: {"type": "form", "lang": "uk", "surface": "її", "readings": [{"use": "possessor", "target": "entity", "agree": {"gender": [g], "number": ["sg"]}}, {"use": "argument", "target": "entity", "agree": {"gender": [g]}}]}
RF = lambda g: {"type": "referent", "thing": T(3), "lang": "uk", "kinds": ["work"], "agree": {"gender": g, "number": ["sg"]}}
DG = lambda n, th: {"type": "dialog", "stage": "dialog-fit", "dialog": n, "turns": [{"q": "Хто написав «Кобзар»?", "key": "Шевченк", "subject": T(3), "concept": "автор", "from": {"subject": "current", "concept": "current"}},
                                                                             {"q": "А де він народився?", "key": "Моринц", "subject": th, "concept": "місце народження", "from": {"subject": [0, "answer"], "concept": "current"}}]}
pour(write("m", [E("f1", FM("m")), E("r3", RF(["m"])), E("d1", DG("d1", T(1)))]))
assert c2.execute("select count(*), min(gender) from form").fetchone() == (2, "m") and c2.execute("select kinds, gender from referent").fetchall() == [("work", "m")]
assert g.execute("select turn, subject, concept, fsub from dialog order by turn").fetchall() == [(0, 2, "автор", '"current"'), (1, 0, "місце народження", '[0, "answer"]')]
pour(write("n", [E("f1b", FM("f"), "replace", "f1"), E("r3b", RF(["m", "f"]), "replace", "r3"), E("d1w", None, "withdraw", "d1")]))
assert c2.execute("select count(*), min(gender) from form").fetchone() == (2, "f") and c2.execute("select gender from referent").fetchall() == [("mf",)] and not g.execute("select 1 from dialog").fetchone()
pour(write("o", [E("f2", FM("f"))]), ok=False); pour(write("p", [E("r4", RF(["f"]))]), ok=False); pour(write("q", [E("d2", DG("d2", "t:99"))]), ok=False)
pour(write("r", [E("r3c", {**RF(["f"]), "thing": T(1)}, "replace", "r3b")]), ok=False)
print("12. a construction of the language and a nested question: poured, replaced, taken back, refused")
CN = lambda e: {"type": "construction", "lang": "uk", "match": ["автора", "*"], "emit": e}
CP = lambda q, th: {"type": "composition", "stage": "composition-fit", "q": q, "reading": "chain", "key": "Моринц", "anchor": T(3), "steps": [{"concept": "автор", "thing": th}, {"concept": "місце народження"}]}
pour(write("s12", [E("z12k1", CN(["автор"])), E("z12n1", CP("Де народився автор «Кобзаря»?", T(1)))]))
assert c2.execute("select words, emit from construction").fetchall() == [("автора *", '["автор"]')]; pour(write("s12b", [E("z12i", {"type": "construction", "lang": "uk", "match": ["фільму", "*"], "emit": [], "is": ["work"]})])); assert c2.execute("select emit, kinds from construction where words = 'фільму *'").fetchall() == [("[]", "work")]
pour(write("s12c", [E("z12j", {"type": "construction", "lang": "uk", "match": ["автора", "*"], "emit": [], "is": ["person"], "class": "автор"})])); assert c2.execute("select count(*), max(cls) from construction where words = 'автора *'").fetchall() == [(2, "автор")] and g.execute("select reading, anchor, steps from composition").fetchall() == [("chain", 2, '[["автор", 0], ["місце народження", null]]')]
pour(write("t12", [E("z12k2", CN(["автор"]))]), ok=False); pour(write("u12", [E("z12k3", {**CN(["автор"]), "match": ["творця", "*"], "emit": ["творець"]})]), ok=False); pour(write("v12", [E("z12n2", CP("Де?", "t:99"))]), ok=False)
pour(write("w12", [E("z12n3", CP("Де народився автор «Кобзаря»?", T(1)))]), ok=False)
pour(write("x12", [E("z12k1b", CN(["автор", "місце народження"]), "replace", "z12k1"), E("z12n1w", None, "withdraw", "z12n1")]))
assert c2.execute("select emit from construction where words = 'автора *' order by emit").fetchall() == [('["автор", "місце народження"]',), ("[]",)] and not g.execute("select 1 from composition").fetchone()
if WORLD:
    print("13. a pour stopped between the store of the world and the books, then given again")
    f = write("y13", [E("t13", {"type": "thing", "thing": T(13), "title": "Канів", "label": "Канів"}), E("x13", TX(13, [["Канів — місто над Дніпром."]])), E("n13", {"type": "names", "thing": T(13), "names": {"канів": 3}})])
    r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, f], capture_output=True, text=True, env=dict(os.environ, POUR_DIES="between")); assert r.returncode == 9
    import sqlite3; w = sqlite3.connect(D + "/w.sqlite"); o = sqlite3.connect(D + "/kb.sqlite")
    assert w.execute("select 1 from thing where sid = ?", (T(13),)).fetchone() and not o.execute("select 1 from art where sid = ?", (T(13),)).fetchone(); w.close(); o.close()
    print("   stopped: the store of the world holds the pour whole, the books hold none of it"); pour(f)
    print("14. a pour stopped after its books were written and before what depends on them was made, then given again")
    f = write("y14", [E("t14", {"type": "thing", "thing": T(14), "title": "Дніпро", "label": "Дніпро"}), E("x14", TX(14, [["Дніпро — річка."]])), E("l14", {"type": "links", "thing": T(14), "to": {T(13): 2, T(3): 1}}),
                      E("l13", {"type": "links", "thing": T(13), "to": {T(14): 1}}), E("k14", {"type": "claim", "thing": T(13), "concept": "місце народження", "value": {"thing": T(14)}, "key": "Дніпро", "witness": "card", "stage": "school"}), E("x13w", None, "withdraw", "x13")])
    r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, f], capture_output=True, text=True, env=dict(os.environ, POUR_DIES="written")); assert r.returncode == 9, (r.returncode, r.stderr)
    pour(f)
if WORLD: print(f"the store of the world said what the books say after each of {len(SAME)} pours (the things, the names and their keys, the forms, the referents, the constructions, the journal, the search of every word: {max(SAME)} words at the most), and beside the records the two loaders made the same files of texts and links, the same log of testimonies and the same conclusions")
import shutil; shutil.rmtree(S); print("pour: the loader holds")
