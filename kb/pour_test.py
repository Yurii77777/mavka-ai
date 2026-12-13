# pour_test.py - the loader is tried on a store of three things: add, pour again, replace, withdraw, the files it must
# refuse, two witnesses that disagree, a value written in two ways, and what the model answers after knowledge is taken back.
# Step 29 is the measure of the incremental loader. After every batch the store poured in batches is compared with a store made
# by one pour of the same files, so far, into an empty folder: nothing of the first is copied into the second. Compared: the
# tables of the graph and the things with their numbers, row by row with how many times a row stands (a number to nine places),
# the fingerprint of the whole store (kb/control.py: every part of either store, each one measured), and what the model answers. The lessons are fed by kb/exp.py itself; the
# lines it wrote are written down when it wrote them and given to the second store for the lessons that are alive there.
# usage: python3 -I kb/pour_test.py data/tok.json
import sys, os, re, json, subprocess, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import typed
TOK = sys.argv[1]; S = tempfile.mkdtemp(); D = S + "/store"; py = sys.executable
def write(name, evs):
    with open(f"{S}/{name}.jsonl", "w", encoding="utf-8") as f:
        for e in evs: f.write(e)
    return f"{S}/{name}.jsonl"
E = lambda id, rec=None, op="assert", target=None: typed.event(id, "test", rec, op, target, by="tiny_test")
def pour(*files, ok=True, d=None, dies=None, why=None):      # dies: where the pour is stopped (POUR_DIES); why: words the refusal must hold. A refusal is said by the loader: a traceback is a fault
    r = subprocess.run([py, "-I", HERE + "/pour.py", d or D, TOK, *files], capture_output=True, text=True, env=dict(os.environ, **({"POUR_DIES": dies} if dies else {}))); out = r.stdout + r.stderr
    print("   " + out.strip().replace("\n", "\n   ")); assert r.returncode == (9 if dies else 0 if ok else 1) and "Traceback" not in out and (not why or why in out), (r.returncode, why)
    return out
T = lambda i: f"t:{i}"
SORT = lambda w: ("y" if 3 <= len(w) <= 4 else "n") if w.isdigit() else "-" if len(w) < 3 else "N" if w[0].isupper() else "w"      # the sorts of the words of a trial text; who writes a real text says them (kb/typed.py)
TX = lambda i, pars: {"type": "text", "thing": T(i), "passages": pars, "sorts": [["".join(SORT(w) for w in re.findall(r"\w+", x)) for x in p] for p in pars]}
def ask(q, live, d=None):                                    # what the model answers now: (the key, the level), or None; in a process of its own, as a user asks
    code = "import sys, json; sys.path.insert(0, sys.argv[1]); from kb import KB; r = KB(sys.argv[2], sys.argv[3]).answer(sys.argv[4]); print(json.dumps([r['key'], r['level']] if r else None))"
    env = dict(os.environ, NOREADER="1", NOVEC="1"); env.pop("LIVE", None)
    if live: env["LIVE"] = "1"
    r = subprocess.run([py, "-I", "-c", code, HERE, d or D, TOK, q], capture_output=True, text=True, env=env); assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1])
from common import stems
MARK = stems("збірка")[0]
import sqlite3, fcntl, numpy as np, pour as P
TH = lambda i, title: {"type": "thing", "thing": T(i), "title": title, "label": title}; LS = lambda q, k="x": {"type": "lesson", "question": q, "key": k, "stage": "exp:t"}; FRM = lambda x: {"type": "form", "lang": "uk", "surface": x, "readings": [{"use": "ask", "target": "place"}]}
D2 = S + "/two"; db = lambda f, d=D2: sqlite3.connect(d + "/" + f); one = lambda f, q, a=(), d=D2: (lambda c: (c.execute(q, a).fetchall(), c.close())[0])(db(f, d))
def changed(files, other, at):                       # a pour in this process whose files are another file from their reading number `at` on (1: the check, 2: the store of the world, 3: the books) -> what the loader says
    st = P.Store(D2, TOK); real = typed.read; k = [0]
    def read(path, *a): k[0] += 1; return real(other if k[0] >= at else path, *a)
    typed.read = read
    try: st.pour(files); return None
    except typed.Bad as x: return str(x)
    finally: typed.read = real; st.close()
print("0. a store of one thing with no links opens; the model's own witness says a claim; a thing that comes and goes in one pour; the three readings of the files are one stream; one pours at a time; what a stopped pour left is told exactly")
pour(write("a0", [E("t1", TH(1, "Канів"))]), d=D2); assert sorted(os.listdir(D2 + "/links"))[:3] == ["cnt.u8", "dst.i32", "off.i64"] and np.fromfile(D2 + "/links/off.i64", np.int64).tolist() == [0, 0] and ask("Де Канів?", True, D2) is None      # the files of the links are there, empty, and the store answers
pour(write("b0", [E("w0", {"type": "witness", "witness": typed.OWN[0], "of": "x", "p": 1})]), ok=False, d=D2, why="the model's own")
pour(write("c0", [E("c0", {"type": "concept", "concept": "річка", "kind": "name"}), E("k0", {"type": "claim", "thing": T(1), "concept": "річка", "value": {"text": "Дніпро"}, "key": "Дніпро", "witness": typed.OWN[0], "stage": "hand"})]), d=D2)
assert one("graph.sqlite", "select who, fact from edge where concept = 'річка'") == [(typed.OWN[0], 1)]      # the teacher's word, poured as any other, is a fact
pour(write("d0", [E("t2", TH(2, "Тінь")), E("x2", TX(2, [["Тінь була тут."]])), E("k2", {"type": "claim", "thing": T(2), "concept": "річка", "value": {"text": "Рось"}, "key": "Рось", "witness": typed.OWN[0], "stage": "hand"}), E("k2w", None, "withdraw", "k2"), E("x2w", None, "withdraw", "x2"), E("t2w", None, "withdraw", "t2"),
                  E("t3", TH(3, "Рось")), E("x3", TX(3, [["Рось — річка."]]))]), d=D2)
assert one("kb.sqlite", "select id, sid, p0, np from art order by id") == [(0, T(1), 0, 0), (2, T(3), 1, 1)] and np.fromfile(D2 + "/pass.u32", np.uint32).reshape(-1, 2)[:, 1].tolist() == [0xFFFFFFFF, 2] and one("w.sqlite", "select id, thing from passage") == [(2, T(3))] and not one("graph.sqlite", "select 1 from say where key = 'Рось'")      # nothing of the thing that came and went is in the books; its passage keeps its place, of no thing; its number is not given again
two = write("e0", [E("s1", LS("Де?")), E("s2", LS("Коли?"))]); less = write("e0a", [E("s1", LS("Де?"))]); twice = write("e0b", [E("s1", LS("Де?")), E("s2", LS("Коли?")), E("s2", LS("Коли?"))]); turned = write("e0c", [E("s2", LS("Коли?")), E("s1", LS("Де?"))]); other = write("e0d", [E("s1", LS("Де?")), E("s2", LS("Коли? "))])
assert "were changed" in changed([two], other, 2) and not one("w.sqlite", "select 1 from event where id in ('s1', 's2')")      # the store of the world was given another stream than the one checked: it keeps nothing
for f, why in ((less, "is not in them"), (twice, "more than"), (turned, "another order")):      # the books are given another stream than the store of the world took: a missing event, an extra one, another order. The books keep nothing of the pour, and it is not marked written
    x = changed([two], f, 3) if f == less else changed([f], f, 1); assert x and why in x and "its own files" in x, x
    assert one("w.sqlite", "select state from batch order by n desc limit 1") == [(0,)] and not one("graph.sqlite", "select 1 from told")
pour(two, d=D2); assert one("graph.sqlite", "select q from told order by eid") == [("Де?",), ("Коли?",)] and one("w.sqlite", "select count(*) from batch where state < 2") == [(0,)]      # its own files finish it
lock = open(D2 + "/w.sqlite.lock", "w"); fcntl.flock(lock, fcntl.LOCK_EX); pour(write("f0", [E("t4", TH(4, "Сула"))]), ok=False, d=D2, why="one pours at a time"); lock.close(); assert not one("w.sqlite", "select 1 from event where id = 't4'")
f = write("g0", [E("t1b", TH(1, "Канів (місто)"), "replace", "t1")]); pour(f, d=D2, dies="between"); pour(f, d=D2); assert one("kb.sqlite", "select title from art where id = 0") == [("Канів (місто)",)]      # a thing under a new title, stopped before its books: the books hold none of it, and it is finished (its name was in the books before)
f = write("h0", [E("w9", {"type": "witness", "witness": "book", "of": "book", "p": 0.9})]); pour(f, d=D2); w2 = db("w.sqlite"); w2.execute("update batch set state = 0 where n = (select max(n) from batch)"); w2.commit(); w2.close()      # as if a pour of a witness alone had died after both its books were written and before the store of the world was told
pour(f, d=D2); assert one("w.sqlite", "select count(*) from batch where state < 2") == [(0,)] and one("graph.sqlite", "select count(*) from source where who = 'book'") == [(1,)]      # both books carry its mark: it is known as written, and is finished, not written twice
f = write("i0", [E("t5", TH(5, "Псел")), E("x5", TX(5, [["Псел — річка."]]))]); pour(f, d=D2, dies="between"); keep = open(D2 + "/tok.u16", "rb").read(); os.truncate(D2 + "/tok.u16", len(keep) - 2)
pour(f, ok=False, d=D2, why="shorter"); assert os.path.getsize(D2 + "/tok.u16") == len(keep) - 2; open(D2 + "/tok.u16", "wb").write(keep); pour(f, d=D2)      # a file of the texts shorter than before the pour is a loss, and is not padded; with the file as it was the pour is finished
f = write("j0", [E("l5", {"type": "links", "thing": T(5), "to": {T(1): 2, T(3): 1}})]); pour(f, d=D2, dies="links"); assert os.path.exists(D2 + "/links/new") and os.path.exists(D2 + "/links/dst.i32.new")      # stopped when one of the three files of the links had taken its place
pour(f, d=D2); assert sorted(os.listdir(D2 + "/links")) == ["cnt.u8", "dst.i32", "off.i64"] and np.fromfile(D2 + "/links/off.i64", np.int64).tolist() == [0, 0, 0, 0, 2] and np.fromfile(D2 + "/links/dst.i32", np.int32).tolist() == [0, 2] and np.fromfile(D2 + "/links/cnt.u8", np.uint8).tolist() == [2, 1]
open(D2 + "/links/dst.i32.new", "wb").write(b"junk"); pour(write("k0", [E("l1", {"type": "links", "thing": T(1), "to": {T(5): 1}})]), d=D2); assert np.fromfile(D2 + "/links/dst.i32", np.int32).tolist() == [3, 0, 2]      # new files that were not whole are thrown away
pour(write("l0", [E("fa", FRM("там")), E("fb", FRM("тут"))]), d=D2); pour(write("m0", [E("fa2", FRM("тут"), "replace", "fa")]), ok=False, d=D2, why="said already")      # a form is not replaced by a form that is said already
pour(write("n0", [E("fa3", FRM("там"), "replace", "fa"), E("s3", LS("Хто?")), E("s3b", LS("Хто?", "y"), "replace", "s3"), E("fbw", None, "withdraw", "fb"), E("fb2", FRM("тут"))]), d=D2)      # a key ended above in the batch is free again
assert one("kb.sqlite", "select surface, count(*) from form group by 1 order by 1") == [("там", 1), ("тут", 1)] and one("graph.sqlite", "select right from told where q = 'Хто?'") == [("y",)]
f = write("o0", [E("t6", TH(6, "Ворскла")), E("fc", FRM("де"))]); pour(f, d=D2, dies="half"); pour(f, ok=False, d=D2, why="hold a part of it")      # stopped between the two books: one has its mark, the other has not; the last trial of this store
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
c = sqlite3.connect(D + "/kb.sqlite"); g = sqlite3.connect(D + "/graph.sqlite"); w = sqlite3.connect(D + "/w.sqlite")      # the store of the world: the names, the journal and the search of words are there
print("art", c.execute("select * from art").fetchall())
print("search «поет»", w.execute("select rowid from f where f match 'поет'").fetchall(), "«народився»", w.execute("select rowid from f where f match 'народився'").fetchall(), "«книга»", w.execute("select rowid from f where f match 'title:книга'").fetchall())
print("pass", np.fromfile(D + "/pass.u32", np.uint32).reshape(-1, 2).tolist())
print("name", w.execute("select * from name order by 1, 2").fetchall(), "sname", w.execute("select * from sname order by 1, 2").fetchall())
print("links", np.fromfile(D + "/links/off.i64", np.int64).tolist(), np.fromfile(D + "/links/dst.i32", np.int32).tolist(), np.fromfile(D + "/links/cnt.u8", np.uint8).tolist())
print("say", g.execute("select src, concept, obj, key, who, stage, sign, p, way, eid from say order by eid").fetchall())
print("edge", g.execute("select * from edge").fetchall())
print("source", g.execute("select who, origin, p, right, total, mode from source").fetchall(), "told", g.execute("select * from told").fetchall())
print("journal", w.execute("select n, id, op, type, target, live, thing from event").fetchall()); print(w.execute("select * from batch").fetchall())
assert c.execute("select count(*) from art").fetchone()[0] == 3 and not w.execute("select 1 from event where id in ('z1', 'z2', 't2w')").fetchone()
assert w.execute("select name, art, n from name order by 1, 2").fetchall() == [("кобзар", 2, 4), ("шевченко", 0, 7)]                # names: replaced counts, a name nobody uses left the book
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
before = write("x12", [E("z12k1b", CN(["автор", "місце народження"]), "replace", "z12k1"), E("z12n1w", None, "withdraw", "z12n1")]); pour(before)
assert c2.execute("select emit from construction where words = 'автора *' order by emit").fetchall() == [('["автор", "місце народження"]',), ("[]",)] and not g.execute("select 1 from composition").fetchone()
print("13. a pour stopped between the store of the world and the books, then given again")
f = write("y13", [E("t13", {"type": "thing", "thing": T(13), "title": "Канів", "label": "Канів"}), E("x13", TX(13, [["Канів — місто над Дніпром."]])), E("n13", {"type": "names", "thing": T(13), "names": {"канів": 3}})])
r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, f], capture_output=True, text=True, env=dict(os.environ, POUR_DIES="between")); assert r.returncode == 9
o = sqlite3.connect(D + "/kb.sqlite")
assert w.execute("select 1 from thing where sid = ?", (T(13),)).fetchone() and not o.execute("select 1 from art where sid = ?", (T(13),)).fetchone(); o.close()
r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, before], capture_output=True, text=True); assert r.returncode != 0 and "its own files" in r.stdout + r.stderr, (r.returncode, r.stdout[-300:], r.stderr[-300:])      # a file of an earlier pour does not finish the stopped one
two = write("y13b", [E("x13", TX(13, [["Канів — місто над Дніпром."]])), E("t13", {"type": "thing", "thing": T(13), "title": "Канів", "label": "Канів"}), E("n13", {"type": "names", "thing": T(13), "names": {"канів": 3}})])
r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, two], capture_output=True, text=True); assert r.returncode != 0 and "another order" in r.stdout + r.stderr, (r.returncode, r.stdout[-300:], r.stderr[-300:])      # the same events in another order do not finish it either
open(D + "/tok.u16", "ab").write(b"\0\0")              # as if it had died in the middle of the texts: the files of the texts are of unequal lengths
print("   stopped: the store of the world holds the pour whole, the books hold none of it; a file of another pour and its own events in another order are refused"); pour(f)
print("14. a pour stopped after its books were written and before what depends on them was made, then given again")
f = write("y14", [E("t14", {"type": "thing", "thing": T(14), "title": "Дніпро", "label": "Дніпро"}), E("x14", TX(14, [["Дніпро — річка."]])), E("l14", {"type": "links", "thing": T(14), "to": {T(13): 2, T(3): 1}}),
                  E("l13", {"type": "links", "thing": T(13), "to": {T(14): 1}}), E("k14", {"type": "claim", "thing": T(13), "concept": "місце народження", "value": {"thing": T(14)}, "key": "Дніпро", "witness": "card", "stage": "school"}), E("x13w", None, "withdraw", "x13")])
r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, f], capture_output=True, text=True, env=dict(os.environ, POUR_DIES="written")); assert r.returncode == 9, (r.returncode, r.stderr)
open(D + "/pvc.i8", "wb").close()                      # as if the store had passages found by meaning: they were not moved with the texts of the stopped pour, and it is not finished over them
r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, f], capture_output=True, text=True); assert r.returncode != 0 and "pvc.i8" in r.stdout + r.stderr and w.execute("select state from batch order by n desc limit 1").fetchone() == (1,), (r.returncode, r.stdout[-300:], r.stderr[-300:])
os.remove(D + "/pvc.i8"); pour(f)
print("15. what names a thing holds it; what was taken back above in the batch stands in no way; a lesson is replaced under its question; a record of another language is refused")
A = lambda i: c.execute("select id from art where sid = ?", (T(i),)).fetchone()
pour(write("a15", [E("t20", {"type": "thing", "thing": T(20), "title": "Київ", "label": "Київ"}), E("t21", {"type": "thing", "thing": T(21), "title": "Черкаси", "label": "Черкаси"}), E("l20", {"type": "links", "thing": T(20), "to": {T(21): 2}}),
                  E("k20", {"type": "claim", "thing": T(20), "concept": "місце народження", "value": {"thing": T(21)}, "key": "Черкаси", "witness": "card", "stage": "school"}), E("d20", DG("d20", T(21))),
                  E("n20", {**CP("Де народився автор?", T(21)), "anchor": T(21)}), E("s20", {"type": "lesson", "question": "Де Київ?", "key": "Дніпр", "stage": "exp:t"})]))
for n, evs in (("b15", ["k20", "l20", "n20"]), ("c15", ["k20", "l20", "d20"]), ("d15", ["k20", "d20", "n20"])):      # a dialog, a nested question, a link still name the thing: each is left once, and the thing is not taken back
    pour(write(n, [E(x + n, None, "withdraw", x) for x in evs + ["t21"]]), ok=False)
assert A(21) and not w.execute("select 1 from event where id like '%15'").fetchone()
pour(write("e15", [E(x + "w", None, "withdraw", x) for x in ("k20", "l20", "d20", "n20", "t21")])); assert not A(21) and A(20) and np.fromfile(D + "/links/dst.i32", np.int32).tolist().count(A(20)[0] + 1) == 0
pour(write("f15", [E("s20b", {"type": "lesson", "question": "Де Київ?", "key": "Дніпро", "stage": "exp:t"}, "replace", "s20"), E("z12jw", None, "withdraw", "z12j"), E("z12j2", {"type": "construction", "lang": "uk", "match": ["автора", "*"], "emit": [], "is": ["person"], "class": "автор"})]))
assert g.execute("select right from told where q = 'Де Київ?'").fetchall() == [("Дніпро",)] and c2.execute("select count(*) from construction where words = 'автора *' and emit = '[]'").fetchone() == (1,)
pour(write("g15", [E("f15en", {**FM("f"), "lang": "en", "surface": "her"})]), ok=False)
print("16. a lesson with a line of experience is taken back in a pour stopped after its books were written: the bond that stood on the line is judged anew when the pour is finished")
import graph
a = A(20)[0]; n = w.execute("select n from event where id = 's20b'").fetchone()[0]; g.execute("insert into say values (?,?,?,?,?,?,?,?,?,?,?)", (a, "автор", "x", "X", "x", "experience", "exp:t", 1, None, None, n)); g.commit()
G = graph.opened(D); graph.bonds(G, [a]); G.commit(); G.close(); assert g.execute("select 1 from edge where src = ? and concept = 'автор'", (a,)).fetchone()
f = write("a16", [E("s20w", None, "withdraw", "s20b")])
r = subprocess.run([py, "-I", HERE + "/pour.py", D, TOK, f], capture_output=True, text=True, env=dict(os.environ, POUR_DIES="written")); assert r.returncode == 9, (r.returncode, r.stderr)
assert not g.execute("select 1 from say where eid = ?", (n,)).fetchone() and g.execute("select 1 from edge where src = ? and concept = 'автор'", (a,)).fetchone()
pour(f); assert not g.execute("select 1 from edge where src = ? and concept = 'автор'", (a,)).fetchone()
print("17. two lessons confirm one bond, each with a line of its own: one lesson is taken back, and the bond stands on the line of the other")
pour(write("a17", [E("s30", LS("Де Київ тепер?")), E("s31", LS("Де ж Київ?"))])); n30, n31 = (w.execute("select n from event where id = ?", (x,)).fetchone()[0] for x in ("s30", "s31"))
g.executemany("insert into say values (?,?,?,?,?,?,?,?,?,?,?)", [(a, "автор", "x", "X", "x", "experience", "exp:t", 1, None, None, x) for x in (n30, n31)]); g.commit(); pour(write("b17", [E("s30w", None, "withdraw", "s30")]))
assert g.execute("select eid from say where who = 'experience' and src = ?", (a,)).fetchall() == [(n31,)] and g.execute("select 1 from edge where src = ? and concept = 'автор'", (a,)).fetchone()
print("18. the guards of a store: a text that reads as the number of a thing stays a text; books numbered otherwise than the store of the world, a store of the world that is gone, a file of the texts that is gone, another tokenizer are refused; what is said of a refusal is true; a store that pours again forgets a thing taken back")
D3 = S + "/three"; one3 = lambda f, q, a=(): one(f, q, a, D3); here = lambda id: one3("w.sqlite", "select 1 from event where id = ?", (id,)); CL = lambda id, i, v: E(id, {"type": "claim", "thing": T(i), "concept": "назва", "value": {"text": v}, "key": v, "witness": typed.OWN[0], "stage": "hand"})
def book(sql, f="graph.sqlite"): c_ = db(f, D3); c_.execute(sql); c_.commit(); c_.close()
pour(write("a18", [E("t1", TH(1, "Рим")), E("t2", TH(2, "Київ")), E("x1", TX(1, [["Рим тут."]])), E("c1", {"type": "concept", "concept": "назва", "kind": "name"}), CL("k1", 1, "#1"), CL("k2", 2, "Київ"), E("s1", LS("Де?")), E("s2", LS("Коли?"))]), d=D3)
assert one3("graph.sqlite", "select obj, key from say where src = 0") == [("##1", "#1")] and one3("graph.sqlite", "select dst, key from edge where src = 0 and concept = 'назва'") == [(None, "#1")]      # "#1" was said as a text: it is not the thing 1
assert graph.obj(1, "x") == "#1" and graph.thing("#1") == 1 and graph.obj(None, "#1") == "##1" and graph.thing("##1") is None and graph.obj(None, "##1") == "###1" and graph.thing("#x") is None
f = write("b18", [E("t3", TH(3, "Львів"))]); k1, k2 = (one3("w.sqlite", "select n from event where id = ?", (x,))[0][0] for x in ("k1", "k2"))
for sql in ("update told set eid = eid + 100", f"update say set eid = {k1 + k2} - eid"):      # a lesson under the number of no event; two claims under the numbers of each other. The second run of the same change puts the numbers back
    book(sql); pour(f, ok=False, d=D3, why="otherwise than the store of the world"); assert not here("t3"); book(sql.replace("+", "-"))
for name, why in (("w.sqlite", "is not there"), ("pass.u32", "is not made anew")):      # what is gone is not made anew, empty
    os.rename(D3 + "/" + name, S + "/away"); pour(f, ok=False, d=D3, why=why); assert not os.path.exists(D3 + "/" + name); os.rename(S + "/away", D3 + "/" + name)
tk = json.load(open(TOK, encoding="utf-8")); tk["vocab"][-2:] = tk["vocab"][-2:][::-1]; json.dump(tk, open(S + "/tok2.json", "w", encoding="utf-8"), ensure_ascii=False)
r = subprocess.run([py, "-I", HERE + "/pour.py", D3, S + "/tok2.json", f], capture_output=True, text=True); assert r.returncode != 0 and "tokenizer" in r.stderr and "Traceback" not in r.stderr and not here("t3"), r.stderr
os.remove(D3 + "/tok.sha"); pour(f, d=D3); assert here("t3") and os.path.exists(D3 + "/tok.sha")      # a store built before the tokenizer was written down takes the one of its next pour
f = write("c18", [E("t4", TH(4, "Одеса"))]); pour(f, d=D3, dies="between"); assert "nothing was poured" not in pour(write("d18", [E("t5", TH(5, "Суми"))]), ok=False, d=D3, why="holds the pour 3"); pour(f, d=D3)
pour(write("e18", [E("t9", TH(1, "Інше"))]), ok=False, d=D3, why="nothing was poured")
st = P.Store(D3, TOK); [st.pour([write(n, [e])]) for n, e in (("f18", E("t6", TH(6, "Умань"))), ("g18", E("t6w", None, "withdraw", "t6")), ("h18", E("t6n", TH(6, "Умань"))))]; st.close()
assert one3("kb.sqlite", "select count(*) from art where sid = ?", (T(6),)) == [(1,)]
print("19. passages found by meaning: a text that comes and goes in one pour has its row among the vectors, of nothing, and the rows stay in step with the passages")
n = os.path.getsize(D3 + "/pass.u32") // 8; rs = np.random.RandomState(3); open(D3 + "/vocab.tsv", "w", encoding="utf-8").write("рось\t3\nтут\t2\n"); rs.rand(2, 4).astype(np.float32).tofile(D3 + "/wv.f32"); rs.rand(16, 4).astype(np.float32).tofile(D3 + "/ng.f32")
np.savez(D3 + "/vecmeta.npz", mu=np.zeros(4, np.float32), pc=np.array([1, 0, 0, 0], np.float32), scale=np.float32(100)); pv = rs.randint(-100, 100, (n, 4)).astype(np.int8); pv.tofile(D3 + "/pv.i8"); pv.tofile(D3 + "/pvc.i8")      # an index of two cells, made by hand: every passage in the first
np.eye(2, 4, dtype=np.float32).tofile(D3 + "/cell.f32"); np.array([0, n, n], np.int64).tofile(D3 + "/cstart.i64"); np.arange(n, dtype=np.int32).tofile(D3 + "/crow.i32")
pour(write("a19", [E("t7", TH(7, "Тінь")), E("x7", TX(7, [["Тінь була тут."]])), E("x7w", None, "withdraw", "x7"), E("t8", TH(8, "Рось")), E("x8", TX(8, [["Рось — річка."]])), E("x7b", TX(7, [["Тінь тут."]])), E("x7bw", None, "withdraw", "x7b"), E("t9", TH(9, "Сула")), E("x9", TX(9, [["Сула тече тут."]]))]), d=D3)
pv = np.fromfile(D3 + "/pv.i8", np.int8).reshape(-1, 4); ps = np.fromfile(D3 + "/pass.u32", np.uint32).reshape(-1, 2)[:, 1].tolist()
assert len(pv) == len(ps) == n + 4 and [x == 0xFFFFFFFF for x in ps[n:]] == [True, False, True, False] and not pv[n].any() and pv[n + 1].any() and not pv[n + 2].any() and pv[n + 3].any()
assert sorted(np.fromfile(D3 + "/crow.i32", np.int32).tolist()) == list(range(n)) + [n + 1, n + 3] and len(np.fromfile(D3 + "/pvc.i8", np.int8)) == 4 * (n + 2) and np.fromfile(D3 + "/cstart.i64", np.int64)[-1] == n + 2
import hashlib, shutil
def tiny(name, more=()):                             # a store of one thing with a text, a claim of the teacher and a lesson -> its folder
    d = S + "/" + name; pour(write(name, [E("t1", TH(1, "Рим")), E("x1", TX(1, [["Рим тут."]])), E("c1", {"type": "concept", "concept": "назва", "kind": "name"}), CL("k1", 1, "Рим"), E("s1", LS("Де?")), *more]), d=d); return d
def bk(d, sql, a=(), f="graph.sqlite"): c_ = db(f, d); c_.execute(sql, a); c_.commit(); c_.close()
def files(d): return {os.path.relpath(os.path.join(r, f), d): hashlib.sha256(open(os.path.join(r, f), "rb").read()).hexdigest() for r, _, fs in os.walk(d) for f in fs}      # every file of a store with its digest
W1 = lambda *x: [E(i + "w", None, "withdraw", i) for i in x]; CW = lambda id, i, v, w: E(id, {"type": "claim", "thing": T(i), "concept": "назва", "value": {"text": v}, "key": v, "witness": w, "stage": "hand"})
print("20. a thing that a living lesson speaks of is not taken back: the line of experience about it would be left with no thing; with the lesson taken back above, it goes, and no line of the log is about it")
d = tiny("s20"); bk(d, "insert into say values (0, 'назва', 'рим', 'Рим', 'рим', 'experience', 'exp:t', 1, null, null, ?)", one("w.sqlite", "select n from event where id = 's1'", (), d)[0])
pour(write("b20", W1("k1", "x1", "t1")), ok=False, d=d, why="a lesson that is alive speaks of the thing"); assert one("kb.sqlite", "select count(*) from art", (), d) == [(1,)]
pour(write("c20", W1("s1", "k1", "x1", "t1")), d=d); assert one("kb.sqlite", "select count(*) from art", (), d) == [(0,)] and not one("graph.sqlite", "select 1 from say where src = 0 or obj = '#0'", (), d) and not one("graph.sqlite", "select 1 from edge where src = 0", (), d)
print("21. a claim said by the model's own witness of experience carries the number of the claim: the guard takes it; under the number of a lesson of another stage it is refused")
d = tiny("s21", [CW("k2", 1, "Roma", typed.OWN[1])]); f = write("b21", [E("t2", TH(2, "Київ"))]); pour(f, d=d); bk(d, "update say set eid = (select eid from told) where who = 'experience'"); pour(write("c21", [E("t3", TH(3, "Львів"))]), ok=False, d=d, why="otherwise than the store of the world")
print("22. nothing is written before the guard: a store of the old form (no counter of things, no tokenizer written down) is read by `journal` and refused by a pour with every file as it was, to the byte, and no file made")
d = tiny("s22"); w2 = db("w.sqlite", d); w2.execute("alter table seq drop column thing"); w2.commit(); w2.close(); os.remove(d + "/tok.sha"); f = write("b22", [E("t2", TH(2, "Київ"))]); was = files(d)
r = subprocess.run([py, "-I", HERE + "/pour.py", d, TOK, "journal"], capture_output=True, text=True); assert r.returncode == 0 and "batch 1" in r.stdout and files(d) == was, r.stderr
bk(d, "update told set eid = eid + 100"); was = files(d); pour(f, ok=False, d=d, why="otherwise than the store of the world"); now = files(d); assert now == was, sorted(k for k in set(now) | set(was) if now.get(k) != was.get(k))
bk(d, "update told set eid = eid - 100"); pour(f, d=d); assert one("w.sqlite", "select thing from seq", (), d) == [(2,)] and os.path.exists(d + "/tok.sha")      # with the books as they were, the look passes: then the counter is added and the pour is taken
print("23. a book that is gone or empty is not made anew: the store of the world has events, and the pour is refused; so is a graph made anew, empty, by a reader")
d = tiny("s23"); f = write("b23", [E("t2", TH(2, "Київ"))])
for name in ("graph.sqlite", "kb.sqlite"):
    os.rename(d + "/" + name, S + "/away"); pour(f, ok=False, d=d, why="is not there, or is empty"); assert not os.path.exists(d + "/" + name)
    open(d + "/" + name, "wb").close(); pour(f, ok=False, d=d, why="is not there, or is empty"); assert os.path.getsize(d + "/" + name) == 0; os.remove(d + "/" + name); os.rename(S + "/away", d + "/" + name)
os.rename(d + "/graph.sqlite", S + "/away"); graph.opened(d).close(); was = files(d); pour(f, ok=False, d=d, why="do not hold what the store of the world says"); assert files(d) == was; os.remove(d + "/graph.sqlite"); os.rename(S + "/away", d + "/graph.sqlite"); pour(f, d=d)
print("24. the files of the texts agree with the counter of passages of the store of the world: pass.u32 shorter by one whole row is refused, and the next text is not laid at the number of another")
d = tiny("s24", [E("t2", TH(2, "Київ")), E("x2", TX(2, [["Київ там."]]))]); f = write("b24", [E("t3", TH(3, "Львів")), E("x3", TX(3, [["Львів."]]))]); keep = open(d + "/pass.u32", "rb").read(); os.truncate(d + "/pass.u32", len(keep) - 8)
pour(f, ok=False, d=d, why="a part of the texts is lost"); assert os.path.getsize(d + "/pass.u32") == len(keep) - 8 and not one("w.sqlite", "select 1 from event where id = 't3'", (), d); open(d + "/pass.u32", "wb").write(keep); pour(f, d=d)
print("25. the tokenizer is written down when a pour is taken, not before: not by a pour of known events, not by a refused one; a tokenizer whose token 1 is a word, or that cannot write every text, makes no store")
d = tiny("s25"); a = S + "/s25.jsonl"; os.remove(d + "/tok.sha"); pour(a, d=d); assert not os.path.exists(d + "/tok.sha"); pour(write("b25", [E("z", TH(1, "Інше"))]), ok=False, d=d); assert not os.path.exists(d + "/tok.sha")
pour(write("c25", [E("t2", TH(2, "Київ"))]), d=d); assert os.path.exists(d + "/tok.sha"); tk = json.load(open(TOK, encoding="utf-8")); i = tk["vocab"].index("а"); tk["vocab"][1], tk["vocab"][i] = tk["vocab"][i], tk["vocab"][1]; json.dump(tk, open(S + "/tok3.json", "w", encoding="utf-8"), ensure_ascii=False)
r = subprocess.run([py, "-I", HERE + "/pour.py", S + "/none", S + "/tok3.json", a], capture_output=True, text=True); assert r.returncode != 0 and "the token 1" in r.stderr and "Traceback" not in r.stderr and not os.path.exists(S + "/none"), r.stderr
for tk, why in (({"vocab": ["x", "\n"], "merges": []}, "no token"), ({"vocab": ["x", "\n", "�", "a", "b"], "merges": [["a", "b"]]}, "makes a piece")):      # a tokenizer that cannot write every text the template allows is refused before the store of the world takes an event
    json.dump(tk, open(S + "/tok4.json", "w", encoding="utf-8"), ensure_ascii=False); r = subprocess.run([py, "-I", HERE + "/pour.py", S + "/none", S + "/tok4.json", a], capture_output=True, text=True); assert r.returncode != 0 and why in r.stderr and "Traceback" not in r.stderr and not os.path.exists(S + "/none"), r.stderr
print("26. what was fitted on the kinds of things goes with a changed referent and with a thing that gets or loses a bond of a concept, all of it: the three files of the fit of the working state and the reading of nested questions; a changed form takes the weights of the working state alone; with a file goes what a stopped fit left beside it")
d = tiny("s26"); fit = ("session.npz", "kinds.json", "session-facts.tsv", "compose.npz", ".new.session.npz", ".old.kinds.json", ".none.compose.npz"); mk = lambda: [open(d + "/" + f, "w").close() for f in fit]; there = lambda: [f for f in fit if os.path.exists(d + "/" + f)]
mk(); pour(write("b26", [E("f1", FRM("там"))]), d=d); assert there() == list(fit[1:4] + fit[5:]), there()      # the new weights that waited for their place go with the weights: they were fitted on the old form too
mk(); pour(write("c26", [E("r1", {"type": "referent", "thing": T(1), "lang": "uk", "kinds": ["place"]})]), d=d); assert there() == [], there()
mk(); pour(write("d26", W1("r1")), d=d); assert there() == [], there()
mk(); pour(write("e26", [E("t2", TH(2, "Київ")), E("s2", LS("Коли?")), CL("k1again", 1, "Рим")]), d=d); assert there() == list(fit), there()      # the bonds are judged, and the things that have a bond of a concept are the same: every fit stays
mk(); pour(write("f26", [CL("k2", 2, "Київ")]), d=d); assert there() == [], there()      # a claim gives a thing a bond of a concept: the kinds are counted from that too, and all four go
mk(); pour(write("g26", W1("k2")), d=d); assert there() == [], there()
print("27. the sign is a part of agreement: a witness that affirms what the reference denies is not credited, one that denies it too is; what the reference does not affirm is no true bond for the measure of a verdict")
d = S + "/s27"; os.mkdir(d); G = graph.opened(d); G.executemany("insert into source(who, origin, mode) values (?,?,?)", [("ref", "card", "reference"), ("lead", "body", "ways"), ("src", "src", None)])
SAY = lambda a, o, who, sign=1, way=None: (a, "c", o, o, o, who, "s", sign, None, way, None)
G.executemany("insert into say values (?,?,?,?,?,?,?,?,?,?,?)", [SAY(1, "x", "ref", -1), SAY(2, "y", "ref"), SAY(3, "z", "ref", -1), SAY(1, "x", "lead", 1, "w"), SAY(2, "y", "lead", 1, "w"), SAY(3, "q", "lead", 1, "w"),
                                                                 SAY(1, "x", "src"), SAY(2, "y", "src"), SAY(3, "z", "src", -1), SAY(1, "x", "experience", -1), SAY(2, "y", "experience", -1)]); G.commit()
assert graph.ways(G) == {("lead", "w"): (1, 2)}, graph.ways(G)      # of the three lines of the way: one affirms what the reference denies (a miss), one says what it says (a hit), one says another value than the one it denies (nothing is known: not counted)
graph.weigh(G, "src"); assert G.execute("select right, total from source where who = 'src'").fetchone() == (2, 3) and graph.verdicts(G)[1:] == (1, 1); G.close()
print("28. the fingerprint (kb/control.py) tells apart two stores that differ in the subject or the carry of a dialog, the anchor or a step of a nested question, a label of the books, the way a witness is measured, the tokenizer written down")
import control
f = write("a28", [E("t1", TH(1, "Рим")), E("t2", TH(2, "Київ")), E("c", {"type": "concept", "concept": "c", "kind": "name"}), E("d", {"type": "dialog", "stage": "s", "dialog": "d", "turns": [{"q": "Де?", "key": "Рим", "subject": T(1), "concept": "c", "from": {"subject": "current"}}]}),
                  E("n", {"type": "composition", "stage": "s", "q": "Де?", "reading": "chain", "key": "Рим", "anchor": T(1), "steps": [{"concept": "c", "thing": T(2)}, {"concept": "c"}]})])
A, B = S + "/a28", S + "/b28"; pour(f, d=A); pour(f, d=B); fp = lambda d: {x[0]: x[1:] for x in control.fingerprint(d)}; differ = lambda: sorted(k for k in fp(A) if fp(A)[k] != fp(B)[k]); assert differ() == []
for part, book, sql, back in (("dialog", "graph.sqlite", "update dialog set subject = 1", "update dialog set subject = 0"), ("dialog", "graph.sqlite", "update dialog set fsub = 'null'", "update dialog set fsub = '\"current\"'"), ("composition", "graph.sqlite", "update composition set anchor = 1", "update composition set anchor = 0"),
                              ("composition", "graph.sqlite", "update composition set steps = replace(steps, '1]', '0]')", "update composition set steps = replace(steps, '0]', '1]')"), ("art of the books", "kb.sqlite", "update art set label = 'x' where id = 0", "update art set label = 'Рим' where id = 0"),
                              ("source", "graph.sqlite", "update source set mode = 'x' where who = 'teacher'", "update source set mode = 'declared' where who = 'teacher'")):
    bk(B, sql, f=book); assert differ() == [part], (sql, differ()); bk(B, back, f=book); assert differ() == [], back
open(B + "/tok.sha", "w").write("0\n"); assert differ() == ["tok.sha"]
print("29. after every batch a store poured in batches holds what one pour of the same files into an empty folder holds, row by row: the witnesses, the origins, the bonds, the copies, the extractors, the log, the things and their numbers; and it answers the same")
import collections
D4 = S + "/inc"; BOOKS = (("graph.sqlite", ("source", "origin", "edge", "model", "copies", "extractor", "say", "proof", "exact", "many", "told", "feel", "stageoff", "dialog", "composition")), ("kb.sqlite", ("art",)), ("w.sqlite", ("thing",)))
def tables(d):                                       # the tables of a store, each as its rows with how many times each stands; a number to nine places
    out = {}
    for f, ts in BOOKS:
        c_ = db(f, d)
        for t in ts: out[t] = collections.Counter(tuple(round(x, 9) if isinstance(x, float) else x for x in r) for r in c_.execute(f"select * from {t}"))
        c_.close()
    return out
def same(what, mine, other): odd = sorted(((t, r, mine[t][r], other[t][r]) for t in mine for r in set(mine[t]) | set(other[t]) if mine[t][r] != other[t][r]), key=repr); assert not odd, (what, odd[:8])
def school(d): c_ = db("kb.sqlite", d); c_.executescript("create table if not exists cword(concept text, stem text, w real); create table if not exists wshape(stem text primary key, year real, num real, name_ real, word real); create table if not exists qshape(word text, shape text, p real);"); c_.close()      # a school that learned no word (kb/school.py writes none on so few things): the graph answers a question that names the concept
def written(d):                                      # the lines the lessons of a store wrote (kb/exp.py) -> {the name of a lesson: [(table, the line without the number of the lesson)]}
    name = dict(one("w.sqlite", "select n, id from event where type = 'lesson'", (), d)); out = {}
    for tb in ("say", "feel"):
        for r in one("graph.sqlite", f"select * from {tb}", (), d):
            if r[-1] in name and (tb == "feel" or r[5] == EXP): out.setdefault(name[r[-1]], []).append((tb, r[:-1]))
    return out
def replay(d, L):                                    # the lines of the lessons that are alive in the store d, under the numbers it gave the lessons; then all is measured anew
    alive = dict(one("w.sqlite", "select id, n from event where type = 'lesson' and live", (), d)); rows = [(tb, r + (alive[i],)) for i, ls in sorted(L.items()) if i in alive for tb, r in ls]
    if not rows: return
    G = graph.opened(d)
    for tb, r in rows: G.execute(f"insert into {tb} values ({','.join('?' * len(r))})", r)
    G.commit(); graph.settle(G); G.close()
def asks(d, qs):                                     # what the model with its living graph answers to the questions, in one process -> [(the key, the level) or None]
    code = "import sys, json; sys.path.insert(0, sys.argv[1]); from kb import KB; kb = KB(sys.argv[2], sys.argv[3]); print(json.dumps([(lambda r: r and [r['key'], r['level']])(kb.answer(q)) for q in sys.argv[4:]]))"
    r = subprocess.run([py, "-I", "-c", code, HERE, d, TOK, *qs], capture_output=True, text=True, env=dict(os.environ, NOREADER="1", NOVEC="1", LIVE="1")); assert r.returncode == 0, r.stderr[-600:]
    return json.loads(r.stdout.strip().splitlines()[-1])
CITY = "місто"; TONGUE = "мова"; YEAR = "рік"; AREA = "площа"; SEAT = "столиця"; EXP = typed.OWN[1]; NAMES = ("Альфа", "Бета", "Гама", "Дельта", "Епсилон", "Зета", "Ета", "Тета", "Йота")
KV = lambda i, f, v, key, who, **more: {"type": "claim", "thing": T(i), "concept": f, "value": v, "key": key, "witness": who, "stage": "s", **more}; KC = lambda i, f, v, who, **more: KV(i, f, {"text": v}, v, who, **more); EK = lambda id, *a, **more: E(id, KC(*a, **more))
WT = lambda id, who, of, **more: E(id, {"type": "witness", "witness": who, "of": of, **more}); MK = lambda id, i, v, who: E(id, {"type": "claim", "thing": T(i), "concept": typed.IS, "value": {"text": v}, "key": v, "witness": who, "stage": "marks"}); PF = [{"thing": T(1), "passage": 0}]
QA, QB, QC = (f"Яке місто {NAMES[i]}?" for i in (4, 2, 0)); QS = (QA, QB, QC, f"Яка площа {NAMES[0]}?", f"Яка столиця {NAMES[1]}?", f"Який рік {NAMES[0]}?", f"Яке місто {NAMES[5]}?", f"Яке місто {NAMES[6]}?", f"Яке місто {NAMES[8]}?")
batches = [write("a29", [E("t1", TH(1, NAMES[0]))]),      # a first pour of one thing and nothing else
    write("b29", [E(f"t{i}", TH(i, NAMES[i - 1])) for i in (2, 3, 4, 5, 6, 7, 9)] + [E(f"n{i}", {"type": "names", "thing": T(i), "names": {NAMES[i - 1].lower(): 2}}) for i in (1, 2, 3, 4, 5, 6, 7)] + [E("p1", TX(1, [["Альфа — місто Рим.", "Засноване 1814 року."], ["Площа 1055 гектарів."]]))] + [E(f"p{i}", TX(i, [[f"{NAMES[i - 1]} — місто."]])) for i in (2, 3, 4, 5, 6, 7)] + [
    E("c1", {"type": "concept", "concept": CITY, "kind": "name"}), E("c2", {"type": "concept", "concept": TONGUE, "kind": "name", "many": True}), E("c3", {"type": "concept", "concept": YEAR, "kind": "year"}), E("c4", {"type": "concept", "concept": AREA, "kind": "num"}), E("c5", {"type": "concept", "concept": SEAT, "kind": "name"}),
    WT("w1", "card", "card", reference=True), WT("w2", "lead", "body", measure="ways", exact=["tpl"]), WT("w3", "text", "body", measure="lines"), WT("w4", "book", "book"), WT("w5", "atlas", "atlas"), WT("w6", "title", "title", measure="marks"),
    WT("w7", "tome", "tome", how="a tome of its own"), WT("w8", "scan", "tome", measure="lines"), WT("w9", "copy", "card", measure="ways", exact=["tpl"]),      # tome: measured as a whole, and every claim of it is taken back below; scan reads the origin of tome; copy reads the origin of the reference exactly
    EK("k1", 1, CITY, "Рим", "card"), EK("k2", 2, CITY, "Київ", "card"), EK("k3", 3, CITY, "Львів", "card"), EK("k5", 5, CITY, "Одеса", "card", way="box"),      # the reference may name a way too: its claim is its claim
    EK("l1", 1, CITY, "Рим", "lead", way="tpl"), EK("l2", 2, CITY, "Київ", "lead", way="tpl"), EK("l3", 3, CITY, "Харків", "lead", way="rule"), EK("l4", 3, CITY, "Львів", "lead", way="rule"), EK("x3", 3, CITY, "Львів", "text", p=0.8), EK("x5", 5, CITY, "Одеса", "text", p=0.7),
    EK("b1", 1, CITY, "Рим", "book"), EK("b2", 2, CITY, "Житомир", "book"), EK("b3", 3, CITY, "Львів", "book"), EK("a1", 1, CITY, "Рим", "atlas", stage="atlas"), EK("a2", 2, CITY, "Житомир", "atlas", stage="atlas"), EK("a3", 3, CITY, "Львів", "atlas", stage="atlas"),
    EK("m1", 1, TONGUE, "одна", "card"), EK("m2", 1, TONGUE, "друга", "card"), EK("m3", 1, TONGUE, "одна", "book"), EK("m4", 1, TONGUE, "друга", "book"),
    EK("g1", 1, CITY, "Рим", "tome"), EK("g2", 2, CITY, "Київ", "tome"), EK("g3", 3, CITY, "Харків", "tome"), EK("h1", 6, CITY, "Полтава", "scan", p=0.9), EK("q1", 1, CITY, "Рим", "copy", way="tpl"),
    MK("i1", 1, "перша", "card"), MK("i2", 1, "давня", "card"), MK("i3", 1, "перша", "book"), MK("i4", 1, "давня", "book"), MK("i5", 1, "перша", "title"), MK("i6", 2, "друга", "title"),      # two equal sets of marks, and a mark of one witness
    E("v1", KV(2, SEAT, {"thing": T(1)}, NAMES[0], "card")), E("v2", KV(2, SEAT, {"thing": T(1)}, NAMES[0], "book")), E("v3", KV(3, SEAT, {"thing": T(2)}, NAMES[1], "atlas", stage="atlas")),      # a value that is a thing
    E("y1", KV(1, YEAR, {"date": "1814-03-09"}, "9 березня 1814", "card", evidence=PF)), E("y2", KV(1, YEAR, {"text": "1814"}, "1814", "text", p=0.8, evidence=PF)), E("y3", KV(1, YEAR, {"date": "1815"}, "1815", "book")),      # a date, and claims that stand on a passage
    E("z1", KV(1, AREA, {"number": "1055.50"}, "1055,5", "card", evidence=[{"thing": T(1), "passage": 1}])), E("z2", KV(1, AREA, {"number": "1055.5"}, "1055.5", "book")), E("z3", KV(2, AREA, {"range": ["10", "20"]}, "10–20", "card")), E("z4", KV(2, AREA, {"range": ["10", "20.0"]}, "10..20", "atlas", stage="atlas")),      # a number and a range
    E("lk", {"type": "links", "thing": T(1), "to": {T(2): 1, T(3): 2}}), E("fm", FRM("там")), E("rf", {"type": "referent", "thing": T(2), "lang": "uk", "kinds": ["place"]}), E("cn", {"type": "construction", "lang": "uk", "match": ["столиці", "*"], "emit": [SEAT]}),
    E("dg", {"type": "dialog", "stage": "dialog-fit", "dialog": "d1", "turns": [{"q": QC, "key": "Рим", "subject": T(1), "concept": CITY, "from": {"subject": "current", "concept": "current"}}]}),
    E("cp", {"type": "composition", "stage": "composition-fit", "q": f"Яке місто столиці {NAMES[1]}?", "reading": "chain", "key": "Рим", "anchor": T(2), "steps": [{"concept": SEAT, "thing": T(1)}, {"concept": CITY}]}),      # the links, a form, a referent, a construction, a dialog, a nested question: in the fingerprint
    E("lk9", {"type": "links", "thing": T(3), "to": {T(9): 1, T(2): 1}}), E("dg9", {"type": "dialog", "stage": "dialog-fit", "dialog": "d9", "turns": [{"q": f"Яке місто {NAMES[8]}?", "key": "Ромни", "subject": T(9), "concept": CITY}]}),
    E("cp9", {"type": "composition", "stage": "composition-fit", "q": f"Яке місто столиці {NAMES[8]}?", "reading": "chain", "key": "Ромни", "anchor": T(9), "steps": [{"concept": SEAT, "thing": T(9)}, {"concept": CITY}]}),      # a link to a thing, a dialog and a nested question that name it: the thing is taken back and said again in one pour below (h29), and they follow it to its new number
    EK("e1", 1, CITY, "Рим", EXP), EK("e4", 4, CITY, "Суми", EXP, sign=-1), E("sa", LS(QA, "Миколаїв")), E("sb", LS(QB, "Львів")), E("sc", LS(QC, "Рим"))]),
    write("c29", [EK("k4", 4, CITY, "Суми", "card")]),      # the reference affirms a bond that experience spoke against, and no other measure moves: what a verdict "wrong" weighs does
    write("d29", [EK("h6", 6, TONGUE, "третя", typed.OWN[0])]),      # no measure moves: the bonds of one thing are judged. After it the lessons are fed (kb/exp.py): a line against a bond, two lines for
    write("e29", [E("saw", None, "withdraw", "sa"), E("k2b", KC(2, CITY, "Житомир", "card"), "replace", "k2"), EK("b6", 6, CITY, "Суми", "book"), E("a1w", None, "withdraw", "a1"),
                  E("lkw", None, "withdraw", "lk"), E("rfb", {"type": "referent", "thing": T(2), "lang": "uk", "kinds": ["place", "work"]}, "replace", "rf"), E("dgw", None, "withdraw", "dg"), E("cpw", None, "withdraw", "cp")]),
    write("f29", [E(f"g{i}w", None, "withdraw", f"g{i}") for i in (1, 2, 3)]),      # every claim of a witness measured as a whole is taken back: it is a witness nobody checked again, and its origin is measured no more
    write("g29", [E("n7w", None, "withdraw", "n7"), E("p7w", None, "withdraw", "p7"), E("t7w", None, "withdraw", "t7")]),      # a thing is taken back at the end of a pour ...
    write("h29", [E("t8", TH(8, NAMES[7])), E("t7n", TH(7, NAMES[6])), E("n7n", {"type": "names", "thing": T(7), "names": {NAMES[6].lower(): 2}}), E("p7n", TX(7, [[f"{NAMES[6]} — місто."]])), EK("k7", 7, CITY, "Суми", "card"),      # ... and said again in the next one, after another thing: it takes a new number, as it does where one pour holds both
                  E("t9w", None, "withdraw", "t9"), E("t9n", TH(9, "Йота нова")), E("p9", TX(9, [["Йота нова — місто."]])), EK("k9", 9, CITY, "Ромни", "book")]),      # a thing taken back and said again inside one pour: a new number too, and its row in the books moves
    write("i29", [E("sbw", None, "withdraw", "sb"), EK("k6", 6, CITY, "Суми", "card"), E("e1w", None, "withdraw", "e1")]),
    write("j29", [EK("k9c", 9, CITY, "Ромни", "card")])]      # the reference says what a witness measured as a whole said of one thing: the measure of the witness moves, and with it its bonds of every other thing
WHAT = ("a thing alone", "the things, the witnesses, the claims, the lessons", "a claim of the reference on a bond that experience denied", "a pour that moves no measure, and the lessons fed", "a lesson with a line against a bond taken back, a claim replaced, a claim taken back; links, a dialog, a nested question taken back, a referent replaced",
        "every claim of a witness measured as a whole taken back", "a thing taken back", "the thing said again after another one; a thing taken back and said again in one pour", "a lesson with a line for a bond taken back", "a claim of the reference that moves the measure of a witness, in a pour stopped before the bonds were judged")
L = {}; row = lambda t, w: sorted(r for r in tables(D4)[t] if r[0] == w)
for k, f in enumerate(batches):
    if k == 7: pour(f, d=D4, dies="written")      # stopped after its books were written: the links to the thing said again are written anew when the pour is finished
    if k == 9: pour(f, d=D4, dies="settle")       # stopped when the witnesses were measured and the bonds were not judged yet: a measure moved, and the bonds of the things the pour did not touch are judged too when it is finished
    out = pour(f, d=D4); one_ = S + f"/one{k}"
    if k == 0: school(D4); assert one("graph.sqlite", "select count(*) from model", (), D4) == [(3,)] and one("graph.sqlite", "select q from source where who = ?", (EXP,), D4) == [(1 / 1.5,)]      # a store of one thing is measured: it holds what measuring an empty log gives
    if k == 1:
        assert [r[3:5] for r in row("source", "card")] == [(2, 2)], row("source", "card")      # the reference is checked by the exact way of another origin (lead), not by an exact way of its own origin (copy)
        assert [r[3:5] for r in row("source", "book")] == [(8, 10)], row("source", "book")      # two values of a concept of several values and two marks, the same as the reference says, are four hits of four, not four of eight; of the six other lines four say what the reference says
        assert [r[1:] for r in row("extractor", "text")] == [(CITY, 2, 2, 4), (YEAR, 1, 1, 1)] and [r[1:] for r in row("extractor", "lead:rule")] == [(CITY, 2, 1, 4)], tables(D4)["extractor"]      # the claim of the reference that names a way is seen; a way that read two values where the card gives one said two, one of them right
    if k == 3:
        assert "the bonds of 1 things" in out; r = subprocess.run([py, "-I", HERE + "/exp.py", D4, TOK, "feed", "exp:t"], capture_output=True, text=True, env=dict(os.environ, NOREADER="1", NOVEC="1")); print("   " + (r.stdout + r.stderr).strip().replace("\n", "\n   ")); assert r.returncode == 0 and "Traceback" not in r.stderr
        L = written(D4); assert sorted((i, r[7]) for i, ls in L.items() for tb, r in ls if tb == "say") == [("sa", -1), ("sb", 1), ("sc", 1)], L      # the lines of the witness, written by the feed itself
    pour(*batches[:k + 1], d=one_)
    school(one_)                                  # every part of the fingerprint is there to be measured, in both stores: a part that is in one of them only, or that could not be read, is a difference
    if k >= 3: replay(one_, L)
    same(WHAT[k], tables(D4), tables(one_)); fa, fb = ({x[0]: x[1:] for x in control.fingerprint(d_)} for d_ in (D4, one_)); odd = sorted(x for x in set(fa) | set(fb) if x != "fed" and (fa.get(x) != fb.get(x) or control.lost(fa.get(x)))); assert not odd, (WHAT[k], [(x, fa.get(x), fb.get(x)) for x in odd]); a = asks(D4, QS); assert a == asks(one_, QS), (WHAT[k], a); print("   the same after:", WHAT[k], "| answers:", a)
fits = graph.FITS + (".old.kinds.json", ".new.session.npz"); mk = lambda: [open(D4 + "/" + f, "w").close() for f in fits]; there = lambda: [f for f in fits if os.path.exists(D4 + "/" + f)]; whole = tables(D4)
def stage(cmd, st): r = subprocess.run([py, "-I", HERE + "/graph.py", D4, TOK, cmd, st], capture_output=True, text=True); print("   " + (r.stdout + r.stderr).strip().replace("\n", "\n   ")); assert r.returncode == 0 and "Traceback" not in r.stderr
print("   a stage left out and let back (kb/graph.py off, on): the store holds what the same log measured all anew holds, and what was fitted on the kinds goes by the rule of a pour")
mk(); stage("off", "marks"); assert there() == list(fits) and tables(D4)["edge"] != whole["edge"]; stage("on", "marks"); same("the marks let back", tables(D4), whole)      # the marks are no bond of a concept: every fit stays
stage("off", "atlas"); assert there() == [], there()      # a thing lost its only bond of a concept: all that was fitted on the kinds goes, with what a stopped fit left beside it
bk(one_, "insert into stageoff values ('atlas')"); G = graph.opened(one_); graph.settle(G); G.close(); same("a stage left out", tables(D4), tables(one_))
evs = [[json.loads(l) for l in open(f, encoding="utf-8")] for f in batches]; out_ = {e["id"] for b in evs for e in b if e.get("record", {}).get("stage") == "atlas"}; never = S + "/never"; MEASURED = ("source", "origin", "edge", "model", "copies", "extractor")
pour(*[write(f"n29{k}", [json.dumps(e, ensure_ascii=False) + "\n" for e in b if e["id"] not in out_ and e.get("target") not in out_]) for k, b in enumerate(evs)], d=never); school(never); replay(never, L)
same("a stage left out, and a store that never had it", *({t: tables(d_)[t] for t in MEASURED} for d_ in (D4, never)))      # the testimony of a stage left out measures no witness: every measure and every bond is what a store with no such stage has
stage("on", "atlas"); same("the stage let back", tables(D4), whole)
d = tiny("s29"); stage_ = lambda cmd: subprocess.run([py, "-I", HERE + "/graph.py", d, TOK, cmd, "hand"], capture_output=True, text=True); r = stage_("off"); assert r.returncode == 0 and one("graph.sqlite", "select * from stageoff", (), d) == [("hand",)], r.stderr
pour(write("b29s", W1("k1")), d=d); r = stage_("on"); assert r.returncode == 0 and "left out no more" in r.stdout and not one("graph.sqlite", "select * from stageoff", (), d), r.stderr      # a stage left out whose every claim was taken back since is let back: a later pour under its name is not left out unasked
r = stage_("on"); assert r.returncode == 1 and "there is no stage" in r.stderr; r = stage_("off"); assert r.returncode == 1 and not one("graph.sqlite", "select * from stageoff", (), d)
print("30. the words of a command are checked before anything is opened: a command with a word missing, a command nobody knows, a file of events that is not there say how they are used and fail; nothing is made")
d = S + "/s30"; os.mkdir(d)
for args in (["off"], ["on"], ["show"], ["why"], ["settle", "x"], ["grow"], []):
    r = subprocess.run([py, "-I", HERE + "/graph.py", d, TOK, *args], capture_output=True, text=True); assert r.returncode == 1 and "usage" in r.stderr and "Traceback" not in r.stderr and os.listdir(d) == [], (args, r.stderr)
r = subprocess.run([py, "-I", HERE + "/graph.py", d, TOK, "stages"], capture_output=True, text=True); assert r.returncode == 1 and "there is no graph here" in r.stderr and os.listdir(d) == [], r.stderr      # a command that reads makes no graph
for args in ([S + "/none.jsonl"], ["journal", "x"], []):
    r = subprocess.run([py, "-I", HERE + "/pour.py", S + "/s30b", TOK, *args], capture_output=True, text=True); assert r.returncode == 1 and "usage" in r.stderr and "Traceback" not in r.stderr and not os.path.exists(S + "/s30b"), (args, r.stderr)
print("31. a witness that names one exact way twice and a reliability below the least of the template are refused; a store that took such a witness under an older template, and stopped on it, finishes its pour; the event is known when it is poured again")
d = S + "/s31"; f = write("a31", [WT("w", "lead", "body", measure="ways", exact=["x", "x"])]); pour(f, ok=False, d=d, why="each once")
pour(write("b31", [E("t1", TH(1, NAMES[0])), E("c1", {"type": "concept", "concept": CITY, "kind": "name", "many": True}), WT("w", "text", "body", measure="lines"), EK("k1", 1, CITY, "Рим", "text", p=1e-310)]), ok=False, d=d, why="p lies between"); assert not one("w.sqlite", "select 1 from event", (), d)
old = "import sys; sys.path.insert(0, sys.argv[1]); import typed, pour; typed.check = lambda e: None; pour.Store(sys.argv[2], sys.argv[3]).pour(sys.argv[4:])"      # a loader of the older template: it takes the witness
r = subprocess.run([py, "-I", "-c", old, HERE, d, TOK, f], capture_output=True, text=True, env=dict(os.environ, POUR_DIES="between")); assert r.returncode == 9 and one("w.sqlite", "select state from batch", (), d) == [(0,)], r.stderr
pour(f, d=d); assert one("graph.sqlite", "select * from exact", (), d) == [("lead", "x")] and one("w.sqlite", "select state from batch", (), d) == [(2,)]
pour(f, write("c31", [E("t1", TH(1, NAMES[0]))]), d=d); assert one("kb.sqlite", "select count(*) from art", (), d) == [(1,)]      # known already beside a new event: the store of the world counts it as known
print("32. a claim with a period of validity is kept by the store of the world alone: nothing of it in the graph; the next pour and its withdrawal pass")
d = S + "/s32"; pour(write("a32", [E("t1", TH(1, NAMES[0])), E("c1", {"type": "concept", "concept": CITY, "kind": "name"}), WT("w", "text", "body", measure="lines"), EK("k1", 1, CITY, "Рим", "text", p=0.9, valid={"from": "1991-12-05", "to": "1994-07-19"})]), d=d)
assert one("w.sqlite", "select valid_from, valid_to from claim", (), d) == [("1991-12-05", "1994-07-19")] and one("graph.sqlite", "select count(*) from say", (), d) == [(0,)]
pour(write("b32", [EK("k2", 1, CITY, "Рим", "text", p=0.9)]), d=d); assert one("graph.sqlite", "select count(*) from say", (), d) == [(1,)]      # a claim of no period beside it: the look at the store passes, the graph takes this one
pour(write("c32", [E("k1/w", None, "withdraw", "k1")]), d=d); assert one("w.sqlite", "select count(*), count(valid_from) from claim", (), d) == [(1, 0)] and one("graph.sqlite", "select count(*) from say", (), d) == [(1,)]
print("33. a cell of a source and what its name means are kept by the store of the world; the bonds are drawn by kb/bonds.py and come as claims; a line of meaning taken back takes its claims back, said again it says them again")
d = S + "/s33"; FD = lambda i, th, f, vals: E(f"f#{i}", {"type": "field", "thing": T(th), "card": "Person", "field": f, "raw": "raw", "values": vals}); MN = lambda id, f, c_: E(id, {"type": "means", "field": f, "concept": c_, "witness": "card", "stage": "cells"})
def bonds(d, n):
    o = f"{S}/bonds{n}.jsonl"; r = subprocess.run([py, "-I", HERE + "/bonds.py", d, o], capture_output=True, text=True); print("   " + (r.stdout + r.stderr).strip().replace("\n", "\n   ")); assert r.returncode == 0, r.stderr
    return o
pour(write("a33", [E("t1", TH(1, NAMES[0])), E("t2", TH(2, NAMES[1])), E("c1", {"type": "concept", "concept": CITY, "kind": "name"}), E("c2", {"type": "concept", "concept": "born", "kind": "year"}), WT("w", "card", "card", reference=True),
                   FD(1, 1, "birth", [{"said": "9 March 1814", "date": "1814-03-09", "number": "9"}, {"said": NAMES[1], "thing": T(2)}]), FD(2, 1, "picture", [{"said": "x.jpg"}]), MN("m1", "birth", CITY), MN("m2", "birth", "born")]), d=d)
assert one("w.sqlite", "select type, count(*) from other group by 1 order by 1", (), d) == [("field", 2), ("means", 2)] and one("graph.sqlite", "select count(*) from say", (), d) == [(0,)]
pour(write("b33", [FD(3, 1, "birth", [{"said": "x", "thing": T(9)}])]), ok=False, d=d, why="there is no thing"); pour(write("c33", [MN("m3", "birth", "none")]), ok=False, d=d, why="there is no concept"); pour(write("d33", [MN("m3", "birth", CITY).replace('"card"', '"nobody"')]), ok=False, d=d, why="is no witness")
pour(bonds(d, 1), d=d); assert sorted(one("graph.sqlite", "select src, concept, obj, key, who, stage from say", (), d)) == sorted([(0, CITY, "#1", NAMES[1], "card", "cells"), (0, "born", "1814", "1814", "card", "cells")])
assert open(bonds(d, 2)).read() == ""                # drawn again: nothing to say, nothing to take back
pour(write("e33", [E("m1/w", None, "withdraw", "m1")]), d=d); f = bonds(d, 3); assert open(f).read().count('"withdraw"') == 1; pour(f, d=d); assert one("graph.sqlite", "select concept from say", (), d) == [("born",)]
pour(write("f33", [MN("m1b", "birth", CITY)]), d=d); f = bonds(d, 4); assert '/again2"' in open(f).read(); pour(f, d=d); assert one("graph.sqlite", "select count(*) from say", (), d) == [(2,)] and one("w.sqlite", "select count(*) from claim", (), d) == [(2,)]
assert open(bonds(d, 6)).read() == ""; pour(write("g33", [E("f1/w", None, "withdraw", "f#1")]), d=d); f = bonds(d, 5); assert open(f).read().count('"withdraw"') == 2; pour(f, d=d); assert one("graph.sqlite", "select count(*) from say", (), d) == [(0,)]      # the cell is gone: so are its claims
print("34. copies, cycles and unresolved qualifications in a store of independent catalogues")
d = S + "/s34"
events = [E("c", dict(type="concept", concept="harvest", kind="year"))]
for i in range(6):
    events.append(E(f"item{i}", TH(i+1, f"sample {i}")))
for i in range(12):
    source = f"station{i}"
    events.append(typed.event(f"w{i}", source, dict(type="witness", witness=source, of=source, p=.88)))
    events.append(E(f"m{i}", dict(type="means", card=source, field="result", concept="harvest", witness=source, stage="read")))
def reading(j, i, upstream=None, **conditions):
    source = f"station{i}"
    origin = {} if upstream is None else dict(derived_from=[f"station{k}" for k in upstream])
    r = dict(type="field", thing=T(j+1), card=source, field="result", raw="observation",
             values=[dict(said="2001", date="2001", **conditions)])
    return typed.event(f"v{j}-{i}", source, r, **origin)
events += [reading(0, 0), reading(1, 0)] + [reading(1, i, [i-1]) for i in range(1, 11)]
events += [reading(2, 0), reading(2, 11), reading(3, 2, [0, 11]), reading(3, 0), reading(3, 11)]
events += [reading(4, 1, [2]), reading(4, 2, [1]), reading(5, 0, qualifiers=["approximate"]), reading(5, 1, [])]
pour(write("a34", events), d=d)
pour(bonds(d, 34), d=d)
from kb import KB
from learning import live_claims
store = KB(d, TOK)
try:
    assert store.school() is None and store.concept_types() == {"harvest": "year"}
    assert len(live_claims(store, T(3), "harvest")) == 2
finally:
    store.close()
def scores():
    return [(p, fact) for p, fact in one("graph.sqlite", "select p,fact from edge order by src", (), d)]
a, b, c, e = scores()
assert a == b and c == e and a[0] < c[0] and not a[1] and c[1]
assert one("graph.sqlite", "select count(*) from say", (), d) == [(6,)]
assert one("w.sqlite", "select count(*) from other where type='field'", (), d) == [(21,)]
pour(write("w34", [E("lost", None, "withdraw", "v3-11")]), d=d)
pour(bonds(d, 35), d=d)
assert scores()[3] == a and not open(bonds(d, 36)).read()
shutil.rmtree(S); print("pour: the loader holds")
