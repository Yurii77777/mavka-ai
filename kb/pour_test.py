# pour_test.py - the loader is tried on a store of three things: add, pour again, replace, withdraw, and three files it must refuse.
# usage: python3 -I kb/pour_test.py data/tok.json
import sys, os, json, subprocess, tempfile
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
T = lambda i: f"t:{i}"
from common import stems
MARK = stems("збірка")[0]
a = write("a", [
    E("t1", {"type": "thing", "thing": T(1), "title": "Тарас Шевченко", "label": "Тарас Шевченко"}),
    E("t2", {"type": "thing", "thing": T(2), "title": "Моринці", "label": "Моринці"}),
    E("t3", {"type": "thing", "thing": T(3), "title": "Кобзар (збірка)", "label": "Кобзар"}),
    E("x1", {"type": "text", "thing": T(1), "passages": [["Тарас Шевченко — український поет.", "Народився 1814 року в селі Моринці."], ["Автор збірки «Кобзар»."]]}),
    E("x3", {"type": "text", "thing": T(3), "passages": [["«Кобзар» — збірка віршів Шевченка."]]}),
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
print("2. the same file again: nothing changes"); pour(a)
b = write("b", [
    E("k1b", {"type": "claim", "thing": T(1), "concept": "дата народження", "value": {"text": "1815"}, "key": "1815", "witness": "card", "stage": "school"}, "replace", "k1"),
    E("x1b", {"type": "text", "thing": T(1), "passages": [["Тарас Шевченко — поет і художник."]]}, "replace", "x1"),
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
c = sqlite3.connect(D + "/kb.sqlite"); g = sqlite3.connect(D + "/graph.sqlite"); nm = sqlite3.connect(D + "/links/names.sqlite"); j = sqlite3.connect(D + "/journal.sqlite")
print("art", c.execute("select * from art").fetchall())
print("search «поет»", c.execute("select rowid from f where f match 'поет'").fetchall(), "«народився»", c.execute("select rowid from f where f match 'народився'").fetchall(), "«книга»", c.execute("select rowid from f where f match 'title:книга'").fetchall())
print("pass", np.fromfile(D + "/pass.u32", np.uint32).reshape(-1, 2).tolist())
print("name", nm.execute("select * from name order by 1, 2").fetchall(), "sname", nm.execute("select * from sname order by 1, 2").fetchall())
print("links", np.fromfile(D + "/links/off.i64", np.int64).tolist(), np.fromfile(D + "/links/dst.i32", np.int32).tolist(), np.fromfile(D + "/links/cnt.u8", np.uint8).tolist())
print("say", g.execute("select src, concept, obj, key, who, stage, sign, p, way, eid from say order by eid").fetchall())
print("edge", g.execute("select * from edge").fetchall())
print("source", g.execute("select who, origin, p, right, total, mode from source").fetchall(), "told", g.execute("select * from told").fetchall())
print("journal", j.execute("select n, id, op, type, target, state, by, thing, stage from event").fetchall()); print(j.execute("select * from batch").fetchall())
assert c.execute("select count(*) from art").fetchone()[0] == 3 and not j.execute("select 1 from event where id in ('z1', 'z2', 't2w')").fetchone()
assert nm.execute("select name, art, n from name order by 1, 2").fetchall() == [("кобзар", 2, 4), ("шевченко", 0, 7)]                # names: replaced counts, a name nobody uses left the book
assert np.fromfile(D + "/links/off.i64", np.int64).tolist() == [0, 0, 0, 1] and np.fromfile(D + "/links/dst.i32", np.int32).tolist() == [0]   # links: the withdrawn ones are gone
assert [r[0] for r in g.execute("select key from say where who = 'card' and concept = 'дата народження'")] == ["1815"]                  # a claim replaced
assert not g.execute("select 1 from say where concept = 'автор'").fetchone() and not g.execute("select 1 from told").fetchone()          # a claim and a lesson withdrawn
assert np.fromfile(D + "/pass.u32", np.uint32).reshape(-1, 2)[:2, 1].tolist() == [0xFFFFFFFF] * 2 and c.execute("select p0, np from art where id = 0").fetchone() == (3, 1)   # a text replaced
import shutil; shutil.rmtree(S); print("pour: the loader holds")
