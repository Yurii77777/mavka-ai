# world_same.py - does the store of the world (kb/world.py) say the same as the store of today, where the model reads?
# Step 6 of docs/lang.md. Nothing is fitted here and nothing is written: two stores are read and compared.
#
#   the things     every thing by its number: its name, title, label, its first passage and how many it has
#   the search     for the questions of the teacher, the search of words as the model asks it (kb/kb.py search, count,
#                  df): the same passages, in the same order, with the same weights
#
# usage: python3 -I teacher/world_same.py KB_DIR WORLD.sqlite [how many questions]
import sys, os, time, sqlite3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stems, L
import world, names_shadow
def things(o, W):                                    # -> (how many, how many differ)
    n = bad = 0; new = W.c.execute("select num, sid, title, label, (select min(id) - 1 from passage where thing = sid), (select count(*) from passage where thing = sid) from thing order by num")
    for a, b in zip(o.execute("select id, sid, title, label, p0, np from art order by id"), new):
        n += 1; bad += a != (b[0], b[1], b[2], b[3], b[4] if b[5] else 0, b[5])
    return n, bad + abs(n - W.c.execute("select count(*) from thing").fetchone()[0])
def asks(q):                                         # the shapes the model asks the search in: any of the words; any of them in the title; the first two together
    ts = [t for t in dict.fromkeys(stems(q)) if t not in set(stems(L.STOP))]; any_ = " OR ".join(f'"{t}"' for t in ts)
    return ts, ([any_, f"title : ({any_})", f"body : ({any_})"] + ([" AND ".join(f'"{t}"' for t in ts[:2])] if len(ts) > 1 else []) if ts else [])
if __name__ == "__main__":
    d, w = sys.argv[1], sys.argv[2]; o = sqlite3.connect(f"file:{d}/kb.sqlite?mode=ro", uri=True); W = world.World(w)
    for c in (o, W.c): c.execute("create virtual table temp.fv using fts5vocab(main, f, row)")
    t0 = time.time(); n, bad = things(o, W); print(f"the things: {n}, that differ: {bad}  [{time.time() - t0:.0f} s]", flush=True)
    G = names_shadow.gold(d); G = G[:int(sys.argv[3])] if len(sys.argv) > 3 else G; asked = differ = words = wd = 0; first = None
    for q, *_ in G:
        ts, shapes = asks(q)
        for t in ts:
            words += 1; wd += o.execute("select doc from temp.fv where term = ?", (t,)).fetchone() != W.c.execute("select doc from temp.fv where term = ?", (t,)).fetchone()
        for x in shapes:
            a = o.execute("select rowid, bm25(f, 4.0, 1.0) from f where f match ? order by 2 limit 40", (x,)).fetchall(); b = W.c.execute("select rowid, bm25(f, 4.0, 1.0) from f where f match ? order by 2 limit 40", (x,)).fetchall()
            asked += 1; differ += a != b; first = first or (a != b and (q, x, a[:3], b[:3]))
        if (G.index((q, *_)) + 1) % 100 == 0: print(f"  {G.index((q, *_)) + 1} questions, {asked} searches, that differ: {differ}  [{time.time() - t0:.0f} s]", flush=True)
    print(f"the search: {len(G)} questions, {asked} searches, that differ: {differ}; {words} words counted in passages, that differ: {wd}")
    if first: print("  the first that differs:", first)
