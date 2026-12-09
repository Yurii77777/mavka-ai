# forms_count.py - the teacher counts the forms of words as the texts of the store write them.
# The search of the store keeps keys, not forms; the grammar of a sentence (lang/uk/speak.py) must know which of the forms
# the dictionary allows people do write, and the measure of sentences (teacher/say_shadow.py) must know whether a place
# after its preposition was ever written so. Both are counted here once, from every passage of the store of the world:
#   word(w, n)       a form, in small letters, and how often it is written
#   pair(p, w, n)    a preposition of place and the form right after it
# The store is named, and its world is found from it (kb/disk.py, world): the output is then kept apart from every file of
# the store and of the folder of its world, and from the grammar (kb/mark.py, apart). refused() is that check alone.
# usage: python3 -I teacher/forms_count.py <store> <out.sqlite>
import sys, os, re, json, zlib, sqlite3, time
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
import mark, disk
WORD = re.compile(r"[^\W\d_]+(?:[-'’ʼ][^\W\d_]+)*"); norm = lambda w: w.replace("’", "'").replace("ʼ", "'")
GRAMMAR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lang", "uk", "grammar.jsonl")
def refused(d, out): return mark.apart(out, [GRAMMAR], [d])      # all this tool opens: the grammar, the store of the world the store names -> why the output is refused, or None
def main(d, out):
    world = disk.world(d)
    at = next(json.loads(l)["at"] for l in open(GRAMMAR, encoding="utf-8") if '"at"' in l); P = set(at) | {"у"}
    c = sqlite3.connect(f"file:{world}?mode=ro", uri=True); t0 = time.time()
    if not c.execute("select 1 from passage limit 1").fetchone(): sys.exit(f"{world}: no passage: {out} is not written")      # the forms counted before are not replaced by none
    o = sqlite3.connect(out + ".part")
    o.executescript("drop table if exists word; drop table if exists pair; create table word(w text primary key, n integer) without rowid; create table pair(p text, w text, n integer, primary key (p, w)) without rowid;")
    W = Counter(); B = Counter(); k = 0
    def flush():
        o.executemany("insert into word values (?, ?) on conflict(w) do update set n = n + excluded.n", W.items()); o.executemany("insert into pair values (?, ?, ?) on conflict(p, w) do update set n = n + excluded.n", [(p, w, n) for (p, w), n in B.items()]); o.commit(); W.clear(); B.clear()
    for body, in c.execute("select body from passage"):
        for s in json.loads(zlib.decompress(body)):
            T = [norm(w) for w in WORD.findall(s.lower())]; W.update(T); B.update((a, b) for a, b in zip(T, T[1:]) if a in P)
        k += 1
        if k % 500000 == 0: flush(); print(f"  {k} passages  [{time.time() - t0:.0f} s]", flush=True)
    flush(); n, m = o.execute("select count(*) from word").fetchone()[0], o.execute("select count(*) from pair").fetchone()[0]; o.close(); os.replace(out + ".part", out)
    print(f"{out}: {k} passages read, {n} forms, {m} pairs of a preposition and a form  [{time.time() - t0:.0f} s]")
if __name__ == "__main__":
    if len(sys.argv) != 3 or not os.path.isfile(sys.argv[1] + "/world") or not os.path.isfile(disk.world(sys.argv[1])) or os.path.isdir(sys.argv[2]) or not os.access(os.path.dirname(os.path.abspath(sys.argv[2])), os.W_OK): sys.exit("usage: forms_count.py <store> <out.sqlite>      the store, with the store of its world, and the folder of the output must be there")
    why = refused(*sys.argv[1:3])
    if why: sys.exit(f"forms_count: {why}: nothing is written")
    main(*sys.argv[1:3])
