# disk.py - what the model looks things up in lies on the disk, not in its memory.
#
# The knowledge of a store was on the disk from the start (the texts, the graph, the vectors are mapped files and
# tables). The tables the model looks things up in were not: the index of titles was a pickle read whole into Python
# dictionaries (58 MB on the disk, 574 MB in memory), the words of the vectors a Python list and a dictionary, the
# weights of the links arrays made anew at every start. That memory grew with the number of things. Here those tables
# are files made once from the store, by the one who builds it, and read in place:
#
#   title.sqlite     post(stem -> the articles whose title has it, as packed numbers, in the order of the articles)
#                    first(stem -> the first words of titles with that stem, each with its count, in the order met)
#   tstem.off.u64, tstem.bytes    article -> the stems of its title, in their order
#   tnp.i32          article -> how many passages it has
#   vocab.sqlite     word -> its number among the vectors;  vocab.off.u32, vocab.bytes: number -> word
#   wt.f32           the weight of every word;  wvn300000.f32: the 300000 most common words as unit vectors (kb/vec.py, close; the number in the name is how many)
#   links/w.f64      thing -> how many links it has;  links/in_*: the same links read backwards
#
# Nothing is rounded, packed lossily or reordered: every file holds exactly what the model computed in memory before,
# and the model reads it the same way. kb/same.py is the measure: the answers to its notebooks the same, to the last bit.
# The files are derived: kb/pour.py removes those that a pour made stale, and they are made again when next asked for
# (the making is the heavy part and belongs to the machine that builds the store).
#
# usage: python3 -I kb/disk.py data/kb             makes what is missing
#        python3 kb/disk.py                        checks the mathematics
import sys, os, sqlite3, time, mmap
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CACHE = 8192                                         # KiB of pages a connection keeps for itself; the rest is the system's file cache, shared by every model on the machine
def world(d, new=False):                             # the file of the store of the world (kb/world.py): the file `world` of a store names it, from the folder of the store; new: a store that is being made gets one
    p = d + "/world"
    if not os.path.exists(p):
        if not new: sys.exit(f"{d}: a store without the store of the world (kb/world.py): pour its events into a new folder with kb/pour.py")
        open(p, "w").write("w.sqlite")
    with open(p) as source: return os.path.join(d, source.read().strip())
def ro(path, cache=CACHE):                           # a store is read, never written, by the model: one connection, a small cache of its own. The file is NOT mapped: a mapped
    c = sqlite3.connect("file:" + path + "?mode=ro", uri=True, check_same_thread=True); c.execute(f"pragma cache_size=-{cache}"); return c   # page drags its neighbours from the disk with it (results/disk.txt)
def mm(path, dtype, far=True):                       # an array of the store, read in place at places far from each other: the system must not read ahead around every one of them,
    if not os.path.getsize(path): return np.zeros(0, dtype)      # an empty file is an empty array: it cannot be mapped
    m = np.memmap(path, dtype=dtype, mode="r")       # or a machine of little memory reads the disk over and over (results/disk.txt)
    if not far: return m
    if len(m) and hasattr(mmap, "MADV_RANDOM"): m._mmap.madvise(mmap.MADV_RANDOM)
    return m
class LRU:                                           # the last things asked for, and no more than that
    def __init__(s, n): s.n = n; s.d = {}
    def get(s, k, make):
        if k in s.d: v = s.d.pop(k)
        else:
            v = make(k)
            if len(s.d) >= s.n: s.d.pop(next(iter(s.d)))
        s.d[k] = v; return v
# ---- the index of titles
def make_titles(d, stems, stem, WORD):
    c = sqlite3.connect(d + "/kb.sqlite"); N = c.execute("select coalesce(max(id), -1) + 1 from art").fetchone()[0]; post = {}; nps = np.zeros(N, np.int32); buf = bytearray(); ends = {}
    for a, t, n in c.execute("select id, title, np from art"):       # the same reading, in the same order, as the index in memory was made by
        st = tuple(dict.fromkeys(stems(t))); nps[a] = n; b = "\x00".join(st).encode("utf-8"); ends[a] = (len(buf), len(buf) + len(b)); buf += b
        for x in st: post.setdefault(x, []).append(a)
    pos = np.zeros(N + 1, np.uint64); lens = np.zeros(N, np.uint64); out = bytearray()      # the stems of an article lie at its own number, whatever order the articles were read in
    for a in range(N):
        pos[a] = len(out)
        if a in ends: out += buf[ends[a][0]:ends[a][1]]; lens[a] = 1
    pos[N] = len(out); first = {}
    for (t,) in c.execute("select title from art"):                  # the first words of titles: again the very reading the model used
        w = WORD.findall(t)
        if w: x = first.setdefault(stem(w[0]), {}); x[w[0]] = x.get(w[0], 0) + 1
    f = d + "/title.sqlite.new"
    if os.path.exists(f): os.remove(f)
    o = sqlite3.connect(f); o.executescript("create table post(stem text primary key, n integer, ids blob) without rowid; create table first(stem text, ord integer, word text, n integer, primary key(stem, ord)) without rowid;")
    o.executemany("insert into post values (?,?,?)", ((x, len(v), np.asarray(v, np.int32).tobytes()) for x, v in post.items()))
    o.executemany("insert into first values (?,?,?,?)", ((x, k, w, n) for x, ws in first.items() for k, (w, n) in enumerate(ws.items()))); o.commit(); o.close()
    pos.tofile(d + "/tstem.off.u64.new")
    with open(d + "/tstem.bytes.new", "wb") as stream:
        stream.write(out)
    lens.astype(np.uint8).tofile(d + "/tstem.has.u8.new"); nps.tofile(d + "/tnp.i32.new")
    for n in ("tstem.off.u64", "tstem.bytes", "tstem.has.u8", "tnp.i32", "title.sqlite"): os.replace(d + "/" + n + ".new", d + "/" + n)
    return len(post), len(ends)
class Post:                                          # stem -> the articles whose title has it; reads like the dictionary it replaces
    def __init__(s, c): s.c = c; s.m = LRU(64)
    def n(s, t): r = s.c.execute("select n from post where stem = ?", (t,)).fetchone(); return r[0] if r else 0
    def rows(s, t):
        """Keep the packed posting read-only until the caller actually needs Python ids."""
        def read(key):
            row = s.c.execute("select ids from post where stem = ?", (key,)).fetchone()
            return np.frombuffer(row[0], np.int32) if row else None
        return s.m.get(t, read)
    def get(s, t, default=()):
        v = s.rows(t)
        return default if v is None else v.tolist()
    def __getitem__(s, t):
        v = s.get(t, None)
        if v is None: raise KeyError(t)
        return v
    def __contains__(s, t): return s.n(t) > 0
class Stems:                                         # article -> the stems of its title
    def __init__(s, d): s.off = mm(d + "/tstem.off.u64", np.uint64); s.b = mm(d + "/tstem.bytes", np.uint8); s.has = mm(d + "/tstem.has.u8", np.uint8); s.N = len(s.has); s.m = LRU(4096)
    def read(s, a): x = bytes(s.b[int(s.off[a]):int(s.off[a + 1])]).decode("utf-8"); return tuple(x.split("\x00")) if x else ()
    def __contains__(s, a): return isinstance(a, (int, np.integer)) and 0 <= a < s.N and bool(s.has[a])
    def __getitem__(s, a):
        if a not in s: raise KeyError(a)
        return s.m.get(int(a), s.read)
    def get(s, a, default=()): return s[a] if a in s else default
class Count:                                         # article -> how many passages it has
    def __init__(s, d, has): s.v = mm(d + "/tnp.i32", np.int32); s.has = has
    def __getitem__(s, a):
        if a not in s.has: raise KeyError(a)
        return int(s.v[a])
    def get(s, a, default=None): return int(s.v[a]) if a in s.has else default
class First:                                         # stem -> {the first word of a title: in how many titles}, in the order the words were met
    def __init__(s, c): s.c = c; s.m = LRU(1024)
    def get(s, x, default=None):
        v = s.m.get(x, lambda x: {w: n for w, n in s.c.execute("select word, n from first where stem = ? order by ord", (x,))})
        return v if v else default
TITLES = ("title.sqlite", "tstem.off.u64", "tstem.bytes", "tstem.has.u8", "tnp.i32")
def make_np(d):                                      # the counts of passages alone: a text was poured or taken back, the titles are as they were
    c = sqlite3.connect(d + "/kb.sqlite"); N = c.execute("select coalesce(max(id), -1) + 1 from art").fetchone()[0]; nps = np.zeros(N, np.int32)
    for a, n in c.execute("select id, np from art"): nps[a] = n
    nps.tofile(d + "/tnp.i32.new"); os.replace(d + "/tnp.i32.new", d + "/tnp.i32")
def titles(d):                                       # -> (the connection, stem -> articles, article -> stems, article -> passages), made when missing
    if all(os.path.exists(d + "/" + f) for f in TITLES[:-1]) and not os.path.exists(d + "/tnp.i32") and os.path.getsize(d + "/tstem.has.u8") == sqlite3.connect(d + "/kb.sqlite").execute("select coalesce(max(id), -1) + 1 from art").fetchone()[0]: make_np(d)
    if not all(os.path.exists(d + "/" + f) for f in TITLES):
        from common import stems, stem, WORD
        make_titles(d, stems, stem, WORD)
    c = ro(d + "/title.sqlite", 2048); st = Stems(d); return c, Post(c), st, Count(d, st)
# ---- the links: how many a thing has, and the same links read backwards
LINKS = ("w.f64", "in_off.i64", "in_src.i32", "in_cnt.u8")
def make_links(d):
    off = mm(d + "/off.i64", np.int64, False); cnt = mm(d + "/cnt.u8", np.uint8, False); dst = mm(d + "/dst.i32", np.int32, False); N = len(off) - 1; W = np.zeros(N); B = 200000
    for a in range(0, N, B):                         # the counts of a thing's links, added: whole numbers, so the same in any order of adding
        b = min(N, a + B); o = np.asarray(off[a:b + 1]); x = np.asarray(cnt[o[0]:o[-1]], np.float64); nz = o[1:] > o[:-1]
        if nz.any(): W[a:b][nz] = np.add.reduceat(x, (o[:-1] - o[0])[nz])
    W.tofile(d + "/w.f64.new")
    src = np.repeat(np.arange(N, dtype=np.int32), np.diff(off)); o = np.argsort(dst, kind="stable")      # the links read backwards, in the order the model made them in
    np.concatenate([[0], np.cumsum(np.bincount(dst, minlength=N))]).astype(np.int64).tofile(d + "/in_off.i64.new"); src[o].tofile(d + "/in_src.i32.new"); np.asarray(cnt)[o].tofile(d + "/in_cnt.u8.new")
    for n in LINKS: os.replace(d + "/" + n + ".new", d + "/" + n)
def links(d):                                        # d: the folder of the links; makes what is missing
    if not all(os.path.exists(d + "/" + f) for f in LINKS) or os.path.getsize(d + "/w.f64") != os.path.getsize(d + "/off.i64") - 8: make_links(d)
# ---- the words of the vectors
VOCAB = ("vocab.sqlite", "vocab.off.u32", "vocab.bytes", "wt.f32")
def make_vocab(d, A):
    ws = []; cn = []
    for l in open(d + "/vocab.tsv", encoding="utf-8"):
        w, c = l.rstrip("\n").split("\t"); ws.append(w); cn.append(int(c))
    cn = np.array(cn, dtype=np.float64); (A / (A + cn / cn.sum())).astype(np.float32).tofile(d + "/wt.f32.new")      # the very expression of kb/vec.py
    b = [w.encode("utf-8") for w in ws]; off = np.zeros(len(ws) + 1, np.uint32); off[1:] = np.cumsum([len(x) for x in b]); off.tofile(d + "/vocab.off.u32.new"); open(d + "/vocab.bytes.new", "wb").write(b"".join(b))
    f = d + "/vocab.sqlite.new"
    if os.path.exists(f): os.remove(f)
    o = sqlite3.connect(f); o.execute("create table word(word text primary key, id integer) without rowid"); o.executemany("insert or replace into word values (?,?)", ((w, i) for i, w in enumerate(ws))); o.commit(); o.close()      # of a word written twice the later number stands, as in the dictionary
    for n in VOCAB: os.replace(d + "/" + n + ".new", d + "/" + n)
class Words:                                         # number -> word, read in place
    def __init__(s, d): s.off = mm(d + "/vocab.off.u32", np.uint32); s.b = mm(d + "/vocab.bytes", np.uint8)
    def __len__(s): return len(s.off) - 1
    def __getitem__(s, i): return bytes(s.b[int(s.off[i]):int(s.off[i + 1])]).decode("utf-8")
class Ids:                                           # word -> number
    def __init__(s, c): s.c = c
    def get(s, w, default=None): r = s.c.execute("select id from word where word = ?", (w,)).fetchone(); return r[0] if r else default
    def __contains__(s, w): return s.get(w) is not None
def vocab(d, A):
    if not all(os.path.exists(d + "/" + f) for f in VOCAB) or os.path.getmtime(d + "/wt.f32") < os.path.getmtime(d + "/vocab.tsv"): make_vocab(d, A)
    c = ro(d + "/vocab.sqlite", 2048); return Words(d), Ids(c), mm(d + "/wt.f32", np.float32)
def unit_rows(d, wv, top, unit):                     # the first `top` words as unit vectors: made once by the very expression of kb/vec.py, then mapped
    f = d + f"/wvn{top}.f32"
    if not os.path.exists(f) or os.path.getmtime(f) < os.path.getmtime(d + "/wv.f32"): unit(np.asarray(wv[:top])).astype(np.float32).tofile(f + ".new"); os.replace(f + ".new", f)
    return mm(f, np.float32).reshape(-1, wv.shape[1])
def check():
    import tempfile, shutil
    d = tempfile.mkdtemp(); c = sqlite3.connect(d + "/kb.sqlite"); c.execute("create table art(id integer primary key, sid text, title text, label text, p0 integer, np integer)")
    c.executemany("insert into art values (?,?,?,?,?,?)", [(0, "a", "Тарас Шевченко", "", 0, 5), (2, "b", "Шевченко (значення)", "", 0, 0), (3, "c", "Кобзар", "", 0, 7)]); c.commit(); c.close()
    st = lambda t: [w.lower()[:5] for w in t.replace("(", " ").replace(")", " ").split()]; make_titles(d, st, lambda w: w.lower()[:5], __import__("re").compile(r"\w+"))
    c, idx, tst, npass = titles(d)
    assert idx.get("шевче") == [0, 2] and idx.n("шевче") == 2 and idx.get("нема", ()) == () and "кобза" in idx and tst[0] == ("тарас", "шевче") and tst.get(1, ()) == () and 1 not in tst and npass[3] == 7 and npass[2] == 0
    os.remove(d + "/tnp.i32"); sqlite3.connect(d + "/kb.sqlite").execute("update art set np = 9 where id = 3").connection.commit(); assert titles(d)[3][3] == 9 and titles(d)[2][0] == ("тарас", "шевче")
    assert First(c).get("шевче") == {"Шевченко": 1} and First(c).get("тарас") == {"Тарас": 1} and First(c).get("нема", {}) == {}
    try: tst[1]; assert False
    except KeyError: pass
    os.mkdir(d + "/l"); np.array([0, 2, 2, 3], np.int64).tofile(d + "/l/off.i64"); np.array([1, 2, 0], np.int32).tofile(d + "/l/dst.i32"); np.array([3, 4, 5], np.uint8).tofile(d + "/l/cnt.u8"); links(d + "/l")
    assert np.fromfile(d + "/l/w.f64").tolist() == [7.0, 0.0, 5.0] and np.fromfile(d + "/l/in_off.i64", np.int64).tolist() == [0, 1, 2, 3] and np.fromfile(d + "/l/in_src.i32", np.int32).tolist() == [2, 0, 0] and np.fromfile(d + "/l/in_cnt.u8", np.uint8).tolist() == [5, 3, 4]
    open(d + "/vocab.tsv", "w", encoding="utf-8").write("і\t10\nкіт\t3\nі\t1\n"); W, I, wt = vocab(d, 1e-3); assert len(W) == 3 and W[1] == "кіт" and I.get("і") == 2 and I.get("нема") is None and abs(float(wt[1]) - 1e-3 / (1e-3 + 3 / 14)) < 1e-9
    os.mkdir(d + "/one"); c = sqlite3.connect(d + "/one/kb.sqlite"); c.execute("create table art(id integer primary key, sid text, title text, label text, p0 integer, np integer)"); c.execute("insert into art values (0, 'a', 'Кобзар', '', 0, 0)"); c.commit(); c.close()
    make_titles(d + "/one", st, lambda w: w.lower()[:5], __import__("re").compile(r"\w+")); c, idx, tst, npass = titles(d + "/one"); assert idx.get("кобза") == [0] and tst[0] == ("кобза",) and npass[0] == 0      # a store of one thing, the thing 0
    c.close(); os.remove(d + "/one/tnp.i32"); assert titles(d + "/one")[3][0] == 0 and len(mm(d + "/one/kb.sqlite", np.uint8)); open(d + "/l/none.i32", "wb").close(); assert len(mm(d + "/l/none.i32", np.int32)) == 0      # an empty file is an empty array
    np.array([0, 0], np.int64).tofile(d + "/l/off.i64"); open(d + "/l/dst.i32", "wb").close(); open(d + "/l/cnt.u8", "wb").close(); links(d + "/l"); assert np.fromfile(d + "/l/w.f64").tolist() == [0.0] and np.fromfile(d + "/l/in_off.i64", np.int64).tolist() == [0, 0]      # a thing with no links
    m = LRU(2); [m.get(k, lambda k: k * 2) for k in (1, 2, 1, 3)]; assert list(m.d) == [1, 3]
    shutil.rmtree(d); print("disk: the files hold")
if __name__ == "__main__":
    if len(sys.argv) < 2: check(); sys.exit()
    d = sys.argv[1]; t = time.time(); titles(d); links(d + "/links")
    if os.path.exists(d + "/vocab.tsv"): vocab(d, 1e-3)
    print(f"{d}: the tables of the model lie on the disk  [{time.time() - t:.0f} s]")
