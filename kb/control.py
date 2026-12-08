# control.py - the fingerprint of a store: one line for every part of it, to tell whether two stores hold the same.
#
# A store is made of files and tables. Each gets a line "part <tab> how many <tab> a hash". A file is hashed as it is.
# A table is hashed row by row, the hashes are added: the order of the rows does not count, every value does.
# A number with a fraction is kept to 9 digits after the point: two computers add in a different order.
# Two stores built from the same knowledge give the same lines; a line that differs names the part that differs.
#
# usage: python3 -I kb/control.py data/kb [out.txt]             the fingerprint
#        python3 -I kb/control.py data/kb data/kb2 [PART ...]   the parts that differ (all, or the ones named)
import sys, os, hashlib, sqlite3
FILES = ("tok.u16", "pass.u32", "links/off.i64", "links/dst.i32", "links/cnt.u8")
TABLES = (("kb.sqlite", "art", "select id, title, p0, np from art"), ("kb.sqlite", "concept", "select name, shape, n, told from concept"),
          ("kb.sqlite", "cword", "select concept, stem, w from cword"), ("kb.sqlite", "wshape", "select stem, year, num, name_, word from wshape"),
          ("kb.sqlite", "qshape", "select word, shape, p from qshape"), ("kb.sqlite", "words of the search", "select term, doc, cnt from temp.fv"),
          ("links/names.sqlite", "name", "select name, art, n from name"), ("links/names.sqlite", "sname", "select key, art, n from sname"),
          ("graph.sqlite", "say STAGE", "select stage, src, concept, obj, key, val, who, sign, p, way from say"),
          ("graph.sqlite", "edge", "select src, concept, dst, key, val, n, who, fact, p from edge"),
          ("graph.sqlite", "source", "select who, origin, p, right, total, q from source"), ("graph.sqlite", "origin", "select name, a, checked from origin"),
          ("graph.sqlite", "copies", "select a, b, seen, dep, ab, ba from copies"), ("graph.sqlite", "model", "select name, value from model"),
          ("graph.sqlite", "feel", "select kind, a, b, sign, q, stage from feel"), ("graph.sqlite", "told", "select q, right, stage from told"))
def cell(x): return repr(round(x, 9)) if isinstance(x, float) else repr(x)
def rows(c, sql, split):                             # -> {part: (how many, the sum of the hashes of the rows)}
    out = {}
    for r in c.execute(sql):
        k = r[0] if split else ""; h = int.from_bytes(hashlib.blake2b("\x1f".join(cell(x) for x in r).encode("utf-8"), digest_size=8).digest(), "big")
        n, t = out.get(k, (0, 0)); out[k] = (n + 1, (t + h) & 0xFFFFFFFFFFFFFFFF)
    return out
def fingerprint(d):
    out = []
    for f in FILES:
        p = d + "/" + f
        if not os.path.exists(p): out.append((f, 0, "-")); continue
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
        out.append((f, os.path.getsize(p), h.hexdigest()[:16]))
    w = d + "/world"; w = os.path.join(d, open(w).read().strip()) if os.path.exists(w) else None      # the store of the world (kb/world.py), when the pointer names one: the things, the search and the names are there
    for db, name, sql in TABLES:
        p = w if w and name in ("art", "words of the search", "name", "sname") else d + "/" + db
        if not os.path.exists(p): out.append((name, 0, "-")); continue
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        if "temp.fv" in sql: c.execute("create virtual table temp.fv using fts5vocab(main, f, row)")
        try: got = rows(c, sql, name.endswith("STAGE"))
        except sqlite3.OperationalError: out.append((name, 0, "-")); continue
        for k in sorted(got): out.append((name.replace("STAGE", k) if k else name, got[k][0], "%016x" % got[k][1]))
        if not got: out.append((name, 0, "%016x" % 0))
    return out
if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and os.path.isdir(a[1]):
        A = {x[0]: x[1:] for x in fingerprint(a[0])}; B = {x[0]: x[1:] for x in fingerprint(a[1])}; bad = 0
        for k in sorted(set(A) | set(B)):
            if a[2:] and k not in a[2:]: continue
            same = A.get(k) == B.get(k); bad += not same; print(f"{'same  ' if same else 'DIFFER'}  {k}: {A.get(k, ('-', '-'))[0]} | {B.get(k, ('-', '-'))[0]}")
        sys.exit(1 if bad else 0)
    fp = fingerprint(a[0]); text = "".join(f"{k}\t{n}\t{h}\n" for k, n, h in fp)
    if len(a) > 1: open(a[1], "w", encoding="utf-8").write(text)
    sys.stdout.write(text)
