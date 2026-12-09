# control.py - the fingerprint of a store: one line for every part of it, to tell whether two stores hold the same.
#
# A store is made of files and tables. Each gets a line "part <tab> how many <tab> a hash". A file is hashed as it is.
# A table is hashed row by row, the hashes are added: the order of the rows does not count, every value does.
# A number with a fraction is kept to 9 digits after the point: two computers add in a different order.
# Two stores built from the same knowledge give the same lines; a line that differs names the part that differs.
# A part that is in neither store, or that could not be read, does not pass: it is named ABSENT, and the comparison fails.
# What has a line:
#   files       tok.u16, pass.u32, sort.u8 (the texts and the sorts of their words), the three files of the links, and tok.sha (the
#               tokenizer the texts are cut by; a store made before that record has none: the line is "-", and it does not pass).
#   the store of the world   art (every column of a thing: its number, name, title, label, where its text lies), the words of the search,
#               name, sname.
#   kb.sqlite   art (the same columns, as the books hold them), concept, cword, wshape, qshape, form, referent, construction: every column.
#   graph.sqlite   say (a line a stage), edge, feel, told, proof, dialog, composition, exact, many, stageoff, fed: every column;
#               source without `how`, origin without `how` (words about the measuring, the numbers are in), copies, model.
#               The number of the event (eid) is in every table that has it: a store takes a row back by that number, so two
#               stores that number their events otherwise are not the same.
# What has no line, so two stores may differ in it and compare the same:
#   the journal of the store of the world past the things, the search and the names (event, batch, seq, claim, proof, passage,
#   alias and link as rows, other, concept, witness, form, refer, construction): what the books made of it has lines above;
#   extractor (graph.sqlite): a report computed from say, it takes no part in an answer; poured (the mark of the last pour); behind (the mark of a measuring that was stopped);
#   lang.json (the keys it names are in the lines of the search and of sname);
#   the fitted weights (*.npz, kinds.json, talk.json, session-facts.tsv); the files made of the rest (the titles, the vectors
#   and their cells, the words of the vectors, the neighbours, links/w.f64 and links/in_*).
#
# usage: python3 -I kb/control.py data/kb > out.txt             the fingerprint
#        python3 -I kb/control.py data/kb data/kb2 [PART ...]   the parts that differ (all, or the ones named)
#        A second name is a store: one that is not there is an error, never the name of a file to write.
import sys, os, hashlib, sqlite3
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disk
FILES = ("tok.u16", "pass.u32", "sort.u8", "links/off.i64", "links/dst.i32", "links/cnt.u8", "tok.sha")
ART = "select id, sid, title, label, p0, np from art"
TABLES = (("world", "art", ART), ("kb.sqlite", "art of the books", ART), ("kb.sqlite", "concept", "select name, shape, n, told from concept"),
          ("kb.sqlite", "cword", "select concept, stem, w from cword"), ("kb.sqlite", "wshape", "select stem, year, num, name_, word from wshape"),
          ("kb.sqlite", "qshape", "select word, shape, p from qshape"), ("world", "words of the search", "select term, doc, cnt from temp.fv"),
          ("world", "name", "select name, art, n from name"), ("world", "sname", "select key, art, n from sname"),
          ("graph.sqlite", "say STAGE", "select stage, src, concept, obj, key, val, who, sign, p, way, eid from say"),
          ("graph.sqlite", "edge", "select src, concept, dst, key, val, n, who, fact, p from edge"),
          ("graph.sqlite", "source", "select who, origin, p, right, total, q, mode from source"), ("graph.sqlite", "origin", "select name, a, checked from origin"),
          ("graph.sqlite", "copies", "select a, b, seen, dep, ab, ba from copies"), ("graph.sqlite", "model", "select name, value from model"),
          ("graph.sqlite", "feel", "select kind, a, b, sign, q, stage, eid from feel"), ("graph.sqlite", "told", "select q, right, stage, verdict, eid from told"),
          ("graph.sqlite", "proof", "select eid, art, k from proof"), ("graph.sqlite", "dialog", "select eid, stage, dialog, turn, q, key, subject, concept, fsub, fcon, full from dialog"),
          ("graph.sqlite", "composition", "select eid, stage, q, key, reading, anchor, steps from composition"), ("graph.sqlite", "exact", "select who, way from exact"),
          ("graph.sqlite", "many", "select concept from many"), ("graph.sqlite", "stageoff", "select name from stageoff"), ("graph.sqlite", "fed", "select * from fed"),
          ("kb.sqlite", "form", "select surface, use, target, gender, number, eid from form"),
          ("kb.sqlite", "referent", "select art, kinds, gender, number, eid from referent"), ("kb.sqlite", "construction", "select eid, lang, words, emit, kinds, cls from construction"))
def lost(x): return x is None or str(x[1])[:1] in ("-", "!")      # a line of a fingerprint (how many, a hash) that measured nothing: the part is not in the store, or could not be read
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
    w = disk.world(d)                                # the store of the world (kb/world.py): the things, the search and the names are there
    for db, name, sql in TABLES:
        p = w if db == "world" else d + "/" + db
        if not os.path.exists(p): out.append((name, 0, "-")); continue
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        if "temp.fv" in sql: c.execute("create virtual table temp.fv using fts5vocab(main, f, row)")
        try: got = rows(c, sql, name.endswith("STAGE"))
        except sqlite3.OperationalError as e: out.append((name, 0, "! " + str(e))); continue      # a table that could not be read is said, not passed for an empty one
        for k in sorted(got): out.append((name.replace("STAGE", k) if k else name, got[k][0], "%016x" % got[k][1]))
        if not got: out.append((name, 0, "%016x" % 0))
    return out
if __name__ == "__main__":
    a = sys.argv[1:]; none = [d for d in a[:2] if not os.path.isdir(d)]
    if not a or none: sys.exit("usage: control.py data/kb [data/kb2 [PART ...]]" + (f"\n  no store {none[0]}" if none else ""))
    if len(a) >= 2:
        A = {x[0]: x[1:] for x in fingerprint(a[0])}; B = {x[0]: x[1:] for x in fingerprint(a[1])}; bad = 0
        for k in sorted(set(A) | set(B) | set(a[2:])):            # a part that was named and is in neither store is looked at too
            if a[2:] and k not in a[2:]: continue
            same = A.get(k) == B.get(k) and not lost(A.get(k)); bad += not same
            print(f"{'same  ' if same else 'ABSENT' if lost(A.get(k)) and lost(B.get(k)) else 'DIFFER'}  {k}: {A.get(k, ('-', '-'))[0]} | {B.get(k, ('-', '-'))[0]}")
        sys.exit(1 if bad else 0)
    sys.stdout.write("".join(f"{k}\t{n}\t{h}\n" for k, n, h in fingerprint(a[0])))
