# build.py - stage 2: join the shards into one store and build the search index.
#   data/kb/tok.u16    the encyclopedia as tokens (the text is read back from here; no second copy of the text)
#   data/kb/pass.u32   per passage: where it starts in tok.u16, which article it belongs to
#   data/kb/kb.sqlite  articles (title) + a full-text index over stems (SQLite FTS5: title, body)
# usage: python3 -I kb/build.py data/kb [max_shards]
import sys, os, glob, sqlite3, time, shutil
import numpy as np
d = sys.argv[1]; t0 = time.time()
shards = sorted(glob.glob(d + "/s*.tok.u16"))[:int(sys.argv[2]) if len(sys.argv) > 2 else None]
db = d + "/kb.sqlite"
if os.path.exists(db): os.remove(db)
c = sqlite3.connect(db); c.executescript("pragma journal_mode=off; pragma synchronous=off; pragma page_size=8192; pragma cache_size=-800000;"
    "create table art(id integer primary key, wid integer, title text, p0 integer, np integer);"
    "create virtual table f using fts5(title, body, content='', tokenize=\"unicode61 remove_diacritics 0\");")
tok0 = pass0 = art0 = 0; allp = []
with open(d + "/tok.u16", "wb") as ft, open(d + "/heldout.txt", "wb") as fh:
    for s in shards:
        b = s[:-8]; shutil.copyfileobj(open(s, "rb"), ft, 1 << 24); shutil.copyfileobj(open(b + ".held.txt", "rb"), fh)
        p = np.fromfile(b + ".pass.bin", dtype=np.uint32).reshape(-1, 2).copy(); p[:, 0] += tok0; p[:, 1] += art0; allp.append(p)
        arts = [l.rstrip("\n").split("\t") for l in open(b + ".art.tsv", encoding="utf-8")]
        c.executemany("insert into art values (?,?,?,?,?)", ((art0 + i, int(a[0]), a[1], pass0 + int(a[2]), int(a[3])) for i, a in enumerate(arts)))
        def rows():
            for i, l in enumerate(open(b + ".fts.txt", encoding="utf-8")):
                t, _, body = l.rstrip("\n").partition("\t"); yield (pass0 + i + 1, t, body)
        c.executemany("insert into f(rowid, title, body) values (?,?,?)", rows()); c.commit()
        tok0 += os.path.getsize(s) // 2; pass0 += len(p); art0 += len(arts)
        print(f"  {os.path.basename(b)}: {art0} articles, {pass0} passages, {tok0/1e6:.0f}M tokens  [{time.time()-t0:.0f}s]", flush=True)
np.concatenate(allp).tofile(d + "/pass.u32")
c.execute("insert into f(f) values ('optimize')"); c.commit(); c.close()
print(f"store: {art0} articles, {pass0} passages, {tok0/1e6:.0f}M tokens; tok.u16 {os.path.getsize(d+'/tok.u16')/1e9:.2f} GB, kb.sqlite {os.path.getsize(db)/1e9:.2f} GB; {time.time()-t0:.0f} s")
