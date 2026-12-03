# links.py - what people who wrote the encyclopedia already said about the things: every link "[[thing|words]]" of the raw dump.
# Two stores come out of one pass:
#   the links between things   off.i64, dst.i32, cnt.u8   - thing a links to thing dst[off[a]:off[a+1]], cnt times
#   the book of names          names.sqlite, name(name, art, n) - by the words "name" people meant the thing "art" n times
#                              and sname(key, art, n) - the same by the stems of the name, all its forms together
# A redirect page is a name of the thing it leads to, and a link to a redirect is a link to that thing.
# usage: python3 -I kb/links.py data/kb data/wiki/ukwiki-raw.xml.bz2
import sys, os, re, bz2, html, time, sqlite3, subprocess, collections
from array import array
import numpy as np
d, src = sys.argv[1:3]; out = d + "/links"; os.makedirs(out, exist_ok=True); raw = out + "/raw.tsv"; t0 = time.time()
ids = {t: a for a, t in sqlite3.connect(d + "/kb.sqlite").execute("select id, title from art")}; N = max(ids.values()) + 1
LINK = re.compile(r"\[\[([^\]|#\n\t]+)(?:#[^\]|]*)?(?:\|([^\]\n\t]*))?\]\]"); RED = re.compile(r"\s*#\s*(?:redirect|перенаправлення|перенаправление)\s*:?\s*\[\[([^\]|#]+)", re.I)
norm = lambda s: re.sub(r"\s+", " ", s.replace("_", " ").replace("'''", "").replace("''", "")).strip()
up = lambda s: s[:1].upper() + s[1:]
red = {}; n = 0
with open(raw, "w", encoding="utf-8") as f_:
    def take(tt, text):
        global n
        m = RED.match(text)
        if m: red[tt] = up(norm(m.group(1))); return
        a = ids.get(tt, -1)
        for m in LINK.finditer(text):
            tgt = up(norm(m.group(1))); w = norm(m.group(2) or m.group(1)).lower()
            if tgt and w and len(w) < 60 and ":" not in tgt[:12]: f_.write(f"{a}\t{w}\t{tgt}\n"); n += 1
    t = None; ns = None; buf = None
    with bz2.open(src, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if buf is not None:
                buf.append(line)
                if "</text>" in line:
                    if ns == "0": take(t, html.unescape("".join(buf)))
                    buf = None
                continue
            s = line.strip()
            if s.startswith("<title>"): t = html.unescape(s[7:-8])
            elif s.startswith("<ns>"): ns = s[4:-5]
            elif s.startswith("<text"):
                body = line[line.find(">") + 1:]
                if "</text>" in body:
                    if ns == "0": take(t, html.unescape(body))
                else: buf = [body]
print(f"links read: {n}, redirects: {len(red)} [{time.time()-t0:.0f} s]", flush=True)
def thing(t):
    for _ in range(3):
        if t in ids: return ids[t]
        t = red.get(t)
        if t is None: return None
    return None
# the links between things: the file is in the order of the articles
off = np.zeros(N + 1, np.int64); dst = array("i"); cnt = array("B"); per = {}; cur = None; c = collections.Counter()
def flush():
    if cur is not None and cur >= 0 and c: per[cur] = (array("i", c.keys()), array("B", (min(v, 255) for v in c.values())))
for line in open(raw, encoding="utf-8"):
    a, w, tgt = line.rstrip("\n").split("\t"); a = int(a)
    if a != cur: flush(); cur = a; c = collections.Counter(per.pop(a, ((), ()))[0]) if a in per else collections.Counter()
    b = thing(tgt)
    if b is not None and b != a: c[b] += 1
flush()
for a in range(N):
    if a in per: dst.extend(per[a][0]); cnt.extend(per[a][1])
    off[a + 1] = len(dst)
off.tofile(out + "/off.i64"); np.frombuffer(dst, np.int32).tofile(out + "/dst.i32"); np.frombuffer(cnt, np.uint8).tofile(out + "/cnt.u8")
print(f"links between things: {len(dst)} from {len(per)} things [{time.time()-t0:.0f} s]", flush=True); del per
# the book of names
p = subprocess.Popen("cut -f2,3 " + raw + " | LC_ALL=C sort -S 1G | LC_ALL=C uniq -c", shell=True, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
tmp = out + "/names.new.sqlite"
if os.path.exists(tmp): os.remove(tmp)
c = sqlite3.connect(tmp); c.execute("create table r(name text, art int, n int)"); rows = []; lost = kept = 0
for line in p.stdout:
    k, rest = line.rstrip("\n").lstrip().split(" ", 1)
    if "\t" not in rest: continue
    w, tgt = rest.split("\t", 1); a = thing(tgt)
    if a is None: lost += int(k); continue
    kept += int(k); rows.append((w, a, int(k)))
    if len(rows) > 500000: c.executemany("insert into r values (?,?,?)", rows); rows = []
for tt, tg in red.items():
    a = thing(tg)
    if a is not None: rows.append((norm(tt).lower(), a, 1))
c.executemany("insert into r values (?,?,?)", rows)
c.executescript("create table name as select name, art, sum(n) n from r group by name, art; drop table r; create index name_i on name(name); vacuum;"); c.close()
c = sqlite3.connect(tmp); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import stems
c.create_function("skey", 1, lambda w: " ".join(stems(w)))             # all the forms of a name are one name: "україну", "україни" -> "україн"
c.executescript("create table sname as select skey(name) key, art, sum(n) n from name group by 1, 2 having key != ''; create index sname_i on sname(key);"); c.commit(); c.close()
os.replace(tmp, out + "/names.sqlite"); os.remove(raw); c = sqlite3.connect(out + "/names.sqlite")
print(f"book of names: links that lead to a thing of the store {kept}, to nothing {lost}; pairs name-thing {c.execute('select count(*) from name').fetchone()[0]}; names {c.execute('select count(distinct name) from name').fetchone()[0]} [{time.time()-t0:.0f} s]")
