# wiki_links.py - a tool of the teacher: every link "[[thing|words]]" of the raw dump of the encyclopedia -> events
# "names" and "links" (kb/typed.py). What the people who wrote the encyclopedia already said about the things:
#   names   by which words they meant a thing, and how many times
#   links   which things the text of a thing points at, and how many times
# A redirect page is a name of the thing it leads to, and a link to a redirect is a link to that thing.
# Only the things that were named already are spoken of (the events "thing" of the files given).
# usage: python3 -I teacher/wiki_links.py data/wiki/ukwiki-raw.xml.bz2 data/events/ukwiki/links.jsonl data/events/ukwiki/text-*.jsonl
import sys, os, re, bz2, html, time, subprocess, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
from typed import event
src, out = sys.argv[1:3]; raw = out + ".raw.tsv"; t0 = time.time(); BY = "teacher/wiki_links.py"
order = []; ids = {}
for t, title in wiki.things(sys.argv[3:]): ids[title] = len(order); order.append(t)          # of two things with one title the later is meant
print(f"things named already: {len(order)} [{time.time()-t0:.0f} s]", flush=True)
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
per = {}                                             # the links of a thing, in the order they stand in its text
for line in open(raw, encoding="utf-8"):
    a, w, tgt = line.rstrip("\n").split("\t"); a = int(a)
    if a < 0: continue
    b = thing(tgt)
    if b is not None and b != a: c = per.setdefault(a, {}); c[b] = c.get(b, 0) + 1
names = collections.defaultdict(dict); lost = kept = 0
p = subprocess.Popen("cut -f2,3 " + raw + " | LC_ALL=C sort -S 1G | LC_ALL=C uniq -c", shell=True, stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
for line in p.stdout:
    k, rest = line.rstrip("\n").lstrip().split(" ", 1)
    if "\t" not in rest: continue
    w, tgt = rest.split("\t", 1); a = thing(tgt)
    if a is None: lost += int(k); continue
    kept += int(k); names[a][w] = names[a].get(w, 0) + int(k)
for tt, tg in red.items():
    a = thing(tg)
    if a is not None: w = norm(tt).lower(); names[a][w] = names[a].get(w, 0) + 1
os.remove(raw); nn = nl = 0
with open(out, "w", encoding="utf-8") as fo:
    for a in sorted(names):
        t = order[a]; fo.write(event(t + "/names", wiki.SOURCE, {"type": "names", "thing": t, "names": names[a]}, doc=t.split(":")[1], by=BY, ver="1")); nn += len(names[a])
    for a in sorted(per):
        t = order[a]; fo.write(event(t + "/links", wiki.SOURCE, {"type": "links", "thing": t, "to": {order[b]: v for b, v in per[a].items()}}, doc=t.split(":")[1], by=BY, ver="1")); nl += len(per[a])
print(f"{out}: links that lead to a thing {kept}, to nothing {lost}; pairs name-thing {nn} of {len(names)} things; links between things {nl} from {len(per)} things [{time.time()-t0:.0f} s]")
