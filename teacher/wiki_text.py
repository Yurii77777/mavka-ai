# wiki_text.py - a tool of the teacher: the text of the encyclopedia -> events "thing" and "text" (kb/typed.py).
# An article is cut into passages (paragraphs, at most ~900 characters); a passage is cut into sentences; every word
# gets its sort (teacher/sorts.py): a year, a number, a name, a place, a common word. The sections
# that are lists of sources are left out. One article in 500 is held out: it is never poured and is the test text.
# usage: python3 -I teacher/wiki_text.py data/wiki/uk-0.parquet data/events/ukwiki/text-0.jsonl data/events/ukwiki/held-0.txt
import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
import pyarrow.parquet as pq
from common import sentences
from typed import event
import sorts
src, out, heldp = sys.argv[1:4]; t0 = time.time(); BY = "teacher/wiki_text.py"
NORM = {0xA0: " ", 0x202F: " ", 0x2009: " ", 0x301: None, 0x200B: None, 0xAD: None, 0x2019: "'", 0x2BC: "'"}   # odd spaces, stress marks, apostrophes
SKIP = {"примітки", "посилання", "джерела", "література", "див. також", "бібліографія", "виноски", "зовнішні посилання", "ресурси інтернету", "інтернет-ресурси"}
nart = npass = nheld = 0
with open(out, "w", encoding="utf-8") as fo, open(heldp, "w", encoding="utf-8") as fh:
    for batch in pq.ParquetFile(src).iter_batches(batch_size=1000, columns=["id", "title", "text"]):
        d = batch.to_pydict()
        for aid, title, text in zip(d["id"], d["title"], d["text"]):
            held = int(aid) % 500 == 7; skip = False; pars = []
            text = text.translate(NORM); title = title.translate(NORM)
            for line in text.split("\n"):
                line = line.strip()
                if not line: continue
                if len(line) < 60 and line[-1] not in ".:;!?)»": skip = line.lower() in SKIP; continue      # a section heading
                if skip or len(line) < 40: continue
                cur = []; n = 0
                for s in sentences(line):
                    if cur and n + len(s) > 900: pars.append(cur); cur = []; n = 0
                    cur.append(s); n += len(s)
                if cur: pars.append(cur)
            if not pars: continue
            if held:
                nheld += 1; fh.write("\n".join(s for p in pars for s in p) + "\n"); continue
            t = wiki.sid(aid)
            fo.write(event(t, wiki.SOURCE, {"type": "thing", "thing": t, "title": title, "label": wiki.label(title)}, doc=str(aid), by=BY, ver="1"))
            fo.write(event(t + "/text", wiki.SOURCE, {"type": "text", "thing": t, "passages": pars, "sorts": sorts.passages(pars)}, doc=str(aid), by=BY, ver="2"))
            nart += 1; npass += len(pars)
print(f"{out}: {nart} things, {npass} passages, held out {nheld} articles, {time.time()-t0:.0f} s", flush=True)
