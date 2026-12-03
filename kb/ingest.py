# ingest.py - stage 1: one parquet shard of the encyclopedia -> passages as tokens, stems for the search index.
# An article is cut into passages (paragraphs, at most ~900 characters); a passage is cut into sentences;
# every sentence is tokens followed by the end-of-line token 1, the same form the network was trained on.
# One article in 500 is held out: it never enters the store and is the test text.
# usage: python3 -I kb/ingest.py data/wiki/uk-0.parquet data/kb/s0 data/tok.json
import sys, os, array, struct, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pyarrow.parquet as pq
from common import Tok, sentences, stems
src, out, tokp = sys.argv[1:4]
tk = Tok(tokp); t0 = time.time()
NORM = {0xA0: " ", 0x202F: " ", 0x2009: " ", 0x301: None, 0x200B: None, 0xAD: None, 0x2019: "'", 0x2BC: "'"}   # odd spaces, stress marks, apostrophes
SKIP = {"примітки", "посилання", "джерела", "література", "див. також", "бібліографія", "виноски", "зовнішні посилання", "ресурси інтернету", "інтернет-ресурси"}
ftok = open(out + ".tok.u16", "wb"); fpass = open(out + ".pass.bin", "wb"); ffts = open(out + ".fts.txt", "w", encoding="utf-8")
fart = open(out + ".art.tsv", "w", encoding="utf-8"); fheld = open(out + ".held.txt", "w", encoding="utf-8")
ntok = npass = nart = nheld = nbytes = 0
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
            sents = sentences(line); cur = []; n = 0
            for s in sents:
                if cur and n + len(s) > 900: pars.append(cur); cur = []; n = 0
                cur.append(s); n += len(s)
            if cur: pars.append(cur)
        if not pars: continue
        if held:
            nheld += 1; fheld.write("\n".join(s for p in pars for s in p) + "\n"); continue
        ts = " ".join(stems(title)); fart.write(f"{aid}\t{title}\t{npass}\t{len(pars)}\n")
        for p in pars:
            a = array.array("H")
            for s in p: a.extend(tk.encode(s)); a.append(1)
            fpass.write(struct.pack("<II", ntok, nart)); a.tofile(ftok); ntok += len(a); npass += 1
            body = " ".join(p); nbytes += len(body.encode("utf-8")); ffts.write(ts + "\t" + " ".join(stems(body)) + "\n")
        nart += 1
for f in (ftok, fpass, ffts, fart, fheld): f.close()
print(f"{out}: {nart} articles, {npass} passages, {ntok/1e6:.1f}M tokens, {nbytes/1e6:.0f} MB of text, held out {nheld} articles, {time.time()-t0:.0f} s", flush=True)
