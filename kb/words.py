# words.py - the store as a stream of words, the food for the word vectors (kb/vec.c).
# Every passage is decoded, cut into lower-case words; a word seen at least MIN times gets a number (0 = the most common).
# A passage that was taken back keeps its number and gives no word.
# out: words.i32 (one number per word, -1 = a rare word), woff.u64 (where each passage starts), vocab.tsv (word, count)
# usage: python3 -I kb/words.py data/kb data/tok.json [min count, 5]
import sys, os, time, json, array
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import WORD, tokenizer
d, tokp = sys.argv[1:3]; MIN = int(sys.argv[3]) if len(sys.argv) > 3 else 5; t0 = time.time()
tokenizer(d, tokp)                                    # the tokens of the store are read as words by the tokenizer they were written with (tok.sha), or nothing is read and nothing written
vocab = json.load(open(tokp, encoding="utf-8"))["vocab"]
tok = np.fromfile(d + "/tok.u16", dtype=np.uint16); PA = np.memmap(d + "/pass.u32", dtype=np.uint32, mode="r").reshape(-1, 2); P = PA[:, 0].astype(np.int64); live = PA[:, 1] != 0xFFFFFFFF
n = len(P); ends = np.append(P[1:], len(tok)); ids = {}; out = open(d + "/words.tmp", "wb"); off = np.zeros(n + 1, dtype=np.uint64); tot = 0; find = WORD.findall; get = ids.get
B = 20000
for b in range(0, n, B):
    buf = array.array("i")
    for p in range(b, min(n, b + B)):
        ws = find("".join([vocab[t] for t in tok[P[p]:ends[p]].tolist()]).lower()) if live[p] else []
        for w in ws:
            i = get(w)
            if i is None: i = ids[w] = len(ids)
            buf.append(i)
        tot += len(ws); off[p + 1] = tot
    buf.tofile(out)
    if b % 1000000 == 0: print(f"  {b} passages, {tot/1e6:.0f}M words, {len(ids)} different  [{time.time()-t0:.0f}s]", flush=True)
out.close(); del tok
a = np.fromfile(d + "/words.tmp", dtype=np.int32); cnt = np.bincount(a, minlength=len(ids)); order = np.argsort(-cnt, kind="stable"); keep = int((cnt >= MIN).sum())
if not keep: os.remove(d + "/words.tmp"); sys.exit(f"words: of {len(ids)} different words none is seen {MIN} times or more: nothing is written, the vocabulary that was there stays")
remap = np.full(len(ids), -1, dtype=np.int32); remap[order[:keep]] = np.arange(keep, dtype=np.int32)
remap[a].tofile(d + "/words.i32"); off.tofile(d + "/woff.u64"); os.remove(d + "/words.tmp")
names = [None] * len(ids)
for w, i in ids.items(): names[i] = w
with open(d + "/vocab.tsv", "w", encoding="utf-8") as f:
    for i in order[:keep].tolist(): f.write(f"{names[i]}\t{cnt[i]}\n")
print(f"words: {tot/1e6:.0f}M words in {n} passages; {len(ids)} different, {keep} seen {MIN}+ times cover {cnt[order[:keep]].sum()/tot*100:.1f}%; {time.time()-t0:.0f} s")
