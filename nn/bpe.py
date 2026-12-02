# bpe.py - a byte-pair tokenizer trained from scratch on the corpus, in plain Python.
# usage: python3 -I nn/bpe.py data/train.txt data/test.txt data/tok 6000
import sys, re, json, heapq, time, array
from collections import Counter, defaultdict
train_p, test_p, out, NM = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
PIECE = re.compile(r" ?\w+|[^\w]")
UNK = "�"
t0 = time.time()
text = open(train_p, encoding="utf-8", errors="replace").read()
pieces = Counter(PIECE.findall(text))
chars = Counter()
for p, c in pieces.items():
    for ch in p: chars[ch] += c
keep = {ch for ch, c in chars.items() if c >= 20}
vocab = [UNK, "\n"] + sorted(keep - {"\n", UNK})
words = [[ch if ch in keep else UNK for ch in p] for p in pieces]
counts = list(pieces.values())
pc = Counter(); where = defaultdict(set)
for i, w in enumerate(words):
    for a, b in zip(w, w[1:]): pc[(a, b)] += counts[i]; where[(a, b)].add(i)
heap = [(-c, p) for p, c in pc.items()]; heapq.heapify(heap)
merges = []
while len(merges) < NM and heap:
    c, pair = heapq.heappop(heap)
    if pc.get(pair, 0) != -c:
        if pc.get(pair, 0) > 0: heapq.heappush(heap, (-pc[pair], pair))
        continue
    if -c < 2: break
    a, b = pair; new = a + b; merges.append(pair); vocab.append(new); touched = set()
    for i in list(where[pair]):
        w = words[i]; n = counts[i]; j = 0; nw = []
        for x, y in zip(w, w[1:]): pc[(x, y)] -= n; touched.add((x, y))
        while j < len(w):
            if j + 1 < len(w) and w[j] == a and w[j + 1] == b: nw.append(new); j += 2
            else: nw.append(w[j]); j += 1
        words[i] = nw
        for x, y in zip(nw, nw[1:]): pc[(x, y)] += n; where[(x, y)].add(i); touched.add((x, y))
    pc.pop(pair, None)
    for p in touched:
        if pc.get(p, 0) > 0: heapq.heappush(heap, (-pc[p], p))
print(f"bpe: {len(pieces)} piece types, {len(vocab)} tokens, {len(merges)} merges, {time.time()-t0:.0f} s", flush=True)
ids = {t: i for i, t in enumerate(vocab)}
enc = {p: [ids[s] for s in w] for p, w in zip(pieces, words)}
rank = {m: i for i, m in enumerate(merges)}
def encode_piece(p):
    if p in enc: return enc[p]
    w = [ch if ch in keep else UNK for ch in p]
    while len(w) > 1:
        best = min(zip(w, w[1:]), key=lambda q: rank.get(q, 1 << 30))
        if best not in rank: break
        a, b = best; j = 0; nw = []
        while j < len(w):
            if j + 1 < len(w) and w[j] == a and w[j + 1] == b: nw.append(a + b); j += 2
            else: nw.append(w[j]); j += 1
        w = nw
    enc[p] = [ids[s] for s in w]; return enc[p]
for name, path in (("train", train_p), ("test", test_p)):
    t = text if name == "train" else open(path, encoding="utf-8", errors="replace").read()
    arr = array.array("H")
    for p in PIECE.findall(t): arr.extend(encode_piece(p))
    arr.tofile(open(f"{out}.{name}.u16", "wb"))
    nb = len(t.encode("utf-8"))
    print(f"{name}: {nb/1e6:.1f} MB -> {len(arr)/1e6:.2f} M tokens ({nb/len(arr):.2f} bytes/token), unknown {arr.count(0)}", flush=True)
json.dump({"vocab": vocab, "merges": merges}, open(out + ".json", "w", encoding="utf-8"), ensure_ascii=False)
print(f"done in {time.time()-t0:.0f} s")
