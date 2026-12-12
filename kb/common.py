# common.py - what the loader and a question must agree on: the tokenizer; and, asked of the language (lang/): the keys of words.
import re, json, sys, os, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lang; L = lang.pack()
PIECE = re.compile(r" ?\w+|[^\w]")
WORD = re.compile(r"\w+")

class Tok:
    def __init__(s, path):
        with open(path, encoding="utf-8") as src: m = json.load(src)
        s.vocab = m["vocab"]; s.ids = {t: i for i, t in enumerate(s.vocab)}
        s.rank = {tuple(x): i for i, x in enumerate(m["merges"])}; s.cache = {}
    def piece(s, p):
        r = s.cache.get(p)
        if r is not None: return r
        w = [ch if ch in s.ids else "�" for ch in p]
        while len(w) > 1:
            best = min(zip(w, w[1:]), key=lambda q: s.rank.get(q, 1 << 30))
            if best not in s.rank: break
            a, b = best; j = 0; nw = []
            while j < len(w):
                if j + 1 < len(w) and w[j] == a and w[j + 1] == b: nw.append(a + b); j += 2
                else: nw.append(w[j]); j += 1
            w = nw
        r = [s.ids[x] for x in w]
        if len(s.cache) < 3_000_000: s.cache[p] = r
        return r
    def decode(s, toks): return "".join(s.vocab[t] for t in toks)

# The key a word is looked up by is the language's to say (lang/: stem). The keys cut are kept here to be cut once.
_sc = {}; STEMS = 200_000                         # the stems cut are kept to be cut once; no more of them than this, so that a long life of the model does not fill its memory
def stem(w):
    r = _sc.get(w)
    if r is not None: return r
    x = L.stem(w)
    if len(_sc) >= STEMS: _sc.clear()
    _sc[w] = x; return x
def stems(text): return [t for t in (stem(w) for w in WORD.findall(text)) if t]
def language(d, write=False):                        # a store is built with the keys of one language pack and must be read with the same: data/kb/lang.json says which
    f = os.path.join(d, "lang.json"); mine = {"lang": L.__name__.split(".")[-1], "stems": L.STEMS}
    if os.path.exists(f):
        with open(f, encoding="utf-8") as src: its = json.load(src)
        if its != mine: raise SystemExit(f"the store {d} was built with the language {its}, and it is read with {mine}: its indexes hold other keys")
    elif write: json.dump(mine, open(f, "w", encoding="utf-8"))
def tokenizer(d, tokp, write=False, pour=False):     # the texts of a store are the tokens of one tokenizer: data/kb/tok.sha keeps the digest of its vocabulary and merges
    f = os.path.join(d, "tok.sha")
    with open(tokp, encoding="utf-8") as src: m = json.load(src)
    mine = hashlib.sha256(json.dumps([m["vocab"], m["merges"]], ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
    # pour: the loader asks. It ends every sentence by the token 1 and the model cuts the sentences by it (kb/kb.py): the token 1 is the end of a line, which no sentence holds
    if (write or pour) and m["vocab"][1:2] != ["\n"]: raise SystemExit(f"{tokp}: the token 1 of this tokenizer is {json.dumps(m['vocab'][1:2], ensure_ascii=False)}, not the end of a line. The loader ends every sentence by the token 1: a word of a text would be read as the end of a sentence")
    # It must write every text the template allows, before a store takes one (kb/pour.py writes the tokens after the store of the world took the events): a sign that is
    # no token becomes the token «�», and every merge makes a piece that is a token. With these two, cutting a word (Tok.piece) ends in tokens whatever the word is.
    if write or pour:
        v = set(m["vocab"]); odd = next((x for x in m["merges"] if len(x) != 2 or x[0] + x[1] not in v), None)
        if "�" not in v or odd is not None: raise SystemExit(f"{tokp}: this tokenizer cannot write every text: " + ("it has no token «�» for a sign that is no token" if "�" not in v else f"its merge {json.dumps(odd, ensure_ascii=False)} makes a piece that is no token"))
    if os.path.exists(f):
        with open(f, encoding="utf-8") as src: its = src.read().strip()
        if its != mine: raise SystemExit(f"the store {d} holds the tokens of the tokenizer {its[:12]}, and {tokp} is the tokenizer {mine[:12]}: its texts would be read as other words")
    elif write: open(f, "w", encoding="utf-8").write(mine + "\n")      # written by the loader when a pour is taken (kb/pour.py); a store built before this record has none, and is read with any tokenizer until then
