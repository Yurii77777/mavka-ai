# common.py - what ingest and query must agree on: the tokenizer, the sentence splitter, the stemmer.
import re, json
PIECE = re.compile(r" ?\w+|[^\w]")
WORD = re.compile(r"\w+")
# a sentence ends at . ! ? … followed by a space and a capital letter, a digit, a quote or a bracket
SENT = re.compile(r"(?<=[.!?…])\s+(?=[А-ЯІЇЄҐA-Z«\"(\d])")
ABBR = re.compile(r"(?:\b[А-ЯІЇЄҐA-Zа-яіїєґ]\.|\b(?:ім|див|напр|тис|млн|млрд|род|бл|нар|пом|проф|акад|вул|обл|св|ст|рр|пор|англ|нім|фр|лат|рос|укр|грец|італ|ісп|пол|гр|др)\.)$")

def sentences(par):
    out = []
    for s in SENT.split(par):
        if out and (ABBR.search(out[-1]) or len(out[-1]) < 25): out[-1] += " " + s    # do not cut after an abbreviation or an initial
        else: out.append(s)
    return out

class Tok:
    def __init__(s, path):
        m = json.load(open(path, encoding="utf-8")); s.vocab = m["vocab"]; s.ids = {t: i for i, t in enumerate(s.vocab)}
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
    def encode(s, text):
        out = []
        for p in PIECE.findall(text): out += s.piece(p)
        return out
    def decode(s, toks): return "".join(s.vocab[t] for t in toks)

# A crude Ukrainian stemmer: drop the reflexive ending, drop one inflection ending, keep at most 6 letters.
SUF = sorted("ями ами ові еві єві ого ому ими іми ої ою ею єю ій ий их іх ім им ах ях ів їв ев ов ям ам ом ем єм ую юю ая яя еє ла ло ли ти ть в а у і и о е я ю ь й є ї".split(), key=len, reverse=True)
_sc = {}; STEMS = 200_000                         # the stems cut are kept to be cut once; no more of them than this, so that a long life of the model does not fill its memory
def stem(w):
    r = _sc.get(w)
    if r is not None: return r
    x = w.lower().replace("'", "").replace("’", "").replace("ʼ", "").replace("_", "")
    if x and "а" <= x[-1] <= "ї" or x[-1:] in "ґє":
        if len(x) > 5 and (x.endswith("ся") or x.endswith("сь")): x = x[:-2]
        for s in SUF:
            if x.endswith(s) and len(x) - len(s) >= 3: x = x[:-len(s)]; break
        x = x[:6]
    else: x = x[:10]
    if len(_sc) >= STEMS: _sc.clear()
    _sc[w] = x; return x
def stems(text): return [t for t in (stem(w) for w in WORD.findall(text)) if t]
