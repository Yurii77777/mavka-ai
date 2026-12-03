# wdata.py - lessons for the writer, cut from plain sentences with no human labels.
# One lesson: "words of the subject : the fact > the sentence". The fact is a name, a number or a rare word of the
# sentence; the subject is 2-4 other words of it. The network learns to write a sentence that says the given fact
# about the given subject. usage: python3 -I kb/wdata.py data/train.txt data/tok.json data/w/w.train.u16
import sys, os, random, array
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Tok, WORD, stem
from kb import QSTOP
src, tokp, out = sys.argv[1:4]; tk = Tok(tokp); rnd = random.Random(1); a = array.array("H"); n = 0
def lesson(words_subject, fact, sentence=""): return f"{' '.join(words_subject)} : {fact} > {sentence}"
if __name__ == "__main__":
    for line in open(src, encoding="utf-8", errors="replace"):
        s = line.strip(); ws = WORD.findall(s)
        if len(ws) < 5: continue
        names = [w for i, w in enumerate(ws) if i > 0 and (w[0].isupper() or w[0].isdigit()) and len(w) > 1]
        plain = [w for w in ws[1:] if len(w) > 4 and w[0].islower() and stem(w) not in QSTOP]
        pool = names if names and rnd.random() < 0.75 else plain
        if not pool: continue
        fact = rnd.choice(pool); subj = [w for w in ws if len(w) > 3 and w != fact and stem(w) not in QSTOP]
        if len(subj) < 2: continue
        k = rnd.randint(2, min(4, len(subj))); pick = sorted(rnd.sample(range(len(subj)), k)); t = tk.encode(lesson([subj[i] for i in pick], fact, s))
        if len(t) > 62: continue
        a.extend(t); a.append(1); n += 1
    a.tofile(open(out, "wb")); print(f"{out}: {n} lessons, {len(a)/1e6:.1f}M tokens")
