# say_shadow.py - the measure of sentences, in shadow: nothing here is joined to the model.
# A fact of the graph (a thing, a concept, a value) and a saying of the teacher (lang/uk/sayings.jsonl) go to the grammar
# (lang/uk/speak.py); it gives a sentence or says why it gives none. Measured, on facts taken by a fixed rule:
#   said            how many facts get a sentence, and why the others get none
#   the place       was the place after its preposition ever written so in the texts of the store? (teacher/forms_count.py)
#                   The grammar took the form from the dictionary; the texts are another witness. A place nobody wrote
#                   of is not a wrong form: the number is a floor.
#   the verb        the article of the thing writes the same verb in the past: in the gender we chose, or in another?
# usage: python3 -I teacher/say_shadow.py <store> <forms.sqlite> [facts of a concept=1500]
import sys, os, json, sqlite3, zlib, re
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "lang", "uk"))
import speak
def main(d, forms, n=1500):
    w = sqlite3.connect("file:" + os.path.join(d, open(d + "/world").read().strip()) + "?mode=ro", uri=True); g = sqlite3.connect(f"file:{d}/graph.sqlite?mode=ro", uri=True); F = sqlite3.connect(f"file:{forms}?mode=ro", uri=True)
    norm = lambda x: x.lower().replace("’", "'").replace("ʼ", "'")
    def count(x, before=None):                       # how often the texts write a form; after a preposition: how often right after it ("в" and "у" are one preposition)
        if before: return F.execute("select coalesce(sum(n), 0) from pair where p in (?, ?) and w = ?", (before, {"в": "у", "у": "в"}.get(before, before), norm(x))).fetchone()[0]
        return (F.execute("select n from word where w = ?", (norm(x),)).fetchone() or (0,))[0]
    S = speak.Speaker(count=count); say = {r["concept"]: r["say"] for r in map(json.loads, open(os.path.join(HERE, "..", "lang", "uk", "sayings.jsonl"), encoding="utf-8"))}
    art = lambda a: w.execute("select sid, label from art where id = ?", (a,)).fetchone(); tot = Counter()
    for concept, parts in say.items():
        rows = g.execute("select src, dst, key, val from edge where fact and concept = ? and (src * 7919) % 53 = 0 order by src limit ?", (concept, n)).fetchall()
        why = Counter(); said = []; place = next((p for p in parts if p.get("value") == "at"), None); verb = next((p["verb"] for p in parts if "verb" in p), None); att = 0; vs = Counter(); ex = []; odd = []
        for src, dst, key, val in rows:
            sid, label = art(src); r = w.execute("select gender, number from referent where art = ?", (src,)).fetchone() or ("", "")
            value = art(dst)[1] if dst is not None else (key if any(p.get("value") == "number" for p in parts) else val)
            t, y = S.say(parts, label, value, r[0], r[1]); why[y or "said"] += 1
            if not t: continue
            said.append(t)
            if len(ex) < 6 and len(said) % 40 == 1: ex.append(t)
            if place:                                # the words after the verb: the preposition, then the place in its case
                tail = norm(t[len(label):].rstrip(".")).split()[1:]; pr, first, more = (tail + ["", ""])[0], (tail + ["", ""])[1], tail[2:]
                ok = count(first, pr) and all(count(x) for x in more); att += bool(ok)      # after the preposition the sentence has, whichever it is
                if not ok and len(odd) < 12: odd.append(t)
            if verb:                                 # what the article itself writes
                mine = norm(t[len(label):]).split()[0]; P = [f for p in S.m.parse(verb) for f in p.lexeme if "past" in f.tag and f.tag.gender]; G = {f.word: f.tag.gender for f in P}
                seen = {G[x] for b, in w.execute("select body from passage where thing = ?", (sid,)) for s in json.loads(zlib.decompress(b)) for x in re.findall(r"[^\W\d_]+", norm(s)) if x in G}
                vs["the article writes no such verb" if not seen else "the article writes both" if len(seen) > 1 else "the same gender" if G.get(mine) in seen else "ANOTHER gender"] += 1
        k = len(rows); tot["facts"] += k; tot["said"] += len(said)
        print(f"\n{concept}: {k} facts, said {len(said)} ({len(said) / max(k, 1):.3f})"); [print(f"    not said: {y}: {c}") for y, c in why.most_common() if y != "said"]
        if place: print(f"  the place after its preposition, as the texts write it: {att} of {len(said)} ({att / max(len(said), 1):.3f})")
        if verb: print("  the verb against the article: " + ", ".join(f"{a}: {c}" for a, c in vs.most_common()))
        [print("    " + t) for t in ex]
        if odd: print("  never written so in the texts:"); [print("    " + t) for t in odd]
    print(f"\nall: {tot['facts']} facts, said {tot['said']} ({tot['said'] / max(tot['facts'], 1):.3f})")
if __name__ == "__main__":
    a = sys.argv[1:]; none = [f for f in (a[0] + "/world", a[0] + "/graph.sqlite", a[1]) if not os.path.isfile(f)] if len(a) in (2, 3) else []
    if len(a) not in (2, 3) or none or not all(x.isdigit() for x in a[2:]): sys.exit("usage: say_shadow.py <store> <forms.sqlite> [facts of a concept=1500]" + (f"\n  no file {none[0]}" if none else ""))
    main(a[0], a[1], *map(int, a[2:]))
