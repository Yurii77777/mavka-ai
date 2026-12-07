# vesum.py - what a verb and a preposition govern, taken from the dictionary that says it: VESUM (the Large Electronic
# Dictionary of Ukrainian, github.com/brown-uk/dict_uk), not guessed from texts.
#
# The school grammar gives the rule: a transitive verb governs the accusative with no preposition ("покласти що?");
# a verb that does not is intransitive and has nothing it is done to ("приїхати"). Which verb is which is a fact of
# the dictionary: VESUM marks every verb with the cases it governs (rv_zna - the accusative, rv_rod - the genitive,
# rv_dav - the dative, rv_oru - the instrumental, rv_mis - the locative, rv_inf - an infinitive), and every
# preposition likewise.
#
# The table is derived data of a dictionary under CC BY-NC-SA 4.0: it is kept beside the store (data/vesum/), not in
# the repository. The reader (teacher/utter.py) reads it when it is there.
#
# usage: python3 -I teacher/vesum.py data/vesum/dict_corp_vis.txt.bz2 data/vesum/government.json
import sys, bz2, json, re, collections
CASE = {"rv_naz": "nomn", "rv_rod": "gent", "rv_dav": "datv", "rv_zna": "accs", "rv_oru": "ablt", "rv_mis": "loct", "rv_inf": "infn"}
def read(path):                                      # -> ({verb: the cases it governs}, {preposition: the cases it governs}, how many verbs the dictionary has)
    V = {}; P = {}; n = 0
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for l in f:
            if l[0] == " ": continue                 # a form of the word above
            w, _, rest = l.strip().partition(" "); tag, _, note = rest.partition("#"); tag = tag.strip()
            if not (tag.startswith("verb") and ":inf" in tag) and not tag.startswith("prep"): continue
            gov = sorted({CASE[x] for x in re.findall(r"rv_[a-z]+", note) if x in CASE})
            if tag.startswith("prep"): P[w] = sorted(set(P.get(w, [])) | set(gov))
            else:
                n += 1
                if "rv_" in note: V[w] = sorted(set(V.get(w, [])) | set(gov))
    return V, P, n
if __name__ == "__main__":
    V, P, n = read(sys.argv[1]); json.dump({"source": "VESUM (brown-uk/dict_uk), dict_corp_vis.txt", "verbs": V, "preps": P}, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False)
    c = collections.Counter("governs the accusative" if "accs" in g else "does not" for g in V.values())
    print(f"{n} verbs in the dictionary; the government is said for {len(V)}: {dict(c)}; {len(P)} prepositions")
