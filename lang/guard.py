# guard.py - does the core hold a word of a language? It must not (lang/__init__.py). Every string of the code of
# kb/*.py is looked at, to the last line; the self-tests (the bodies of selftest and check, and the files *_test.py) are
# examples and are not counted.
# A file of LEFT would be one known to hold language and not cleaned yet, said aloud every time: there is none now.
#
# usage: python3 -I lang/guard.py            exit 1 when a file outside LEFT holds a word of a language
import sys, os, re, glob, io, tokenize
HERE = os.path.dirname(os.path.abspath(__file__)); LETTERS = re.compile("[Ѐ-ӿ]")     # Cyrillic; another language pack adds its own letters
LEFT = {}                                            # nothing is left: a file named here would hold language and be said aloud every time
def strings(path):                                   # the lines of the code that hold a word of a language
    src = open(path, encoding="utf-8").read(); lines = src.split("\n"); test = set(); inside = False
    for i, l in enumerate(lines):                    # a self-test is the body of selftest() or check(): from its "def" to the next line that begins at the margin
        if re.match(r"def (selftest|check)\(", l): inside = True
        elif inside and l[:1] not in ("", " ", "\t", "#"): inside = False
        if inside: test.add(i + 1)
    return sorted({t.start[0] for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type == tokenize.STRING and LETTERS.search(t.string) and t.start[0] not in test})
if __name__ == "__main__":
    bad = 0
    for f in sorted(glob.glob(os.path.join(HERE, "..", "kb", "*.py"))):
        n = os.path.basename(f)
        if n.endswith("_test.py"): continue
        L = strings(f)
        if L and n in LEFT: print(f"  NOT CLEAN YET  kb/{n}: {len(L)} lines - {LEFT[n]}")
        elif L: print(f"  HOLDS LANGUAGE kb/{n}: lines {L}"); bad += 1
    print("guard: the core holds no word of a language" + (f", but for {len(LEFT)} old files said above" if LEFT else "") if not bad else f"guard: {bad} files of the core hold language"); sys.exit(1 if bad else 0)
