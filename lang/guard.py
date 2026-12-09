# guard.py - does the core hold a word of a language? It must not (lang/__init__.py). Every string of the code of
# kb/*.py is looked at, to the last line: a plain string, the text inside an f-string or a template string, and the
# letters written as escapes (\u, \U, \N{...}). A raw string that only shows an escape as text holds no letter.
# A check that takes an argument is code of the core, and is looked at.
# What is NOT guarded. A language is known here by its letters alone, so a word of English passes. The comments are
# not looked at. The self-tests are examples and are not counted: the bodies of selftest() and check() that take no
# argument, and the files *_test.py. The C files of kb/ are not read.
# A file of LEFT would be one known to hold language and not cleaned yet, said aloud every time: there is none now.
#
# usage: python3 -I lang/guard.py [FILE ...]   exit 1 when a file outside LEFT holds a word of a language; FILE: these files in place of kb/*.py
import sys, os, re, glob, io, tokenize, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); LETTERS = re.compile(r"[Ѐ-ӿ]")     # Cyrillic; another language pack adds its own letters
ESC = re.compile(r"\\(\\|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|N\{[^}]*\})")      # an escape that stands for a letter; a doubled backslash is read first, what follows it is text
T = lambda *names: {getattr(tokenize, n) for n in names if hasattr(tokenize, n)}      # the tokens this Python has: the text between the braces of an f-string or of a template string is a token of its own
TEXT = T("STRING", "FSTRING_MIDDLE", "TSTRING_MIDDLE"); OPEN = T("FSTRING_START", "TSTRING_START"); CLOSE = T("FSTRING_END", "TSTRING_END")
def raw(prefix): return bool(set(prefix.lower()) & {"r", "b"})      # in a raw string and in bytes an escape of a letter is text
def letter(m):
    x = m.group(1)
    if x == "\\": return ""
    try: return unicodedata.lookup(x[2:-1]) if x[0] == "N" else chr(int(x[1:], 16))
    except (KeyError, ValueError, OverflowError): return ""
def held(src):                                       # the code -> the lines of every text that holds a letter, as it is or as an escape
    out = []; inside = []
    for t in tokenize.generate_tokens(io.StringIO(src).readline):
        if t.type in OPEN: inside.append(raw(t.string.rstrip("'\"")))
        elif t.type in CLOSE: inside.pop()
        elif t.type in TEXT:
            r = inside[-1] if t.type != tokenize.STRING else raw(re.match(r"[A-Za-z]*", t.string).group())
            if LETTERS.search(t.string if r else ESC.sub(letter, t.string)): out.append(t.start[0])
    return out
LEFT = {}                                            # nothing is left: a file named here would hold language and be said aloud every time
def strings(path):                                   # the lines of the code that hold a word of a language
    src = open(path, encoding="utf-8").read(); lines = src.split("\n"); test = set(); inside = False
    for i, l in enumerate(lines):                    # a self-test is the body of selftest() or check(): from its "def" to the next line that begins at the margin
        if re.match(r"def (selftest|check)\(\)", l): inside = True
        elif inside and l[:1] not in ("", " ", "\t", "#"): inside = False
        if inside: test.add(i + 1)
    return sorted({n for n in held(src) if n not in test})
if __name__ == "__main__":
    bad = 0
    for f in sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, "..", "kb", "*.py"))):
        n = os.path.basename(f)
        if n.endswith("_test.py") and not sys.argv[1:]: continue
        L = strings(f)
        if L and n in LEFT: print(f"  NOT CLEAN YET  kb/{n}: {len(L)} lines - {LEFT[n]}")
        elif L: print(f"  HOLDS LANGUAGE kb/{n}: lines {L}"); bad += 1
    print("guard: the core holds no word of a language" + (f", but for {len(LEFT)} old files said above" if LEFT else "") if not bad else f"guard: {bad} files of the core hold language"); sys.exit(1 if bad else 0)
