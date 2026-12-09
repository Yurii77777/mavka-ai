# guard.py - does the core hold a word of a language? It must not (lang/__init__.py). Every string of the code of
# kb/*.py is looked at, to the last line: a plain string, the text inside an f-string or a template string, and the
# letters written as escapes (\u, \U, \N{...}). An escape in a raw string counts too: a pattern reads it as the letter.
# A check that takes an argument is code of the core, and is looked at.
# What is NOT guarded. A language is known here by its letters alone, and only the letters of the installed language
# packs are searched: Cyrillic (lang/uk). A word of English passes, and so does a word in any other alphabet. The
# comments are not looked at. The self-tests are examples and are not counted: the body of a selftest() or check()
# that takes no argument and is called from the "__main__" block of its own file, and the files *_test.py. The C files
# of kb/ are not read.
#
# usage: python3 -I lang/guard.py [FILE ...]   exit 1 when a file holds a Cyrillic letter in a string; FILE: these files in place of kb/*.py
import sys, os, re, glob, io, ast, tokenize, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); LETTERS = re.compile(r"[Ѐ-ӿ]")     # Cyrillic; another language pack adds its own letters
ESC = re.compile(r"\\(\\|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|N\{[^}]*\})")      # an escape that stands for a letter; a doubled backslash is read first, what follows it is text
TEXT = {getattr(tokenize, n) for n in ("STRING", "FSTRING_MIDDLE", "TSTRING_MIDDLE") if hasattr(tokenize, n)}      # the tokens this Python has: the text between the braces of an f-string or of a template string is a token of its own
def letter(m):
    x = m.group(1)
    if x == "\\": return ""
    try: return unicodedata.lookup(x[2:-1]) if x[0] == "N" else chr(int(x[1:], 16))
    except (KeyError, ValueError, OverflowError): return ""
def held(src):                                       # the code -> the lines of every text that holds a letter, as it is or as an escape
    return [t.start[0] for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type in TEXT and LETTERS.search(ESC.sub(letter, t.string))]
def tests(src):                                      # the lines of the self-tests: a selftest() or check() of no argument that the "__main__" block of the file calls
    tree = ast.parse(src); main = [n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"]
    called = {c.func.id for m in main for c in ast.walk(m) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and not c.args and not c.keywords}
    return {i for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in ("selftest", "check") and f.name in called and not ast.unparse(f.args) for i in range(f.lineno, f.end_lineno + 1)}
def strings(path):                                   # the lines of the code that hold a word of a language
    src = open(path, encoding="utf-8").read(); test = tests(src); return sorted({n for n in held(src) if n not in test})
if __name__ == "__main__":
    bad = 0; given = sys.argv[1:]; what = "kb/*.py" if not given else ", ".join(given)
    for f in given or sorted(glob.glob(os.path.join(HERE, "..", "kb", "*.py"))):
        n = os.path.basename(f)
        if n.endswith("_test.py") and not given: continue
        L = strings(f)
        if L: print(f"  HOLDS LANGUAGE {f if given else 'kb/' + n}: lines {L}"); bad += 1
    print(f"guard: no Cyrillic in the strings of {what}" if not bad else f"guard: {bad} files of {what} hold Cyrillic in a string"); sys.exit(1 if bad else 0)
