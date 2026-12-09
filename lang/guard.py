# guard.py - does the core hold a word of a language? It must not (lang/__init__.py). Every string of the code of
# kb/*.py is looked at, to the last line: a plain string, the text inside an f-string or a template string, and the
# letters written as escapes (\u, \U, \N{...}). An escape in a raw string, or behind a doubled backslash in a plain
# one, counts too: a pattern reads it as the letter. A bytes literal is read as UTF-8, its \x and octal escapes with it.
# A check that takes an argument is code of the core, and is looked at.
# What the guard CANNOT see. It reads the literals of the code, one by one, and runs nothing. So it does not see:
#   - a letter made when the code runs: chr(), a text joined of parts, bytes decoded from numbers, base64 or another
#     encoding than UTF-8, a letter cut between two literals, "\xd0\xb0" in a plain string turned to bytes and decoded;
#   - a word read from a file, the environment or the store (that is where a language pack is to come from);
#   - a word in other letters: only Cyrillic (lang/uk) is searched, the blocks U+0400-U+052F, U+1C80-U+1C8F,
#     U+2DE0-U+2DFF, U+A640-U+A69F. A word of English passes, and a transliterated one;
#   - the comments, the files *_test.py, the C files of kb/, and any file outside kb/*.py;
#   - the self-tests, which are examples: the body (not the definition before it: its annotation is looked at) of a selftest() or check() that takes no argument, is called from
#     the "__main__" block of its own file and is named nowhere else in the files looked at - not in the rest of its
#     file (the "else" arm of that block is of the rest), and anywhere in another file not as MODULE.check or "from MODULE import check". A module is
#     told by the last part of its name: "from kb.sample import check", "from .sample import check" and "kb.sample.check" all name the check of sample.py.
#     A self-test reached under another name (import MODULE as M, getattr, a name from a string) is not seen, and stays exempt.
# The guard stops a word written into the core by oversight. It does not stop one hidden on purpose.
#
# usage: python3 -I lang/guard.py [FILE ...]   exit 1 when a file holds a Cyrillic letter in a string; FILE: these files in place of kb/*.py
import sys, os, re, glob, io, ast, tokenize, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__)); LETTERS = re.compile("[\u0400-\u052f\u1c80-\u1c8f\u2de0-\u2dff\ua640-\ua69f]")     # Cyrillic and its extended blocks; another language pack adds its own letters
ESC = re.compile(r"\\(\\|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8}|N\{[^}]*\})")      # an escape that stands for a letter; a doubled backslash is read first, what follows it is text
NAMES = ("selftest", "check"); OCT = re.compile(rb"\\(?:x([0-9a-fA-F]{2})|([0-7]{1,3}))")      # a byte written as an escape
TEXT = {getattr(tokenize, n) for n in ("STRING", "FSTRING_MIDDLE", "TSTRING_MIDDLE") if hasattr(tokenize, n)}      # the tokens this Python has: the text between the braces of an f-string or of a template string is a token of its own
def letter(m):
    x = m.group(1)
    if x == "\\": return ""
    try: return unicodedata.lookup(x[2:-1]) if x[0] == "N" else chr(int(x[1:], 16))
    except (KeyError, ValueError, OverflowError): return ""
def held(src):                                       # the code -> the place (line, column) of every text that holds a letter, as it is or as an escape
    twice = lambda x: (x, x.replace("\\\\", "\\"))      # the text of the code, and the same as a pattern reads it: a doubled backslash is one
    def texts(t):                                    # a token -> the texts it may stand for
        out = [ESC.sub(letter, x) for x in twice(t.string)]
        if t.type == tokenize.STRING and "b" in re.match("[A-Za-z]*", t.string).group().lower():      # bytes: what they say as UTF-8, as they are and with the escapes a raw literal or a doubled backslash keeps
            b = ast.literal_eval(t.string); out += [x.decode("utf-8", "ignore") for x in (b, OCT.sub(lambda m: bytes([int(m.group(1), 16) if m.group(1) else int(m.group(2), 8) & 255]), b.replace(b"\\\\", b"\\")))]
        return out
    return [t.start for t in tokenize.generate_tokens(io.StringIO(src).readline) if t.type in TEXT and any(LETTERS.search(x) for x in texts(t))]
def parts(src):                                      # the code -> (its tree, every node of the "__main__" arm of its tests of __name__, every node of the rest); the "else" arm of such a test runs on import: it is of the rest
    tree = ast.parse(src); main = [n for n in tree.body if isinstance(n, ast.If) and ast.unparse(n.test) == "__name__ == '__main__'"]
    return tree, [x for m in main for b in m.body for x in ast.walk(b)], [x for n in tree.body for b in (n.orelse if n in main else [n]) for x in ast.walk(b)]
def far(src):                                        # the self-tests of other files that this file names, its "__main__" block too: {(module, name)}
    rest = list(ast.walk(parts(src)[0])); last = lambda v: v.id if isinstance(v, ast.Name) else v.attr if isinstance(v, ast.Attribute) else None      # the module is the last part of a dotted name: kb.sample.check is the check of sample
    out = {(last(x.value), x.attr) for x in rest if isinstance(x, ast.Attribute) and x.attr in NAMES and last(x.value)}
    return out | {((x.module or "").rsplit(".", 1)[-1], a.name) for x in rest if isinstance(x, ast.ImportFrom) for a in x.names if a.name in NAMES}
def tests(src, used=()):                             # the bodies of the self-tests, each from its first statement to its end [((line, column), (line, column))]: a selftest() or check() of no argument that the "__main__" block of the file calls, and nothing else names (used: the names other files use)
    tree, main, rest = parts(src); used = set(used) | {x.id for x in rest if isinstance(x, ast.Name) and x.id in NAMES}
    called = {c.func.id for c in main if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and not c.args and not c.keywords}
    col = lambda n: len(src.split("\n")[n.lineno - 1].encode("utf-8")[:n.col_offset].decode("utf-8"))      # the tree counts a column in bytes, a token in letters
    return [((f.body[0].lineno, col(f.body[0])), (f.end_lineno + 1, 0)) for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in NAMES and f.name in called and f.name not in used and not ast.unparse(f.args)]      # the line of the definition is not of the body: an annotation is text of the core
def strings(src, used=()):                           # the lines of the code that hold a word of a language
    test = tests(src, used); return sorted({at[0] for at in held(src) if not any(a <= at < b for a, b in test)})
if __name__ == "__main__":
    bad = 0; given = sys.argv[1:]; what = "kb/*.py" if not given else ", ".join(given); none = [f for f in given if not os.path.isfile(f)]
    if none: sys.exit(f"usage: guard.py [FILE ...]\n  no file {none[0]}")
    src = {f: open(f, encoding="utf-8").read() for f in given or sorted(glob.glob(os.path.join(HERE, "..", "kb", "*.py")))}; named = {x for f in src for x in far(src[f])}
    for f in src:
        n = os.path.basename(f)
        if n.endswith("_test.py") and not given: continue
        L = strings(src[f], {name for m, name in named if m == n[:-3]})
        if L: print(f"  HOLDS LANGUAGE {f if given else 'kb/' + n}: lines {L}"); bad += 1
    print(f"guard: no Cyrillic in the strings of {what}" if not bad else f"guard: {bad} files of {what} hold Cyrillic in a string"); sys.exit(1 if bad else 0)
