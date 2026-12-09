# mark.py - is an answer right? The one measure of the project: the exams, the lessons and experience all ask it here.
#
# A question file is typed: "question <tab> key". The key is what the teacher takes for a right answer; several ways of
# being right are divided by "|". A way is one of three kinds:
#
#   a name     Вінчі | Ла-Манш | Сполучен     the answer holds these words, in this order, each beginning as written.
#                                             A word of the key is written without its ending ("Поланськ" is right for
#                                             "Поланський" and "Поланського"), so it must begin a word of the answer:
#                                             "Лі" is not inside "Галілей", "Рим" is not inside "Крим".
#   a number   1685 | 8848 | -12 | 1.5        the answer is this very number: 1685 is not 16850 and not 168, 12 is not -12,
#                                             1.59 is not 1.5. The fraction is written after a point or a comma. The sign is
#                                             "-", the minus of the printers (U+2212) or "+"; in a text it is a sign only where
#                                             no letter or digit stands before it: "1939-1945" holds 1945, not -1945.
#   a range    385000..386000                 the answer is a number between the two, the ends count. For what is measured
#                                             and changes, or is given differently by different books: an area, a population.
#
# The letters "ґ" and "г" are one letter here and the apostrophe is not a letter: a name is written both ways in the
# store ("Деґа", "Дега"), and the measure must not punish the spelling. Nothing else is forgiven.
# A number, in an answer and in a key, may be written with spaces and a comma ("2 505 000", "603,7"); in an answer also
# with a word of size ("1,4 млн", "603 тис"). An answer that is not a number is not right for a number. A key of several
# words with digits that is no such number ("9 березня 1814", "2020 123") is a name: its words, in order.
#
# A traced file has two more columns: "question <tab> key <tab> thing <tab> concept". The thing is the title of the
# article the question is about, the concept is the one of the textbook that holds the answer. Such a file is read
# as any other by read(); traced() gives the two labels too (kb/cover.py follows the bond by them).
#
# What the measure does not see, and says so (weak): a name key of one or two letters ("Ма", "Лі") begins many words.
#
# usage: python3 kb/mark.py                       checks the measure on the examples below
#   right(answer, key)    is the answer right?              within(text, key)    does the text hold a right answer? (for the search)
#        python3 kb/mark.py FILE [FILE ...]       reads the keys of question files: how many of each kind, which are weak, which are broken
import re, sys, os
from fractions import Fraction
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lang; L = lang.pack()
SIZE = L.SIZES                                       # the words of size after a number: the language says them (lang/)
WORD = re.compile(r"[^\W_]+")
plain = L.fold                                       # the spellings the measure does not tell apart: the language says them
def words(t): return WORD.findall(plain(t))
# The digits of a whole number. Digits divided by spaces are ONE number only when they are written as thousands: a first
# group of one to three digits, then groups of exactly three, one space before each, no digit before the first group and
# none after the last. Else a number ends where its digits end. "1 234 567" is one number; "2020 123" is two, a year and
# a number (2020 is no first group); "2020 12345" is 2020 and 12345 (12345 is no group of three).
WHOLE = r"\d{1,3}(?:[\s\u00a0\u202f]\d{3})+(?!\d)|\d+"
def number(t):                                       # the number an answer says, exactly (a fraction: two large numbers one apart are two numbers), or None
    m = re.fullmatch(r"\s*([-+\u2212])?(" + WHOLE + r")(?:[.,](\d+))?\s*([^\W\d_]+)?\.?\s*", t)
    if not m: return None
    x = Fraction(re.sub(r"\D", "", m.group(2)) + ("." + m.group(3) if m.group(3) else "")) * (-1 if m.group(1) in ("-", "\u2212") else 1)
    if m.group(4) is None: return x
    return x * Fraction(SIZE[m.group(4).lower()]) if m.group(4).lower() in SIZE else None
def dialogs(path):                                   # a notebook of dialogs: turns a line each, dialogs divided by an empty line -> [[turn, ...], ...]
    out = [[]]                                       # a turn: {"q", "key", "thing", "concept", "from": (where the thing is from, where the concept is from), "full"}; a line has all seven columns, some of them empty
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        l = l.rstrip("\n")
        if l.startswith("#"): continue
        if not l.strip():
            if out[-1]: out.append([])
            continue
        p = [x.strip() for x in l.split("\t")]
        if len(p) != 7 or not p[0] or not p[1]: sys.exit(f"{path}, line {n}: seven columns are needed (question, key, thing, concept, where the thing is from, where the concept is from, the full question); the question and the key are not empty\n  {l}")
        out[-1].append({"q": p[0], "key": p[1], "thing": p[2], "concept": p[3], "from": (p[4] or "here", p[5] or "here"), "full": p[6]})
    return [d for d in out if d]
NUM = re.compile(r"[-+\u2212]?(?:" + WHOLE + r")(?:[.,]\d+)?")      # a key that is a number: whole, or with a sign, or with a fraction ("-12", "\u221212", "+12", "1.5", "603,7"), its digits written as WHOLE says ("2 505 000", "17 098 246,5")
def val(w): return Fraction(re.sub(r"\s", "", w).replace(",", ".").replace("\u2212", "-"))      # the number such a key says, exactly
def kind(way):                                       # a way of being right -> "number", "range", "name", or None when it is broken
    w = way.strip()
    if NUM.fullmatch(w): return "number"
    if re.fullmatch(r"\d+\.\.\d+", w): lo, hi = map(int, w.split("..")); return "range" if lo <= hi else None
    return "name" if words(w) and not re.search(r"\d\s*\.\.|\.\.\s*\d", w) else None
def held(answer, way):                               # the words of a name key stand in the answer, in order, each beginning a word
    a = words(answer); k = words(way)
    return any(all(a[i + j].startswith(x) for j, x in enumerate(k)) for i in range(len(a) - len(k) + 1))
def right(answer, key):                              # is the answer right by the key?
    if not answer: return False
    x = number(answer)
    for way in key.split("|"):
        w = way.strip(); kd = kind(w)
        if kd == "number" and x is not None and x == val(w): return True
        if kd == "range" and x is not None and int(w.split("..")[0]) <= x <= int(w.split("..")[1]): return True
        if kd == "name" and held(answer, w): return True
    return False
def within(text, key):                              # does a text (a sentence, a passage) hold a right answer? a lenient measure: for the search, not for the answer
    nums = [number(m) for m in re.findall(r"(?:(?<!\w)[-+\u2212])?(?<!\d)(?:" + WHOLE + r")(?:[.,]\d+)?(?:\s*(?:" + "|".join(SIZE) + r")\b)?", text, re.I)]      # the same words of size, written the same ways, as number() reads
    for way in key.split("|"):
        w = way.strip(); kd = kind(w)
        if kd == "name" and held(text, w): return True
        if kd == "number" and val(w) in nums: return True
        if kd == "range" and any(x is not None and int(w.split("..")[0]) <= x <= int(w.split("..")[1]) for x in nums): return True
    return False
def weak(key):                                       # a key that chance satisfies too easily: every way of it a name of one or two letters
    ways = [w.strip() for w in key.split("|")]
    return all(kind(w) == "name" and len("".join(words(w))) <= 2 for w in ways)
def traced(path, must=False):                        # a question file -> [(question, key, thing, concept)]; the two labels are None in a file of two columns
    out = []
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        if not l.strip(): continue
        p = l.rstrip("\n").split("\t")
        if len(p) not in ((4,) if must else (2, 4)) or not all(x.strip() for x in p): sys.exit(f"{path}, line {n}: {'four columns are needed (question, key, thing, concept)' if must else 'two columns are needed (question, key), or four (question, key, thing, concept)'}\n  {l.rstrip()}")
        bad = [w for w in p[1].split("|") if kind(w) is None]
        if bad: sys.exit(f"{path}, line {n}: the key has a way that is neither a name, a number nor a range: «{bad[0]}»\n  {l.rstrip()}")
        out.append((p[0], p[1], p[2], p[3]) if len(p) == 4 else (p[0], p[1], None, None))
    return out
def read(path): return [(q, k) for q, k, _, _ in traced(path)]      # a question file -> [(question, key)]; a line that breaks the template stops the reading
def nested(path):                                    # a notebook of nested questions -> [{"q", "key", "kind", "anchor", "steps": [(concept, title or None)], "hopq"}]; a line has five columns, or six with the questions of the hops
    out = []
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        l = l.rstrip("\n")
        if l.startswith("#") or not l.strip(): continue
        p = [x.strip() for x in l.split("\t")]
        if len(p) not in (5, 6) or not all(p[:3]): sys.exit(f"{path}, line {n}: five columns are needed (question, key, reading, anchor, steps), or six (the questions of the hops); the question, the key and the reading are not empty\n  {l}")
        p += [""] * (6 - len(p))
        st = [tuple((x.split("=", 1) + [None])[:2]) for x in (y.strip() for y in p[4].split(">")) if x]
        out.append({"q": p[0], "key": p[1], "kind": p[2], "anchor": p[3], "steps": [(a.strip(), b.strip() if b else None) for a, b in st], "hopq": [x.strip() for x in p[5].split("|")] if p[5] else None})
    return out
def listed(nb, name, kinds):                         # the files a measure defined by a manifest reads: the file `name` of the folder nb says a kind ("single:") and under it its notebooks, in the order of asking
    p = os.path.realpath(os.path.join(nb, name)); out = [(None, name, p)]; k = None      # -> [(kind, the name as written, the file it is: links followed, a path that leaves the folder too)], the manifest itself first
    if not os.path.isfile(p): sys.exit(f"no file {p}: it names the notebooks of the measure")
    for l in (x.strip() for x in open(p, encoding="utf-8")):
        if not l or l.startswith("#"): continue
        if l[:-1] in kinds and l.endswith(":"): k = l[:-1]; continue
        f = os.path.realpath(os.path.join(nb, l))
        if k is None or not os.path.isfile(f): sys.exit(f"{p}: " + (f"a notebook stands before its kind ({', '.join(x + ':' for x in kinds)})" if k is None else f"no notebook {l}"))
        out.append((k, l, f))
    return out
def manifest(nb, name, read):                        # the set of notebooks a measure is defined on -> {kind: [(notebook, its rows)]}; read: {kind: the reader of its notebooks}
    S = {k: [] for k in read}; F = listed(nb, name, read)      # A notebook that is not there or holds no question, a kind with no notebook, stops the measure. The files opened are the ones listed() gives: a tool that writes shows them to apart()
    for k, l, f in F[1:]:
        S[k].append((l, read[k](f)))
        if not S[k][-1][1]: sys.exit(f"{f}: no question")
    none = [k for k in S if not S[k]]
    if none: sys.exit(f"{F[0][2]}: no notebook of the kind {none[0]}")
    return S
HERE = os.path.dirname(os.path.abspath(__file__)); CODE = (HERE, os.path.join(HERE, "..", "lang"))      # what every tool reads: the code and the language
def apart(out, inputs=(), stores=()):                # the one rule of a tool that writes, asked before the output is opened -> None, or why it is refused.
    # The output, and the ".part" it is written through, is no file that is read, under any of its names, and lies in the folder of none.
    # inputs: every file the tool opens (its folder is then closed to the output) and every folder (all under it is closed).
    # stores: the folders of the stores; a store is all under its folder and the store of the world it names, wherever that lies.
    # The code, the language and the tool that runs are read always. A hard link to a file of a closed folder is that file.
    real = os.path.realpath; put = lambda p: os.path.join(real(os.path.dirname(os.path.abspath(p))), os.path.basename(p))      # where a name is written: its folder with the links followed
    read = list(inputs) + list(stores) + [os.path.join(d, open(os.path.join(d, "world")).read().strip()) for d in stores if os.path.isfile(os.path.join(d, "world"))] + list(CODE) + [f for f in sys.argv[:1] if os.path.isfile(f)]
    ino = lambda p: (os.stat(p).st_dev, os.stat(p).st_ino)
    for o in (out, out + ".part"):
        there = ino(o) if os.path.exists(o) else None
        for i in read:
            r = real(i)
            if os.path.isdir(r):
                if any(w == r or w.startswith(r + os.sep) for w in (real(o), put(o))) or there and any(ino(os.path.join(t, f)) == there for t, _, fs in os.walk(r) for f in fs if os.path.exists(os.path.join(t, f))): return f"the output {o} is, or lies in, the folder {i}, which is read here"
            elif any(w == r or os.path.dirname(w) == os.path.dirname(r) for w in (real(o), put(o))) or there and os.path.exists(r) and ino(r) == there: return f"the output {o} is, or lies in the folder of, the file {i}, which is read here"
    return None
def check():
    assert right("Роман Поланський", "Поланськ") and right("Поланського", "Поланськ") and not right("Крим", "Рим") and not right("Галілей", "Лі") and right("Лі Бьон Чхоль", "Лі")
    assert right("Едґар Деґа", "Дега") and right("Дега", "Деґа") and right("Ім'я троянди", "Імя") and right("Ла-Манш", "Ла-Манш|Манш") and right("протока Ла-Манш", "Манш")
    assert right("Сполучені Штати Америки", "США|Сполучен") and not right("Америка", "США|Сполучен") and right("Воля-Окшейська", "Воля-Окшейськ") and not right("Окшейська Воля", "Воля-Окшейськ")
    assert right("1685", "1685") and not right("16850", "1685") and not right("168", "1685") and right("8 849", "8848|8849") and not right("у 1685 році", "1685")
    assert right("385 207", "384000..386000") and not right("385", "384000..386000") and right("385,2 тис", "384000..386000") and right("1,4 млн", "1300000..1500000")
    assert not right("млн", "1300000..1500000") and not right("01.01", "260000..272000") and right("2 505 000", "2500000..2520000") and not right("17 160", "66000..69000")
    assert number("1 897 491") == 1897491 and number("603,7") == Fraction("603.7") and number("Київ") is None and number("12 345 грн") is None and number("") is None
    assert kind("5..3") is None and kind("..") is None and kind("3..5") == "range" and kind("12") == "number" and kind("Київ") == "name" and kind(" ") is None
    assert within("Площа Норвегії становить 385 207 км², населення 5,4 млн осіб.", "384000..386000") and within("народився 1685 року в Айзенаху", "1685") and not within("у 16850 випадках", "1685")
    assert within("фільм зняв Роман Поланський", "Поланськ") and not within("півострів Крим", "Рим") and within("близько 1,4 млн мешканців", "1300000..1500000")
    assert not right("9007199254740993", "9007199254740992") and right("9007199254740993", "9007199254740993") and not right("9007199254740994", "9007199254740992..9007199254740993") and within("their 9007199254740993 parts", "9007199254740993") and not within("their 9007199254740993 parts", "9007199254740992")      # large numbers are compared exactly
    assert kind("-12") == kind("1.5") == kind("603,7") == "number" and right("-12", "-12") and right("\u221212", "-12") and not right("12", "-12") and not right("-12", "12") and right("1.5", "1.5") and right("1,50", "1.5") and not right("1.59", "1.5") and not right("1", "1.5") and right("603,7", "603,7") and within("it is 1,5 here", "1.5") and not within("it is 1,59 here", "1.5")      # a key with a sign or a fraction is a number, not a name
    assert within("it is -12 here", "-12") and not within("it is -12 here", "12") and within("it is \u221212 here", "-12") and within("it is +12 here", "12") and within("in 1939-1945", "1945") and not within("in 1939-1945", "-1945") and within("Ла-5", "5")      # a text keeps the sign of its number; a hyphen after a letter or a digit is no sign
    assert kind("\u221212") == kind("+12") == "number" and right("-12", "\u221212") and right("12", "+12") and right("+12", "12") and not right("12", "\u221212") and number("+1,5 млн") == 1500000
    assert right("5 мільйонів", "5000000") and within("5 мільйонів", "5000000") and not within("5 мільйонів", "5") and not right("5 мільйонів", "5") and within("їх 2 тисячі тут", "2000") and not within("їх 2 тисячі тут", "2")      # the two measures read one number in a word of size written whole
    assert all(right(a, k) == within(a, k) for a in ("5млн", "5 Млн", "5 млрд.", "3 тисяч", "1,4 мільйона", "7 мільярдів", "5 мільйонів") for k in ("5000000", "5", "5000000000", "3000", "3", "1400000", "7000000000", "7"))      # an answer that is a number alone: both say the same
    assert within("In 2020 12345 records", "2020") and within("In 2020 12345 records", "12345") and not within("In 2020 12345 records", "2020123") and not within("In 2020 12345 records", "45")      # a number ends where its digits end
    assert within("of 1 234 567 people", "1234567") and within("of 1\u2009234\u202f567 people", "1234567") and not within("of 1 234 567 people", "234") and within("it is 1 234,5 here", "1234.5") and within("6 6 1889 25 5", "1889")      # thousands, with ordinary or thin spaces, are one number
    assert within("in 2020 123 came", "2020") and within("in 2020 123 came", "123") and not within("in 2020 123 came", "2020123") and within("in 20 123 came", "20123") and not within("in 20 123 came", "123")      # the two readings: a first group of four digits is a number of its own, one of two leads its thousands
    assert number("2020 123") is None and not right("2020 123", "2020123") and right("20 123", "20123") and number("1 234 567") == 1234567      # an answer is read by the same rule
    assert kind("2 505 000") == kind("17 098 246,5") == kind("-1 234") == "number" and right("2505000", "2 505 000") and right("2 505 000", "2 505 000") and not right("2 505 0000", "2 505 000") and not right("2 505", "2 505 000") and right("17098246.5", "17 098 246,5") and within("of 17 098 246,5 there", "17 098 246,5") and not within("of 2 505 0000 there", "2 505 000")      # a key written as thousands is that number, not the beginnings of three words
    assert kind("2020 123") == kind("9 березня 1814") == kind("12 345 грн") == "name" and right("9 березня 1814 року", "9 березня 1814") and not right("1814", "9 березня 1814")      # digits that are no one number by WHOLE, a date: a name
    import tempfile
    with tempfile.TemporaryDirectory() as d:         # a line of a notebook with a column missing is refused, not filled
        def reads(f, text):
            open(d + "/n.tsv", "w", encoding="utf-8").write(text)
            try: return f(d + "/n.tsv")
            except SystemExit: return None
        assert reads(dialogs, "q\n") is None and reads(dialogs, "q\tk\tt\tc\n") is None and reads(dialogs, "q\t\tt\tc\t\t\t\n") is None and reads(dialogs, "# n\nq\tk\t\t\t\t\t\n\nq\tk\tt\tc\tthing 1\t\tfull\n") == [[{"q": "q", "key": "k", "thing": "", "concept": "", "from": ("here", "here"), "full": ""}], [{"q": "q", "key": "k", "thing": "t", "concept": "c", "from": ("thing 1", "here"), "full": "full"}]]
        assert reads(nested, "q\n") is None and reads(nested, "q\tk\tchain\ta\n") is None and reads(nested, "q\t\tchain\ta\tc\n") is None and reads(nested, "q\tk\tchain\ta\tc=b > e\n")[0]["steps"] == [("c", "b"), ("e", None)] and reads(nested, "q\tk\tchain\ta\tc\th1|h2\n")[0]["hopq"] == ["h1", "h2"]
        def named(text, rows="q\tk\n"):               # a manifest and the one notebook it may name
            open(d + "/n.tsv", "w", encoding="utf-8").write(rows); open(d + "/m.txt", "w", encoding="utf-8").write(text)
            try: return manifest(d, "m.txt", {"single": read})
            except SystemExit: return None
        assert named("# m\nsingle:\nn.tsv\n") == {"single": [("n.tsv", [("q", "k")])]} and named("n.tsv\n") is None and named("single:\n") is None and named("single:\nno.tsv\n") is None and named("single:\nn.tsv\n", "") is None and named("single:\nn.tsv\n", "q\n") is None      # a first row that is damaged stops the reading
        w = lambda x: open(d + "/" + x, "w").close() or d + "/" + x; [os.mkdir(d + "/" + x) for x in ("in", "tok", "kb", "kb/links", "wd", "o", "far")]; n, t, wd = w("in/n.tsv"), w("tok/tok.json"), w("wd/w.sqlite"); w("kb/kb.sqlite"); w("kb/links/a")
        open(d + "/kb/world", "w").write("../wd/w.sqlite"); os.symlink(n, d + "/o/l.tsv"); os.link(n, d + "/o/h.tsv"); os.symlink(d + "/in", d + "/o/dir"); os.link(d + "/kb/links/a", d + "/o/k"); os.link(wd, d + "/o/w.part")
        A = lambda o: apart(d + "/" + o, [n, t], [d + "/kb"])
        assert A("o/out.tsv") is None and A("out.tsv") is None and A("kb.tsv") is None and A("far/x") is None      # a folder where nothing is read
        assert all(A(o) for o in ("in/n.tsv", "in/new.tsv", "tok/tok.json", "tok/out", "o/l.tsv", "o/h.tsv", "o/dir/new.tsv", "kb/kb.sqlite", "kb/new.tsv", "kb/links/new", "kb/new/x.tsv", "o/k", "wd/w.sqlite", "wd/w.sqlite-wal", "wd/new", "o/w"))      # a file read under any of its names, its folder, all under a store, the folder of its world, a hard link to a file of the store, a ".part" that is one
        open(d + "/in/m.txt", "w").write("single:\n" + d + "/far/abs.tsv\n../o/up.tsv\n"); [open(d + x, "w").write("q\tk\n") for x in ("/far/abs.tsv", "/o/up.tsv")]; F = [f for _, _, f in listed(d + "/in", "m.txt", {"single": read})]
        assert F == [os.path.realpath(d + x) for x in ("/in/m.txt", "/far/abs.tsv", "/o/up.tsv")] and manifest(d + "/in", "m.txt", {"single": read})["single"][0] == (d + "/far/abs.tsv", [("q", "k")])
        assert apart(d + "/far/abs.tsv", F) and apart(d + "/far/x", F) and apart(d + "/o/up.tsv", F) and apart(d + "/o/out.tsv", [d + "/in/m.txt"]) is None      # a notebook a manifest names by an absolute path, or by one that leaves the folder, is read: it and its folder are closed
        assert apart(os.path.join(HERE, "out.tsv")) and apart(os.path.join(HERE, "..", "lang", "uk", "out.tsv")) and apart(d + "/far/p", [d + "/far/p.part"])      # the code and the language are read always; the ".part" of the output is written too
    assert weak("Ма") and weak("Лі|Ма") and not weak("Еко") and not weak("7") and not weak("Ма|Джек")
    print("mark: the measure holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: check()
    none = [f for f in sys.argv[1:] if not os.path.isfile(f)]
    if none: sys.exit(f"usage: mark.py [FILE ...]\n  no file {none[0]}")
    for f in sys.argv[1:]:
        qs = read(f); n = {}
        for q, k in qs:
            for w in k.split("|"): n[kind(w)] = n.get(kind(w), 0) + 1
        print(f"{f}: {len(qs)} questions; ways of being right: " + ", ".join(f"{v} {k}s" for k, v in sorted(n.items())) + f"; weak keys: {sum(weak(k) for _, k in qs)}")
        for q, k in qs:
            if weak(k): print(f"    weak: {q}  [{k}]")
