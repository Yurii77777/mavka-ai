# same.py - the same answers, to the last bit: the measure of a change that must change nothing.
#
# A change of how the store is kept (kb/kb.py, kb/spread.py, kb/vec.py: what lies in memory, what on the disk) must not
# change one answer. An exam cannot tell: it accepts stems, other keys and ranges, so two different answers may both
# be right. Here the questions of a fixed set of notebooks (NOTEBOOKS/same.txt names them) are asked through the ways
# the model is used, and all that comes back is written down whole: the answer, its level, the numbers behind it bit by
# bit, the things and bonds, the chain of a nested question, the frames of a talk after every turn, the association
# and the near words.
# Two such records are the same or they are not.
#
# usage: python3 -I kb/same.py dump data/kb data/tok.json OUT.tsv [every=N]   writes the record (every N-th question: a quick pass)
#          seed=K: the seed of Python's sets (0 when not said). The model as it stood gave another answer to one question
#          of 2672 under another seed (the reader read 108 passages or 112): its choice of title words breaks a tie by the
#          order of a set. That is kept as it is here, and said in results/disk.txt; a record is compared under one seed.
#          Python reads the seed from PYTHONHASHSEED only when it does not ignore the environment (-I and -E do): the tool
#          starts itself again without them, and goes on only when seeded() finds the seed in force.
#        python3 -I kb/same.py diff A.tsv B.tsv                               what differs, by the way of asking
#        python3 -I kb/same.py mem data/kb data/tok.json [N]                  the memory of one model, step by step, and after N different questions
#        python3 -I kb/same.py seed [seed=K]                                  the hash of a fixed text under the seed: one number at every start
#        python3 -I kb/same.py                                                checks the record itself, and that the seed is in force
import sys, os, json, time, subprocess, resource, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
os.environ.setdefault("LIVE", "1")
T = lambda *p: os.path.join(os.environ.get("NOTEBOOKS") or sys.exit("NOTEBOOKS=the folder of the notebooks of questions: they are kept outside the project"), *p)
USAGE = "usage: same.py dump data/kb data/tok.json OUT.tsv [every=N] [seed=K] | diff A.tsv B.tsv | mem data/kb data/tok.json [N] | seed [seed=K]"
# The set the comparison is defined on. NOTEBOOKS/same.txt names it: a kind ("single:", "nested:", "dialogs:") and under
# it its notebooks, in the order of asking. One that is not there, or holds no question, stops the measure.
def notebooks():                                     # -> {kind: [(name, its rows)]}
    import mark
    S = {"single": [], "nested": [], "dialogs": []}; read = {"single": questions, "nested": mark.nested, "dialogs": mark.dialogs}; k = None; p = T("same.txt")
    if not os.path.isfile(p): sys.exit(f"no file {p}: it names the notebooks of the comparison")
    for l in (x.strip() for x in open(p, encoding="utf-8")):
        if not l or l.startswith("#"): continue
        if l[:-1] in S and l.endswith(":"): k = l[:-1]; continue
        if k is None or not os.path.isfile(T(l)): sys.exit(f"{p}: " + ("a notebook stands before its kind (single:, nested:, dialogs:)" if k is None else f"no notebook {l}"))
        S[k].append((l, read[k](T(l))))
        if not S[k][-1][1]: sys.exit(f"{T(l)}: no question")
    none = [k for k in S if not S[k]]
    if none: sys.exit(f"{p}: no notebook of the kind {none[0]}")
    return S
def canon(x):                                        # anything an answer holds -> plain lists, texts and whole numbers; a fraction as its bits
    if isinstance(x, (bool, type(None), str)): return x
    if isinstance(x, (int, np.integer)): return int(x)
    if isinstance(x, (float, np.floating)): return float(x).hex()
    if isinstance(x, np.ndarray): return [canon(v) for v in x.tolist()]
    if isinstance(x, dict): return {str(k): canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (set, frozenset)): return sorted((canon(v) for v in x), key=json.dumps)
    if isinstance(x, (list, tuple)): return [canon(v) for v in x]
    if isinstance(x, bytes): return x.hex()
    return repr(x)
def line(kind, name, x): return f"{kind}\t{name}\t" + json.dumps(canon(x), ensure_ascii=False, sort_keys=True)
def questions(path):                                 # the questions of a file of an exam or of lessons, in their order
    return [l.split("\t")[0] for l in open(path, encoding="utf-8").read().split("\n") if l.strip() and not l.startswith("#")]
def footprint(peak=False):                                     # the memory that is the process's own (macOS: vmmap), MB; elsewhere what the system holds for it
    if sys.platform.startswith("linux"):             # Linux: the pages that are the process's own and no file's (RssAnon); at most - all it ever held, the pages of files with them (VmHWM)
        st = dict(l.split(":", 1) for l in open("/proc/self/status")); return int(st["VmHWM" if peak else "RssAnon"].split()[0]) / 1024
    try:
        o = subprocess.run(["vmmap", "-summary", str(os.getpid())], capture_output=True, text=True).stdout
        v = next(l.split(":")[1].strip() for l in o.splitlines() if l.startswith("Physical footprint (peak):" if peak else "Physical footprint:")); return float(v[:-1]) * {"K": 1 / 1024, "M": 1.0, "G": 1024.0}[v[-1]]
    except Exception: return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)
def seeded(seed):                                    # is the seed of Python's sets in force in this process? The variable is read only when the environment is not ignored
    return not sys.flags.ignore_environment and os.environ.get("PYTHONHASHSEED") == seed and sys.flags.hash_randomization == (seed != "0")
def tokens(path):                                    # is the file a tokenizer (kb/common.py Tok)?
    try: m = json.load(open(path, encoding="utf-8")); return isinstance(m, dict) and isinstance(m.get("vocab"), list) and isinstance(m.get("merges"), list)
    except (OSError, ValueError): return False
def check():
    a = line("k", "n", {"b": (1, 0.1, np.float32(0.5), None), "a": np.array([1, 2]), "s": {3, 1}}); assert a == 'k\tn\t{"a": [1, 2], "b": [1, "0x1.999999999999ap-4", "0x1.0000000000000p-1", null], "s": [1, 3]}', a
    assert canon(0.1 + 0.2) != canon(0.3) and canon(np.float64(0.25)) == canon(0.25) and canon({2: 1, 1: 2}) == {"1": 2, "2": 1}
    env = lambda k: {**os.environ, "PYTHONHASHSEED": k}; me = os.path.abspath(__file__)      # the seed is asked for under -I with the variable set already: the start that used to pass for seeded
    h = lambda k: subprocess.run([sys.executable, "-I", me, "seed", f"seed={k}"], env=env(k), capture_output=True, text=True).stdout
    plain = lambda k: subprocess.run([sys.executable, "-s", "-P", "-c", "print(hash('same'))"], env=env(k), capture_output=True, text=True).stdout
    assert h("0") == plain("0") != "" and h("7") == plain("7") != h("0"), (h("0"), plain("0"), h("7"), plain("7"))
    print("same: the record holds; the seed is in force")
if __name__ == "__main__":
    if len(sys.argv) < 2: check(); sys.exit()
    cmd = sys.argv[1]; opt = [a for a in sys.argv[2:] if a.startswith(("seed=", "every="))]; av = [x for x in sys.argv[2:] if x not in opt]
    seed = next((a[5:] for a in opt if a.startswith("seed=")), "0"); every = next((a[6:] for a in opt if a.startswith("every=")), "1")
    num = lambda x, most: x.isascii() and x.isdigit() and int(x) <= most      # a whole number written in digits
    room = lambda f: not os.path.isdir(f) and os.access(os.path.dirname(os.path.abspath(f)), os.W_OK)      # a file can be written there: its folder is there and lets it
    reads = {"dump": ("seed=", "every="), "diff": ()}.get(cmd, ("seed=",))
    if len(opt) != len({a.split("=")[0] for a in opt}) or not all(a.startswith(reads) for a in opt): ok = False      # an option said twice, or one the command does not read
    elif cmd == "diff": ok = len(av) == 2 and all(os.path.isfile(f) for f in av)
    elif cmd == "seed": ok = not av
    else: ok = cmd in ("dump", "mem", "step") and len(av) in ((2, 3) if cmd == "mem" else (3,)) and os.path.isfile(av[0] + "/kb.sqlite") and tokens(av[1]) and (cmd != "mem" or av[2:3] == [] or num(av[2], 1 << 31) and int(av[2]) > 0) and (cmd != "step" or av[2] in tuple("12345")) and (cmd != "dump" or room(av[2]))
    if not ok or not num(seed, 0xFFFFFFFF) or not num(every, 1 << 31) or int(every) < 1: sys.exit(USAGE)      # every argument is counted, converted and looked for before anything is opened; one too many is refused
    seed = str(int(seed)); every = int(every)
    if cmd == "step" and av[2] == "5" and (not os.path.isfile(av[0] + "/pvc.i8") or os.environ.get("NOVEC")): sys.exit(f"same: the store {av[0]} has no vectors (pvc.i8), or NOVEC is set: step 5 measures nothing")
    if cmd != "diff" and not seeded(seed):           # Python orders its sets by a seed drawn anew at every start; an answer must not hang on it, and a record must be made under a seed that is said
        if os.environ.get("SAME_SEED") == seed: sys.exit(f"same: started again and the seed {seed} is still not in force")
        os.execve(sys.executable, [sys.executable, "-s", "-P"] + sys.argv, {**{k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}, "PYTHONHASHSEED": seed, "SAME_SEED": seed})      # as -I, but for the one variable: no other PYTHON* of the caller comes with it
    if cmd == "seed": print(hash("same")); sys.exit()
    if cmd == "diff":
        A, B = (open(f, encoding="utf-8").read().split("\n") for f in av); bad = collections.Counter(); n = collections.Counter(); first = {}      # the two files that were looked for
        A, B = (X[:-1] if X[-1] == "" else X for X in (A, B))      # the end of the last line is no line; an empty line more is one
        for i in range(max(len(A), len(B))):
            a = A[i] if i < len(A) else None; b = B[i] if i < len(B) else None; k = (a or b or "").split("\t")[0]; n[k] += 1
            if a != b: bad[k] += 1; first.setdefault(k, tuple("(no line)" if x is None else x[:230] for x in (a, b)))
        for k in sorted(n): print(f"  {k:14s} {n[k]:6d} records, differing {bad[k]}")
        for k, (a, b) in first.items(): print(f"  the first that differs, {k}:\n    {a}\n    {b}")
        print(f"{av[0]} and {av[1]}: {sum(n.values())} records, differing {sum(bad.values())}" + (": the same" if not bad else ": NOT the same")); sys.exit(1 if bad else 0)
    NB = notebooks(); SINGLE = [q for _, qs in NB["single"] for q in qs]      # the notebooks are read before the model is opened
    from kb import KB
    import mark, session, compose
    kb = KB(*av[:2])
    if cmd == "dump":
        t0 = time.time(); n = 0
        with open(av[2] + ".part", "w", encoding="utf-8") as o:      # the record gets its name when it is whole
            W = lambda *x: o.write(line(*x) + "\n")
            for f, qs in NB["single"]:               # a question alone: the answer, what was read from it, the association, the words near its words
                for i, q in enumerate(qs[::every]):
                    r = kb.answer(q); name = f"{f}/{i}"; n += 1
                    W("answer", name, {"q": q, "r": r, "named": getattr(kb, "_named", None), "wide": list(getattr(kb, "_wide", ()))[:8], "cands": getattr(kb, "_cands", None), "name": getattr(kb, "_name", None)})
                    W("association", name, kb.assoc(q))
                    if i % 5 == 0:
                        v = kb.vec(); W("near words", name, [(w, v.close(w)) for w in mark.words(q)[:6]] if v else None)
                        if r: W("said", name, kb.say(q, r))
            for f, ts in NB["nested"]:               # a question that may be nested: the answer with its chain or its stop
                for i, t in enumerate(ts[::every]):
                    kb.byname(t["q"]); W("nested", f"{f}/{i}", {"q": t["q"], "r": compose.answer(kb, t["q"])}); n += 1
            for f, ds in NB["dialogs"]:              # a talk: every turn, and the frames it leaves
                for i, d in enumerate(ds[::every]):
                    S = session.Session(kb)
                    for k, t in enumerate(d): W("talk", f"{f}/{i}/{k}", {"q": t["q"], "r": S.ask(t["q"]), "frames": S.state()}); n += 1
            H = session.Hub(lambda: KB(*av[:2])); D = NB["dialogs"][0][1][:8 * every:every]     # the same through the hub of many users, dealt out turn by turn
            for k in range(max(len(d) for d in D)):
                for u, d in enumerate(D):
                    if k < len(d): W("hub", f"{u}/{k}", {"q": d[k]["q"], "r": H.ask(u, d[k]["q"]), "frames": H.state(u)}); n += 1
            H.close()
        os.replace(av[2] + ".part", av[2]); print(f"{av[2]}: {n} questions asked under the seed {seed}, {time.time() - t0:.0f} s")
    elif cmd == "step":                              # one part of the model alone, in a process of its own: what it costs in memory
        k = av[2]; Q = SINGLE[::35][:30]; f0 = footprint()
        if k == "1":
            for q in Q: kb.search(kb.qterms(q), 60)
        elif k == "2":
            kb.titleindex()
            for q in Q: kb.focus(kb.qterms(q))
        elif k in ("3", "4"):
            from spread import Spread
            sp = Spread(kb); f0 = footprint() if k == "4" else f0
            if k == "4":
                for q in Q: sp.think(q, top=300)
        elif k == "5":
            v = kb.vec()
            for q in Q:
                for w in mark.words(q)[:4]: v.close(w)
        what = {"1": "30 searches of the texts", "2": "the index of titles, 30 questions", "3": "the links opened", "4": "30 associations (the links already open)", "5": "the vectors, the words near 120 words"}[k]
        print(f"  step {k}: {what:42s} before {f0:6.0f} MB, after {footprint():6.0f} MB, the most {footprint(True):6.0f} MB")
    elif cmd == "mem":
        N = int(av[2]) if av[2:] else 300; say = lambda what, t0=None: print(f"  {what:44s} {footprint():7.0f} MB" + (f"   {1000 * (time.time() - t0):6.0f} ms" if t0 else ""), flush=True)
        say("the model opened"); t = time.time(); kb.answer(common.L.ASK["graph"]); say("after the first answer of the graph", t)
        t = time.time(); kb.answer(common.L.ASK["reader"]); say("after the first answer of the reader", t)
        S = session.Session(kb); t = time.time()
        for q in common.L.ASK["talk"]: S.ask(q)
        say("after a talk of three turns", t); t = time.time(); compose.answer(kb, common.L.ASK["nested"]); say("after a nested question", t)
        Q = list(dict.fromkeys(SINGLE + [t["q"] for _, ts in NB["nested"] for t in ts] + [t["q"] for _, ds in NB["dialogs"] for d in ds for t in d])); Q = Q[::max(1, len(Q) // N)][:N]; ms = []
        for k, q in enumerate(Q, 1):
            t = time.time(); kb.answer(q); ms.append(1000 * (time.time() - t))
            if k in (10, 100, 300, 1000, 2000, len(Q)): say(f"after {k} different questions")
        ms.sort(); print(f"  the time of a question: the middle one {ms[len(ms) // 2]:.0f} ms, 95% under {ms[int(0.95 * (len(ms) - 1))]:.0f} ms")
        if sys.platform.startswith("linux"): print(f"  the most the process ever held, the pages of the store's files with its own: {footprint(True):.0f} MB")
        else: print(f"  the most memory of its own the process ever held: {footprint(True):.0f} MB (with the pages of the store that the system keeps for everyone: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB)")
