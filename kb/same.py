# same.py - the same answers, to the last bit: the measure of a change that must change nothing.
#
# A change of how the store is kept (kb/kb.py, kb/spread.py, kb/vec.py: what lies in memory, what on the disk) must not
# change one answer. An exam cannot tell: it accepts stems, other keys and ranges, so two different answers may both
# be right. Here every question of the spent exams and the lessons is asked through the ways the model is used, and all
# that comes back is written down whole: the answer, its level, the numbers behind it bit by bit, the things and bonds,
# the chain of a nested question, the frames of a talk after every turn, the association and the near words.
# Two such records are the same or they are not.
#
# usage: python3 -I kb/same.py dump data/kb data/tok.json OUT.tsv [every=N]   writes the record (every N-th question: a quick pass)
#          seed=K: the seed of Python's sets (0 when not said). The model as it stood gave another answer to one question
#          of 2672 under another seed (the reader read 108 passages or 112): its choice of title words breaks a tie by the
#          order of a set. That is kept as it is here, and said in results/disk.txt; a record is compared under one seed.
#        python3 -I kb/same.py diff A.tsv B.tsv                               what differs, by the way of asking
#        python3 -I kb/same.py mem data/kb data/tok.json [N]                  the memory of one model, step by step, and after N different questions
#        python3 kb/same.py                                                   checks the record itself
import sys, os, json, time, subprocess, resource, collections
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
os.environ.setdefault("LIVE", "1")
HERE = os.path.dirname(os.path.abspath(__file__)); T = lambda *p: os.path.join(os.environ.get("NOTEBOOKS") or sys.exit("NOTEBOOKS=the folder of the notebooks of questions: they are kept outside the project"), *p)
SINGLE = ("kb/questions20.tsv", "kb/questions19.tsv", "kb/questions18.tsv", "kb/calib.tsv")      # the notebooks of the comparison, by their names in the folder NOTEBOOKS
DIALOGS = ("teacher/dialogs-exam6.tsv", "teacher/dialogs-dev.tsv"); NESTED = ("teacher/compose-spent7.tsv", "teacher/compose-dev.tsv")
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
def check():
    a = line("k", "n", {"b": (1, 0.1, np.float32(0.5), None), "a": np.array([1, 2]), "s": {3, 1}}); assert a == 'k\tn\t{"a": [1, 2], "b": [1, "0x1.999999999999ap-4", "0x1.0000000000000p-1", null], "s": [1, 3]}', a
    assert canon(0.1 + 0.2) != canon(0.3) and canon(np.float64(0.25)) == canon(0.25) and canon({2: 1, 1: 2}) == {"1": 2, "2": 1}
    print("same: the record holds")
if __name__ == "__main__":
    if len(sys.argv) < 2: check(); sys.exit()
    cmd = sys.argv[1]; seed = next((a[5:] for a in sys.argv if a.startswith("seed=")), "0")
    if cmd in ("dump", "mem", "step") and os.environ.get("PYTHONHASHSEED") != seed:      # Python orders its sets by a seed drawn anew at every start; an answer must not hang on it, and a record must be made under a seed that is said
        os.execve(sys.executable, [sys.executable, "-s", "-P"] + sys.argv, {**os.environ, "PYTHONHASHSEED": seed})
    if cmd == "diff":
        A = open(sys.argv[2], encoding="utf-8").read().splitlines(); B = open(sys.argv[3], encoding="utf-8").read().splitlines(); bad = collections.Counter(); n = collections.Counter(); first = {}
        for i in range(max(len(A), len(B))):
            a = A[i] if i < len(A) else ""; b = B[i] if i < len(B) else ""; k = (a or b).split("\t")[0]; n[k] += 1
            if a != b: bad[k] += 1; first.setdefault(k, (a[:230], b[:230]))
        for k in sorted(n): print(f"  {k:14s} {n[k]:6d} records, differing {bad[k]}")
        for k, (a, b) in first.items(): print(f"  the first that differs, {k}:\n    {a}\n    {b}")
        print(f"{sys.argv[2]} and {sys.argv[3]}: {sum(n.values())} records, differing {sum(bad.values())}" + (": the same" if not bad else ": NOT the same")); sys.exit(1 if bad else 0)
    from kb import KB
    import mark, session, compose
    kb = KB(*sys.argv[2:4])
    if cmd == "dump":
        every = next((int(a[6:]) for a in sys.argv[5:] if a.startswith("every=")), 1); t0 = time.time(); n = 0
        with open(sys.argv[4], "w", encoding="utf-8") as o:
            W = lambda *a: o.write(line(*a) + "\n")
            for f in SINGLE:                         # a question alone: the answer, what was read from it, the association, the words near its words
                for i, q in enumerate(questions(T(f))[::every]):
                    r = kb.answer(q); name = f"{f}/{i}"; n += 1
                    W("answer", name, {"q": q, "r": r, "named": getattr(kb, "_named", None), "wide": list(getattr(kb, "_wide", ()))[:8], "cands": getattr(kb, "_cands", None), "name": getattr(kb, "_name", None)})
                    W("association", name, kb.assoc(q))
                    if i % 5 == 0:
                        v = kb.vec(); W("near words", name, [(w, v.close(w)) for w in mark.words(q)[:6]] if v else None)
                        if r: W("said", name, kb.say(q, r) if hasattr(kb, "say") else None)
            for f in NESTED:                         # a question that may be nested: the answer with its chain or its stop
                for i, t in enumerate(mark.nested(T(f))[::every]):
                    kb.byname(t["q"]); W("nested", f"{f}/{i}", {"q": t["q"], "r": compose.answer(kb, t["q"])}); n += 1
            for f in DIALOGS:                        # a talk: every turn, and the frames it leaves
                for i, d in enumerate(mark.dialogs(T(f))[::every]):
                    S = session.Session(kb)
                    for k, t in enumerate(d): W("talk", f"{f}/{i}/{k}", {"q": t["q"], "r": S.ask(t["q"]), "frames": S.state()}); n += 1
            H = session.Hub(lambda: KB(*sys.argv[2:4])); D = mark.dialogs(T(DIALOGS[0]))[:8 * every:every]     # the same through the hub of many users, dealt out turn by turn
            for k in range(max(len(d) for d in D)):
                for u, d in enumerate(D):
                    if k < len(d): W("hub", f"{u}/{k}", {"q": d[k]["q"], "r": H.ask(u, d[k]["q"]), "frames": H.state(u)}); n += 1
            H.close()
        print(f"{sys.argv[4]}: {n} questions asked, {time.time() - t0:.0f} s")
    elif cmd == "step":                              # one part of the model alone, in a process of its own: what it costs in memory
        k = sys.argv[4]; Q = [q for f in SINGLE for q in questions(T(f))][::35][:30]; f0 = footprint()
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
        N = int(sys.argv[4]) if len(sys.argv) > 4 else 300; say = lambda what, t0=None: print(f"  {what:44s} {footprint():7.0f} MB" + (f"   {1000 * (time.time() - t0):6.0f} ms" if t0 else ""), flush=True)
        say("the model opened"); t = time.time(); r = kb.answer(common.L.ASK["graph"]); say("after the first answer of the graph", t)
        t = time.time(); kb.answer(common.L.ASK["reader"]); say("after the first answer of the reader", t)
        S = session.Session(kb); t = time.time()
        for q in common.L.ASK["talk"]: S.ask(q)
        say("after a talk of three turns", t); t = time.time(); compose.answer(kb, common.L.ASK["nested"]); say("after a nested question", t)
        Q = list(dict.fromkeys([q for f in SINGLE for q in questions(T(f))] + [t["q"] for f in NESTED for t in mark.nested(T(f))] + [t["q"] for f in DIALOGS for d in mark.dialogs(T(f)) for t in d])); Q = Q[::max(1, len(Q) // N)][:N]; ms = []
        for k, q in enumerate(Q, 1):
            t = time.time(); kb.answer(q); ms.append(1000 * (time.time() - t))
            if k in (10, 100, 300, 1000, 2000, len(Q)): say(f"after {k} different questions")
        ms.sort(); print(f"  the time of a question: the middle one {ms[len(ms) // 2]:.0f} ms, 95% under {ms[int(0.95 * (len(ms) - 1))]:.0f} ms")
        if sys.platform.startswith("linux"): print(f"  the most the process ever held, the pages of the store's files with its own: {footprint(True):.0f} MB")
        else: print(f"  the most memory of its own the process ever held: {footprint(True):.0f} MB (with the pages of the store that the system keeps for everyone: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.0f} MB)")
