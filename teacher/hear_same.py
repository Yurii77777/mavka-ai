# hear_same.py - what the reader and the talk do with every turn of the dialogs, to the last bit: a change of how the
# language is kept (lang/, lang/uk/utter.py, kb/talk.py) must not change it. Beside kb/same.py, which records the
# answers of the store: this records the words of a user read into facts.
# A record: the dialog and the turn; every reading of the reader with its marks; what the talk did; all that holds;
# the state of the talk as it is kept outside the model.
#
# usage: python3 -I teacher/hear_same.py dump OUT FILE [FILE ...]
#        python3 -I teacher/hear_same.py diff A B
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE)
if __name__ == "__main__":
    a = sys.argv[1:]; none = [f for f in a[1 if a[:1] == ["diff"] else 2:] if not os.path.isfile(f)]
    if not ((a[:1] == ["diff"] and len(a) == 3) or (a[:1] == ["dump"] and len(a) >= 3)) or none or a[0] == "dump" and (os.path.isdir(a[1]) or not os.access(os.path.dirname(os.path.abspath(a[1])), os.W_OK)): sys.exit("usage: hear_same.py dump OUT FILE [FILE ...] | diff A B      the folder of OUT must be there" + (f"\n  no file {none[0]}" if none else ""))
    if a[0] == "dump":                               # the record is not written over a file of dialogs nor the fitted weights, nor into the store they lie in (kb/mark.py, apart; the language is closed there always)
        import mark, talk_exam; why = mark.apart(a[1], a[2:] + [talk_exam.WEIGHTS], [os.path.dirname(talk_exam.WEIGHTS)])
        if why: sys.exit(f"hear_same: {why}: nothing is written")
    if sys.argv[1] == "diff":
        A, B = (open(f, encoding="utf-8").read().splitlines() for f in sys.argv[2:4]); bad = [i for i in range(max(len(A), len(B))) if (A[i] if i < len(A) else None) != (B[i] if i < len(B) else None)]
        for i in bad[:3]: print(f"  the first that differ, record {i}:\n    {(A[i] if i < len(A) else '')[:300]}\n    {(B[i] if i < len(B) else '')[:300]}")
        print(f"{len(A)} and {len(B)} records, differing {len(bad)}" + (": the same" if not bad else ": NOT the same")); sys.exit(1 if bad else 0)
    read = {f: [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()] for f in sys.argv[3:]}      # the dialogs are read whole before the record is opened
    none = [f for f in read if not read[f] or not all(isinstance(d, dict) and "dialog" in d and d.get("turns") and all(isinstance(t, dict) and "say" in t for t in d["turns"]) for d in read[f])]      # every file by itself: one that is empty is not hidden by the others
    if none: sys.exit(f"hear_same: {none[0]}: no dialog, or a dialog of no name or no turn, or a turn that says nothing: {sys.argv[2]} is not written")
    D = [d for f in read for d in read[f]]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lang", "uk"))      # the reader of a user's words is of the language
    import talk_exam as X, utter
    R = utter.Reader(); w = json.load(open(X.WEIGHTS, encoding="utf-8")) if os.path.exists(X.WEIGHTS) else None; n = 0      # with no fitted weights no reading is believed, as in the examination
    with open(sys.argv[2] + ".part", "w", encoding="utf-8") as o:
        for d in D:
            T = X.new(w)
            for i, t in enumerate(d["turns"]):
                cl = R.read(t["say"]); r = T.hear(cl); said = [R.say(r["concept"], x["label"], x["way"]) for x in r["values"]] if r["did"] == "answer" else None
                o.write(json.dumps([d["dialog"], i, cl, r, said, T.holds(), T.state(), T.own.state()], ensure_ascii=False, sort_keys=True) + "\n"); n += 1
    os.replace(sys.argv[2] + ".part", sys.argv[2])   # the record gets its name when it is whole
    print(f"{sys.argv[2]}: {n} turns")
