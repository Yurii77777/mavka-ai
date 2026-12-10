# hear.py - a talk with the model as a user has it: every line is said to it, and what it does is shown.
# A fact of the user's own is kept for that user (kb/own.py), a question about it is answered from the talk, any
# other question goes to the store. The reader of the words (lang/uk/utter.py) and the weights of its marks
# (data/kb/talk.json) are given to the core here: the core itself knows no word.
#
# usage: python3 -I teacher/hear.py data/kb data/tok.json "Оля дала Ірі ключ." "Іра поклала його в шухляду." "Де ключ?"
#        python3 -I teacher/hear.py data/kb data/tok.json            lines from the keyboard, an empty line ends
import sys, os, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "kb")); sys.path.insert(0, HERE); os.environ.setdefault("LIVE", "1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lang", "uk"))      # the reader of a user's words is of the language
import own, session, utter
from kb import KB
def hub(d, tokp):
    R = utter.Reader(); w = json.load(open(os.path.join(d, "talk.json"), encoding="utf-8")) if os.path.exists(os.path.join(d, "talk.json")) else None; C = own.concepts(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "lang", "uk", "talk-concepts.jsonl"))      # the concepts of a talk, as the teacher declares them
    return session.Hub(lambda: KB(d, tokp), lambda kb: session.Session(kb, concepts=C, reader=R, weights=w))
def words(r):                                        # what the model did -> a line for the one who talks to it
    if r is None: return "Не знаю."
    if r.get("clarify"): return "Про що саме: " + (" чи ".join(r["of"]) + "?" if r.get("of") else "уточни, будь ласка.")
    if "told" in r: return ("Запам'ятала." if r["told"] else "Не зрозуміла, що запам'ятати.") + (f" (не прочитала речень: {r['unread']})" if r["told"] and r.get("unread") else "")
    if r.get("cannot"): return "На це не відповім: у базі немає часу."
    if not r.get("key"): return "Цього ти мені не казав." if r.get("from") == "talk" else "Не знаю."
    return r["key"] + ("" if r.get("level") == "sure" else " (не певна)") + ("  [з розмови]" if r.get("from") == "talk" else "  [з бази]")
if __name__ == "__main__":
    if len(sys.argv) < 3 or not os.path.isdir(sys.argv[1]) or not os.path.isfile(sys.argv[2]): sys.exit("usage: hear.py data/kb data/tok.json [LINE ...]")
    H = hub(sys.argv[1], sys.argv[2]); L = sys.argv[3:] or iter(input, "")
    for l in L: print(f"> {l}\n  {words(H.hear('me', l))}")
    H.close()
