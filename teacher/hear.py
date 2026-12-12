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
from lang.uk import inquiry as language
from dialog_research import Investigator

def hub(d, tokp, research=True):
    reader = utter.Reader()
    weights = None
    path = os.path.join(d, "talk.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as source:
            weights = json.load(source)
    concepts = own.concepts(os.path.join(HERE, "..", "lang", "uk", "talk-concepts.jsonl"))
    def start(kb):
        return session.Session(kb, concepts=concepts, reader=reader, weights=weights,
                               investigator=Investigator(language) if research else None)
    return session.Hub(lambda: KB(d, tokp), start)
def words(r):                                        # what the model did -> a line for the one who talks to it
    if r is None: return "Не знаю."
    if r.get("from") == "explanation": return language.explain(r["evidence"])
    if r.get("research"): return language.render(r)
    if r.get("clarify"):
        if r.get("subject"): return f"Що саме про «{r['subject']}» ти хочеш дізнатися?"
        return "Про що саме йдеться — " + " чи ".join(r["of"]) + "?" if r.get("of") else "Уточни, будь ласка, про що саме йдеться."
    if "told" in r: return ("Запам'ятала." if r["told"] else "Не зрозуміла, що запам'ятати.") + (f" (не прочитала речень: {r['unread']})" if r["told"] and r.get("unread") else "")
    if r.get("cannot"): return "На це не відповім: у базі немає часу."
    if not r.get("key"): return "Цього ти мені не казав." if r.get("from") == "talk" else "Не знаю."
    return r["key"] + ("" if r.get("level") == "sure" else " (не певна)") + ("  [з розмови]" if r.get("from") == "talk" else "  [з бази]")
if __name__ == "__main__":
    if len(sys.argv) < 3 or not os.path.isdir(sys.argv[1]) or not os.path.isfile(sys.argv[2]): sys.exit("usage: hear.py data/kb data/tok.json [LINE ...]")
    args = sys.argv[3:]
    enabled = args[:1] != ["--no-research"]
    if not enabled: args = args[1:]
    H = hub(sys.argv[1], sys.argv[2], research=enabled)
    try:
        for line in args or sys.stdin:
            line = line.strip()
            if not line: break
            print(f"> {line}\n  {words(H.hear('me', line))}", flush=True)
    finally:
        H.close()
