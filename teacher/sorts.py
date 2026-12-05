# sorts.py - a tool of the teacher: the sort of every word of a sentence (kb/typed.py, "sorts" of a text).
# The model does not look at a word to tell what it is: the teacher of a language tells it, one letter a word.
#   y  a year: three or four digits                          n  another number
#   N  a name: a word that begins with a capital letter      P  a name that stands as a place ("у Києві")
#   F  a patronymic ("Григорович")                           w  a common word
#   -  nothing that could be an answer: a word of one or two letters, a tail of a number ("055" of "1 055"), a number that begins with 0
# This file knows Ukrainian. Another language is another file; the letters are the same.
# usage: from sorts import sorts; sorts("Народився 1814 року в селі Моринці.") -> "Nyw-wP"
import os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from common import WORD
PLACE = set("в у на с м села селі село місті місто міста містечку містечко поблизу біля хуторі".split())     # after these a name is a place
PATR = re.compile(r"(ович|евич|йович|івна|ївна)[а-яіїє]{0,2}$")
def sorts(snt):
    ws = WORD.findall(snt); out = []
    for i, w in enumerate(ws):
        if w[0].isdigit():
            out.append("-" if w[0] == "0" or (i > 0 and ws[i - 1].isdigit() and len(w) == 3) else "y" if w.isdigit() and 3 <= len(w) <= 4 else "n")
        elif len(w) < 3: out.append("-")
        elif not w[0].isupper(): out.append("w")
        elif PATR.search(w): out.append("F")
        elif (i > 0 and ws[i - 1].lower() in PLACE) or (i > 1 and ws[i - 2].lower() in PLACE): out.append("P")
        else: out.append("N")
    return "".join(out)
def passages(pars): return [[sorts(x) for x in p] for p in pars]      # the sorts of a text, in the shape of its passages
if __name__ == "__main__":
    assert sorts("Народився 1814 року в селі Моринці.") == "Nyw-wP" and sorts("Довжина 1 055 км, площа 0800.") == "Nn--w-"
    assert sorts("Тарас Григорович Шевченко — поет.") == "NFNw" and sorts("У 19 ст. жив Іван.") == "-n-wN"
    print("sorts: the tool holds")
