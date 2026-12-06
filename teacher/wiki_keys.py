# wiki_keys.py - a tool of the teacher: a notebook of questions without keys -> a notebook of lessons (kb/lessons*.tsv).
# The teacher writes how a thing is asked about (teacher/notebook6.tsv: the question, the name of the thing as it stands
# in the question, the concept, words that tell the thing from its namesakes). The right answer is not written by hand:
# it is what the card of the thing says (the desk of the teacher, table know).
#   the thing  the article whose title is the name; when there is none, the title with brackets ("Кармен (опера)") or,
#              for a person, "Surname Name ..." ("Сковорода Григорій Савич"). Of several, the one whose brackets hold a word of the
#              line; when it is still not one thing, or the thing has no card of the concept, the question is left out.
#   the key    a year - the year; a number - the number of the card, 5% to both sides (sources and years differ);
#              a person - the last word of the name (people are known by the surname); another name - the name whole.
# usage: python3 -I teacher/wiki_keys.py data/kb teacher/notebook6.tsv teacher/textbook.tsv kb/lessons6.tsv
import sys, os, re, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wiki
from wiki_school import textbook
PEOPLE = ("режисер", "автор", "художник", "композитор", "засновник", "сценарист", "продюсер")      # the concepts whose value is a person
def key(val, sh, concept):
    if sh == "year": return val if re.fullmatch(r"\d{3,4}", val) else None
    if sh == "num":
        x = wiki.number(val)
        if not x or float(x) <= 0: return None
        x = float(x); return f"{int(x * 0.95)}..{int(x * 1.05) + 1}"
    w = re.findall(r"[^\W\d_]+(?:[-'’ʼ][^\W\d_]+)*", val)
    if not w: return None
    k = w[-1] if concept in PEOPLE else " ".join(w)
    return k if len(k) > 2 else None
if __name__ == "__main__":
    d, src, tbp, out = sys.argv[1:5]; c = wiki.desk(d); SH = {c_: sh for c_, sh, ow, fs in textbook(tbp)}; n = collections.Counter()
    with open(out, "w", encoding="utf-8") as fo:
        for ln, l in enumerate(open(src, encoding="utf-8"), 1):
            if not l.strip() or l.startswith("#"): continue
            p = l.rstrip("\n").split("\t")
            if len(p) != 4 or p[2] not in SH: sys.exit(f"{src}, line {ln}: four columns are needed (question, name, concept of the textbook, words of the brackets)")
            q, name, concept, hint = p; w = name.split(); hints = [h for h in hint.split("|") if h]
            got = c.execute("select a.id, a.title, k.key from m.art a join know k on k.art = a.id and k.concept = ? where a.title = ? or a.title like ? or a.title like ?",
                            (concept, name, name + " (%", (w[-1] + " " + " ".join(w[:-1]) + "%") if len(w) > 1 else name)).fetchall()
            if c.execute("select 1 from m.art where title = ?", (name,)).fetchone(): got = [g for g in got if g[1] == name]      # the thing of the plain title is the one meant
            if len(got) > 1 and hints: got = [g for g in got if any(h in g[1][len(name):] for h in hints)] or got
            if len(got) > 1: got = [g for g in got if g[1] == name]
            if len(got) != 1: n["no one thing with such a card"] += 1; continue
            k = key(got[0][2], SH[concept], concept)
            if not k: n["the card gives no key"] += 1; continue
            fo.write(f"{q}\t{k}\t{got[0][1]}\t{concept}\n"); n["lessons"] += 1; n["  " + concept] += 1
    print(f"{out}: " + "; ".join(f"{k.strip()} {v}" for k, v in n.items()))
