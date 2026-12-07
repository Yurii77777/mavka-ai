# look.py - which article is which: the titles that begin with a given text, each with its first sentence.
# A writer of a notebook names things by the titles of their articles; of namesakes ("Жерміналь", "Жерміналь (роман)")
# the title alone does not say which is the thing meant. This shows it.
#
# usage: .venv/bin/python -I teacher/look.py data/kb data/tok.json "Жерміналь" "Арарат" ...
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from kb import KB
if __name__ == "__main__":
    kb = KB(*sys.argv[1:3])
    for pat in sys.argv[3:]:
        rows = kb.c.execute("select title, p0, np from art where title like ? order by np desc limit 12", (pat + "%",)).fetchall()
        print(f"== {pat}: {len(rows)} articles" + ("" if rows else " (none)"))
        for title, p0, n in rows:
            s = kb.sents(p0) if n else []
            print(f"  {title}\t{(s[0] if s else '(no text)')[:170]}")
