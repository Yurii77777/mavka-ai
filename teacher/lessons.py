# lessons.py - a tool of the teacher: a notebook of questions with their right answers -> events "lesson" (kb/typed.py).
# A line of the notebook: the question, a tab, the key of a right answer (kb/mark.py); the thing and the concept may
# follow (they are for the teacher's own checks, the model is not told them). The stage is the name the lessons
# are fed by (kb/exp.py feed STAGE). A question that stands twice in the notebook is one lesson.
# usage: python3 -I teacher/lessons.py kb/lessons.tsv exp:lessons data/events/lessons/lessons.jsonl
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from typed import event
src, stage, out = sys.argv[1:4]; seen = set(); twice = 0
with open(out, "w", encoding="utf-8") as fo:
    for n, l in enumerate(open(src, encoding="utf-8"), 1):
        if not l.strip(): continue
        q, key = l.rstrip("\n").split("\t")[:2]
        if q in seen: twice += 1; continue
        seen.add(q); fo.write(event(f"{stage}/{q}", "teacher", {"type": "lesson", "question": q, "key": key, "stage": stage}, doc=os.path.basename(src), at=str(n), by="teacher/lessons.py", ver="1"))
print(f"{out}: {len(seen)} lessons of the stage {stage}" + (f"; {twice} questions stood twice" if twice else ""))
