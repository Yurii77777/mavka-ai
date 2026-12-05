# withdraw.py - a tool of the teacher: take a whole stage back. It writes an event "withdraw" (kb/typed.py) for every
# event of the stage that is alive; the file is then poured as any other (kb/pour.py). The journal of the store is read,
# never written. An event that was taken back is not poured again under its old name: what is said anew gets a new name.
# usage: python3 -I teacher/withdraw.py data/kb STAGE data/events/withdraw-STAGE.jsonl
import sys, os, sqlite3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from typed import event
d, stage, out = sys.argv[1:4]; j = sqlite3.connect("file:" + os.path.abspath(d) + "/journal.sqlite?mode=ro", uri=True); n = 0
with open(out, "w", encoding="utf-8") as fo:
    for num, id in j.execute("select n, id from event where stage = ? and state = 1 order by n", (stage,)): fo.write(event(f"{id}/withdrawn", "teacher", None, "withdraw", id, by="teacher/withdraw.py", ver="1")); n += 1
print(f"{out}: {n} events of the stage {stage} are taken back when the file is poured")
