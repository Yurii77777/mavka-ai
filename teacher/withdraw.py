# withdraw.py - a tool of the teacher: take a whole stage back. It writes an event "withdraw" (kb/typed.py) for every
# event of the stage that is alive; the file is then poured as any other (kb/pour.py). The journal of the store is read,
# never written. An event that was taken back is not poured again under its old name: what is said anew gets a new name.
# usage: python3 -I teacher/withdraw.py data/kb STAGE data/events/withdraw-STAGE.jsonl
import sys, os, sqlite3
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from typed import event
d, stage, out = sys.argv[1:4]; w = os.path.join(d, "world"); n = 0
if os.path.exists(w): import world; rows = world.World(os.path.join(d, open(w).read().strip())).staged(stage)      # the journal is the store of the world (kb/world.py) when the pointer names one
else: rows = sqlite3.connect("file:" + os.path.abspath(d) + "/journal.sqlite?mode=ro", uri=True).execute("select n, id from event where stage = ? and state = 1 order by n", (stage,)).fetchall()
with open(out, "w", encoding="utf-8") as fo:
    for num, id in rows: fo.write(event(f"{id}/withdrawn", "teacher", None, "withdraw", id, by="teacher/withdraw.py", ver="1")); n += 1
print(f"{out}: {n} events of the stage {stage} are taken back when the file is poured")
