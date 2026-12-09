# withdraw.py - a tool of the teacher: take a whole stage back. It writes an event "withdraw" (kb/typed.py) for every
# event of the stage that is alive; the file is then poured as any other (kb/pour.py). The journal of the store is read,
# never written. An event that was taken back is not poured again under its old name: what is said anew gets a new name.
# usage: python3 -I teacher/withdraw.py data/kb STAGE data/events/withdraw-STAGE.jsonl
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from typed import event
import disk, world
if len(sys.argv) != 4 or not os.path.isdir(sys.argv[1]): sys.exit("usage: withdraw.py data/kb STAGE OUT.jsonl")
d, stage, out = sys.argv[1:4]; n = 0; rows = world.World(disk.world(d)).staged(stage)      # the journal is the store of the world (kb/world.py)
if not rows: sys.exit(f"{d}: no living event of the stage {stage}: {out} is not written")
with open(out + ".part", "w", encoding="utf-8") as fo:
    for num, id in rows: fo.write(event(f"{id}/withdrawn", "teacher", None, "withdraw", id, by="teacher/withdraw.py", ver="1")); n += 1
os.replace(out + ".part", out)
print(f"{out}: {n} events of the stage {stage} are taken back when the file is poured")
