# withdraw.py - a tool of the teacher: take a whole stage back. It writes an event "withdraw" (kb/typed.py) for every
# event of the stage that is alive; the file is then poured as any other (kb/pour.py). The journal of the store is read,
# never written. An event that was taken back is not poured again under its old name: what is said anew gets a new name.
# The events and their names come from the store of the world alone. The new name is the old one with "/withdrawn": one
# that the template refuses (kb/typed.py: too long), or that an event of the store has, stops the tool before it writes.
# usage: python3 -I teacher/withdraw.py data/kb STAGE data/events/withdraw-STAGE.jsonl      the file must not be there yet
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kb"))
from typed import event, check
import disk, world, mark
if len(sys.argv) != 4 or not os.path.isdir(sys.argv[1]) or os.path.isdir(sys.argv[3]) or not os.access(os.path.dirname(os.path.abspath(sys.argv[3])), os.W_OK): sys.exit("usage: withdraw.py data/kb STAGE OUT.jsonl      the store and the folder of OUT must be there")
if os.path.exists(sys.argv[3]): sys.exit(f"withdraw: {sys.argv[3]} is there already: a file of events is what a store is poured from, and is not written over")
why = mark.apart(sys.argv[3], [], [sys.argv[1]])       # nor is it, or its .part, a file of the store or of the folder of its world: all this tool reads
if why: sys.exit(f"withdraw: {why}: nothing is written")
d, stage, out = sys.argv[1:4]; W = world.World(disk.world(d)); odd = W.strange(d); rows = list(W.staged(stage))      # the journal is the store of the world (kb/world.py), opened to read; the rows are a list: they are counted and walked twice
if odd: sys.exit(odd)                                # books that number the events otherwise than the world: a withdrawal would take the rows of other events
if not rows: sys.exit(f"{d}: no living event of the stage {stage}: {out} is not written")
lines = [event(f"{id}/withdrawn", "teacher", None, "withdraw", id, by="teacher/withdraw.py", ver="1") for num, id in rows]
for (num, id), l in zip(rows, lines):                # every line is looked at before the file is opened
    why = check(json.loads(l)) or ("the id is taken by an event of the store" if W.c.execute("select 1 from event where id = ?", (f"{id}/withdrawn",)).fetchone() else None)
    if why: sys.exit(f"{d}: the event «{id}» of the stage {stage} cannot be taken back as «{id}/withdrawn»: {why}: {out} is not written")
with open(out + ".part", "w", encoding="utf-8") as fo: fo.write("".join(lines))
os.replace(out + ".part", out)
print(f"{out}: {len(lines)} events of the stage {stage} are taken back when the file is poured")
