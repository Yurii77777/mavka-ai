"""Compare complete conversations across revisions. The answering process reads questions only."""
import argparse
from collections import Counter, defaultdict
import hashlib
import inspect
import json
from pathlib import Path
import sqlite3
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(args):
    import mark
    db = sqlite3.connect((args.store / "graph.sqlite").resolve().as_uri() + "?mode=ro", uri=True)
    normalize = lambda s: " ".join(s.casefold().split())
    try:
        seen = {normalize(q) for col in ("q from told", "q from composition", "q from feel",
                                         "q from dialog", "full from dialog")
                for q, in db.execute("select " + col) if q}
    finally:
        db.close()
    args.out.mkdir()
    with (args.out / "inputs").open("x", encoding="utf8") as prompts, (args.out / "keys").open("x", encoding="utf8") as keys:
        def write(group, q, key, reset=True):
            line = json.dumps(dict(q=q, reset=reset), ensure_ascii=False)
            print(line, file=prompts)
            print(json.dumps(dict(input=digest(line.encode()), group=group, key=key,
                                  seen=normalize(q) in seen), ensure_ascii=False), file=keys)

        for mode in ("single", "nested", "dialogs", "open"):
            for path in getattr(args, mode):
                print(path.name, digest(path.read_bytes()))
                if mode == "single":
                    for q, key in mark.read(path):
                        write(mode, q, key)
                elif mode == "nested":
                    for r in mark.nested(path):
                        write(path.stem + "/" + r["kind"], r["q"], r["key"])
                elif mode == "dialogs":
                    for dialog in mark.dialogs(path):
                        for i, r in enumerate(dialog):
                            write("dialogs-later" if i else "dialogs-first", r["q"], r["key"], not i)
                else:
                    with path.open(encoding="utf8") as events:
                        for event in map(json.loads, events):
                            r = event["record"]
                            q = r.get("question") or r.get("q")
                            if q and r.get("key") and r["key"] != "?":
                                write(path.stem, q, r["key"])


def replay(args):
    sys.path.insert(0, str(args.tree.resolve() / "teacher"))
    import hear
    import same
    if not same.seeded("0"):
        sys.exit("run with PYTHONHASHSEED=0 and python -s -P")
    def fingerprint(value):
        return digest(json.dumps(same.canon(value), ensure_ascii=False, sort_keys=True).encode())
    options = {"memory": ":memory:"} if "memory" in inspect.signature(hear.hub).parameters else {}
    if args.no_research:
        options = {"research": False}
    hub = hear.hub(str(args.store), str(args.tokenizer), **options)
    try:
        for line in sys.stdin:
            entry = json.loads(line)
            if set(entry) != {"q", "reset"}:
                raise ValueError("expected a question and a session boundary")
            if entry["reset"]:
                hub.forget("trial")
            answer = hub.hear("trial", entry["q"])
            r = answer or {}
            print(json.dumps(dict(input=digest(line.rstrip("\n").encode()), response=fingerprint(answer),
                                  words=fingerprint(hear.words(answer)), state=fingerprint(hub.state("trial")),
                                  key=r.get("key", ""), sure=r.get("level") == "sure", ask=bool(r.get("clarify")),
                                  research=(r.get("research") or {}).get("status")), ensure_ascii=False), flush=True)
    finally:
        hub.close()


def compare(args):
    import mark
    groups = defaultdict(Counter)
    with args.keys.open() as keys, args.left.open() as left, args.right.open() as right:
        for k, a, b in zip(*[map(json.loads, stream) for stream in (keys, left, right)], strict=True):
            if not k["input"] == a["input"] == b["input"]:
                raise ValueError("unpaired replay")
            name = k["group"]
            labels = ["total", name]
            if name.endswith("/chain"):
                labels.append("chains")
            if name in ("single", "dialogs-first", "dialogs-later"):
                labels.append(name + ("/seen" if k["seen"] else "/unseen"))
            c = Counter(n=1, seen=int(k["seen"]))
            for field in ("key", "words", "response", "state"):
                c["different_" + field] = int(a[field] != b[field])
            c["scored"] = int(not name.endswith("/unsupported"))
            if not c["scored"]:
                c.update(left_answered=bool(a["key"]), right_answered=bool(b["key"]))
            else:
                labels.append("scored/seen" if k["seen"] else "scored/unseen")
                for side, r in (("left", a), ("right", b)):
                    ok = r["ask"] if k["key"] == "?" else bool(r["key"] and not r["ask"] and mark.right(r["key"], k["key"]))
                    c[side + "_correct"] = int(ok)
                    c[side + "_wrong"] = int(bool(r["key"]) and not ok)
                    c[side + "_abstained"] = int(not r["key"] and not ok)
                    c[side + "_sure"] = int(r["sure"])
                    c[side + "_wrong_sure"] = int(r["sure"] and not ok)
                    c[side + "_researched"] = int(bool(r["research"]))
                c["rescued"] = max(c["right_correct"] - c["left_correct"], 0)
                c["lost"] = max(c["left_correct"] - c["right_correct"], 0)
                c["new_wrong"] = c["right_wrong"] * c["different_key"]
                c["new_wrong_sure"] = int(c["right_wrong_sure"] and
                                          (c["different_key"] or not c["left_wrong_sure"]))
                c["wrong_to_correct"] = c["left_wrong"] * c["right_correct"]
                c["wrong_to_abstained"] = c["left_wrong"] * c["right_abstained"]
            for label in labels:
                groups[label].update(c)
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    for action, paths in ((prepare, "store out"), (replay, "tree store tokenizer"), (compare, "keys left right")):
        cmd = commands.add_parser(action.__name__)
        cmd.set_defaults(run=action)
        for path in paths.split():
            cmd.add_argument(path, type=Path)
        if action is prepare:
            for mode in ("single", "nested", "dialogs", "open"):
                cmd.add_argument("--" + mode, nargs="+", type=Path, default=[])
        if action is replay:
            cmd.add_argument("--no-research", action="store_true")
    args = parser.parse_args()
    if args.run is not replay:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kb"))
    args.run(args)
