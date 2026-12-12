"""Paired public-turn regression. Gold is read by the scorer only; no events are poured."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hear
import mark


def examine(store, tokenizer, files, out):
    counts = Counter()
    baseline = hear.hub(store, tokenizer, research=False)
    try:
        live = hear.hub(store, tokenizer, memory=":memory:")
        try:
            for path in files:
                with path.open(encoding="utf8") as source:
                    for line in source:
                        row = json.loads(line).get("record", {})
                        q = row.get("question") or row.get("q")
                        if not q or not row.get("key") or row["key"] == "?":
                            continue
                        pair = {}
                        order = [("before", baseline), ("after", live)]
                        if counts["total"] % 2:
                            order.reverse()
                        for mode, engine in order:
                            engine.forget("test")
                            start = time.monotonic()
                            r = engine.hear("test", q) or {}
                            elapsed = round(1000 * (time.monotonic()-start))
                            pair[mode] = dict(key=r.get("key", ""), level=r.get("level"),
                                              correct=bool(mark.right(r.get("key"), row["key"])),
                                              ms=elapsed, research=r.get("research"))
                        before, after = pair["before"], pair["after"]
                        counts["total"] += 1
                        counts["baseline"] += before["correct"]
                        counts["live"] += after["correct"]
                        for mode, answer in pair.items():
                            counts[mode + "_abstained"] += not answer["key"]
                            counts[mode + "_wrong"] += bool(answer["key"]) and not answer["correct"]
                        counts["rescued"] += after["correct"] and not before["correct"]
                        counts["lost"] += before["correct"] and not after["correct"]
                        counts["new_wrong"] += bool(after["key"]) and not after["correct"] and before["key"] != after["key"]
                        counts["changed_sure"] += before["level"] == "sure" and (
                            before["key"] != after["key"] or after["level"] != "sure")
                        if after["research"]:
                            counts[after["research"]["status"]] += 1
                        print(json.dumps(dict(q=q, key=row["key"], before=before, after=after),
                                         ensure_ascii=False), file=out, flush=True)
        finally:
            live.close()
    finally:
        baseline.close()
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("tokenizer")
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(examine(args.store, args.tokenizer, args.files, sys.stdout)), file=sys.stderr)
