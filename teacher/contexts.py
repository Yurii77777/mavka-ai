"""Extract the first reference card per subject from an assert-only field snapshot."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from discover import records
import json


def contexts(rows):
    seen = set()
    for row in rows:
        if row["type"] == "field" and row["thing"] not in seen:
            seen.add(row["thing"])
            yield row["thing"], row["card"]


if __name__ == "__main__":
    for pair in contexts(records(sys.argv[1])):
        print(json.dumps(pair, ensure_ascii=False))
