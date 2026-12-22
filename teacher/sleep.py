"""Work on the lasting memory while nobody talks (teacher/learner.py, sleep).

The chat does this by itself after a time of quiet and when it closes.
This command does it once more, by hand.

usage: python3 -I teacher/sleep.py NOTEBOOK     one line of JSON for every person
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import learner
from learner import sleep, verifier


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    course = learner.Course(memory=sys.argv[1])
    try:
        for owner, report in sleep(course).items():
            print(json.dumps({"owner": json.loads(owner), **report}, ensure_ascii=False))
    finally:
        course.close()
