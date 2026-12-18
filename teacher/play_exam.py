"""State regression on synthetic English stories with known question forms."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from playroom import Game, LESSONS, Reply, mechanics, speech


def tokens(text):
    return tuple(((word, "word", 0),) for word in text.casefold().rstrip(".").replace("?", " ?").split())


def overlap(path):
    """Audit the question alone, without answers, supports or a state predictor."""
    parser, _, _ = speech([LESSONS / "en.jsonl"], "play:en", tokens, transfer=False)
    tasks = {"qa1", "qa2", "qa5", "qa7", "qa8"}
    train, test = set(), []
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            name = Path(member.name)
            task = name.name.partition("_")[0]
            if not member.isfile() or name.parent.name != "en" or task not in tasks:
                continue
            with archive.extractfile(member) as f:
                for line in f:
                    question, sep, _ = line.decode().partition("\t")
                    if sep:
                        text = question.partition(" ")[2].casefold()
                        if name.name.endswith("_train.txt"):
                            train.add((task, text))
                        elif name.name.endswith("_test.txt"):
                            test.append((task, text))
    if any({task for task, _ in part} != tasks for part in (train, test)):
        raise ValueError("expected all five English bAbI train and test pairs")
    familiar = {q for q in set(test) if parser.read(tokens(q[1]))}
    return {"questions": len(test), "verbatim_train": sum(q in train for q in test),
            "taught_construction": sum(q in familiar for q in test),
            "unseen": sum(q not in train and q not in familiar for q in test)}


def predict(stream, mode):
    rules, scale = mechanics()
    parser, _, _ = speech([LESSONS / "en.jsonl"], "play:en", tokens, transfer=mode != "literal")

    @lru_cache(maxsize=4096)
    def align(text):
        readings = parser.read(tokens(text))
        if len(readings) != 1:
            return ()
        frame = readings[0].frame
        return ("get", *frame[1:]) if mode == "direct" and frame[0] == "root" else frame

    game = None
    for line in stream:
        row = json.loads(line)
        if set(row) != {"start", "text"} or type(row["start"]) is not bool or type(row["text"]) is not str:
            raise ValueError("expected just a boundary and an utterance")
        if row["start"] or mode == "forget":
            game = Game(rules, scale, (), (), None)
        if not game:
            raise ValueError("a story must start before a turn")
        frame = align(row["text"])
        r = game.play([frame]) if frame else game.reject(Reply("unread"))
        answer = r.values if r.status in ("answer", "empty") else None
        yield {"input": hashlib.sha256(line.rstrip("\n").encode()).hexdigest(),
               "status": r.status, "answer": answer, "by": r.by}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("full", "forget", "direct", "literal"), nargs="?")
    parser.add_argument("--overlap", type=Path, metavar="ARCHIVE")
    args = parser.parse_args()
    if bool(args.mode) == bool(args.overlap):
        parser.error("choose a prediction mode or --overlap ARCHIVE")
    if args.overlap:
        print(json.dumps(overlap(args.overlap)))
    else:
        for prediction in predict(sys.stdin, args.mode):
            print(json.dumps(prediction, ensure_ascii=False))
