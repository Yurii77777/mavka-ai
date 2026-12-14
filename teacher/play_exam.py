"""Predict on independent stories, seeing only text and where each story begins."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from playroom import Game, LESSONS, Reply, mechanics, speech


def tokens(text):
    return tuple(((word, "word", 0),) for word in text.casefold().rstrip(".").replace("?", " ?").split())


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
    parser.add_argument("mode", choices=("full", "forget", "direct", "literal"))
    for prediction in predict(sys.stdin, parser.parse_args().mode):
        print(json.dumps(prediction, ensure_ascii=False))
