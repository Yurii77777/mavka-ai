"""Cache dictionary readings per turn and learn how descriptions narrow a choice."""
from functools import cached_property
import json
from pathlib import Path

from lang.uk import utter
import turn
from working import Hint, learn

LOCAL_TALK = Path(__file__).resolve().parents[1] / "data" / "kb" / "talk.json"
BUNDLED_TALK = Path(__file__).resolve().with_name("weights") / "talk.json"


def talk_weights(path=LOCAL_TALK):
    """Prefer the store's fit. None explicitly selects the unweighted control."""
    if path is None:
        return None
    try:
        data = Path(path).read_text(encoding="utf-8")
    except FileNotFoundError:
        data = BUNDLED_TALK.read_text(encoding="utf-8")
    return json.loads(data)


class Reader(utter.Reader):
    word = turn.reuse()(utter.Reader.word)
    m_all = turn.reuse()(utter.Reader.m_all)

    @cached_property
    def selections(self):
        path = Path(__file__).with_name("lessons") / "selection.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        objects = {k: self.description(t) for k, t in data["objects"].items()}
        return learn(objects, ((before, self.selectors(text), after)
                               for before, text, after in data["lessons"]))

    def fragment(self, text):
        parts = self.selectors(text)
        if parts:
            (_, prefix), _ = parts[0]
            asks = text.rstrip().endswith("?")
            return Hint.read(self.selections, parts, follow=asks or bool(prefix),
                             standalone=asks or bool(self.clause(text)))
