"""Cache dictionary readings per turn and learn how descriptions narrow a choice."""
from functools import cached_property
import json
from pathlib import Path

from lang.uk import scope, utter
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

    @cached_property
    def operators(self):
        # A connective can transfer to assertions only by unanimous agreement.
        return {cue: op for cue, op in self.selections[0].items()
                if all(m.get(cue) is op for m in self.selections)}

    @turn.reuse(clone=lambda parts: parts)
    def observations(self, text):
        return scope.observations(self, text, self.operators)

    def assertions(self, part, confirmed=None):
        for a in self.clause(part.text):
            m = a["subject"]
            marks = a.get("marks", ())
            if (a["act"] == "tell" and part.accepts(m.get("label", ""))
                    and "left:0" in marks and (part.sign > 0 or "v:none" in marks
                    or confirmed and confirmed(part.text, a))):
                yield dict(a, sign=part.sign)

    def read(self, text, *, confirmed=None):
        out = []
        for sentence in self.sentences(text):
            said = sentence.strip()
            parts = self.observations(said)
            if parts is None:
                out.append(dict(said=said, alts=self.clause(said), spoken=self.spoken(said)))
            elif len(parts) < 2:
                # A projected head can change case and number. Keep the
                # original mentions for discourse, even on a failed reading.
                alts = list(self.assertions(parts[0], confirmed)) if parts else []
                out.append(dict(said=said, alts=alts, spoken=self.spoken(said)))
            else:
                out.extend(dict(said=said, alts=list(self.assertions(p, confirmed)),
                                spoken=self.spoken(p.text), joint=True) for p in parts)
        return out

    def fragment(self, text):
        parts = self.selectors(text)
        if parts:
            (_, prefix), _ = parts[0]
            asks = text.rstrip().endswith("?")
            return Hint.read(self.selections, parts, follow=asks or bool(prefix),
                             standalone=asks or bool(self.clause(text)))
