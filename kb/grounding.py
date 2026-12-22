"""Project the existing Talk resolver onto one current scene. No second fact store."""
from typing import NamedTuple
from talk import Talk


class Note(NamedTuple):
    said: str
    example: int | None
    mentions: tuple = ()
    reads: tuple = ()
    quantity: tuple = ()  # subject, cardinality and original phrase
    counts: tuple = ()    # (participant, how many of it take part in the event)


class Ambiguity(Exception):
    """Several existing entities match one mention."""

    def __init__(self, values=(), frames=()):
        super().__init__(values)
        self.values, self.frames = values, frames


def noun(key):
    return dict(how="noun", label=key, names=[key], mine=False, agree={}, mods=[])


class Grounding(Talk):
    """Reuse Talk.bind and Talk.choose on an ephemeral index of the active evidence."""

    def __init__(self, context, weights, relations, identity, place):
        super().__init__(None, w=weights)
        self.relations = relations
        self.identity, self.place = identity, place
        self.scene = scene = context.scene
        for i, step in enumerate(scene.history):
            for note in step.source or ():
                for key, mention in note.mentions:
                    self.things[key] = dict(mention, seen=i, place=False)
        for (r, x), value in scene.facts.items():
            if r == identity:
                entry = self.things.setdefault(x, dict(noun(x), place=False, seen=-1))
                entry["names"] = [*entry["names"], value]
            if r == place:
                entry = self.things.setdefault(value, dict(noun(value), place=False, seen=-1))
                entry["place"] = True
        if context.focus:
            self.focus = context.focus[0]
            if self.focus in self.things:
                self.things[self.focus]["seen"] = len(scene.history)

    def reference(self, key, used):
        if self.scene.facts.get((self.identity, key)) in used:
            return Note("", None, reads=((self.identity, key),))

    def key(self, mention):
        if mention["how"] == "speaker":
            return "@player"
        how, result = self.bind(mention)
        if how == "many":
            raise Ambiguity(tuple(result))
        if how == "new":
            return mention["label"].lower()
        return result

    def refer(self, frame):
        if frame[0] in ("fill", "open") or frame[:2] == ("fact", self.identity):
            return frame, ()
        result, reads = list(frame), []
        for i, x in enumerate(frame[2:], 2):
            if x in ("?", "_") or x.startswith("@"):
                continue
            try:
                result[i] = self.key(noun(x))
                if result[i] != x and x in self.things[result[i]]["names"]:
                    reads.append((self.identity, result[i]))
            except Ambiguity as exc:
                choices = tuple(frame[:i] + (v,) + frame[i+1:] for v in exc.values)
                raise Ambiguity(exc.values, choices) from None
        return tuple(result), tuple(reads)

    def labels(self, frame, spoken):
        keys = frame[2:3] if frame[:2] == ("fact", self.identity) else frame[2:]
        return tuple((x, m) for x in keys for m in spoken
                     if x in m["names"] or x == m["label"].lower())

    def mention(self, spoken):
        # A clause can introduce the subject of a following clause without
        # warranting an assertion. These hints live only within the utterance.
        for m in spoken:
            if m.get("obj"):
                x = self.key(m)
                self.things.setdefault(x, dict(m, seen=self.k, place=False))
                self.focus = x

    def interpret(self, readings, effects):
        """Project an existing structured reading onto the same relation symbols."""
        options = [a for a in readings if a["act"] == "ask" or not effects
                   or self.relations.get(a.get("concept")) in effects]
        choice = self.choose({"alts": options}) if options else None
        if not choice:
            return (), ()
        a, _ = choice
        r = self.relations.get(a.get("concept"))
        m = a["subject"]
        def query(x):
            return ("root" if r == self.place else "get", r, x, "?") if r else ("again", "-", x)
        try:
            x = self.key(m)
        except Ambiguity as exc:
            if a["act"] != "ask" or not r:
                raise
            raise Ambiguity(exc.values, tuple(map(query, exc.values))) from None
        if not x:
            return (), ()
        if a["act"] == "ask":
            return (query(x),), ()
        labels = [(x, m)] if m["how"] == "noun" else []
        frames = []
        if m.get("called"):
            frames.append(("fact", self.identity, x, m["called"]["text"].lower()))
        if r and a["act"] == "tell":
            value = a["value"]
            if "thing" in value:
                dest = value["thing"]
                y = self.key(dest)
                if not y:
                    return (), ()
                if dest["how"] == "noun":
                    labels.append((y, dest))
            else:
                y = (value.get("text") or value["number"]).lower()
            frames.append(("deny" if a.get("sign") == -1 else "fact", r, x, y))
        return tuple(frames), tuple(labels)
