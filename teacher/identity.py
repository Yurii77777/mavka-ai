"""Resolve names conservatively. The index is disposable, never a source of facts."""
from collections import Counter
import unicodedata


def normal(name):
    return " ".join(unicodedata.normalize("NFC", name).casefold().split())


class Identity:
    def __init__(self):
        self.names = {}
        self.stats = Counter()

    def register(self, name, subject):
        if not name:
            return
        key = normal(name)
        if key and self.names.setdefault(key, subject) != subject:
            self.names[key] = None

    @classmethod
    def load(cls, db):
        index = cls()
        for sid, title, label in db.execute("select sid,title,label from thing"):
            index.register(title, sid)
            index.register(label, sid)
        for sid, name in db.execute("select thing,name from alias where n>=3"):
            if len(name) >= 3 and any(c.isalpha() for c in name):
                index.register(name, sid)
        return index

    def compare(self, item, answers):
        # answers are (object id or None, held value). A literal is never parsed as an ID.
        entity = item.get("thing")
        text = normal(item.get("text", ""))
        candidate = entity or self.names.get(text)
        verdicts = set()
        for obj, held in answers:
            if not entity and not obj and text == normal(held):
                verdicts.add("exact")
                continue
            other = obj or self.names.get(normal(held))
            if candidate and other:
                if candidate == other:
                    verdicts.add("exact" if entity and obj else "resolved")
                else:
                    verdicts.add("different")
            else:
                verdicts.add("unknown")
        verdict = next(v for v in ("exact", "resolved", "unknown", "different") if v in verdicts)
        self.stats[verdict] += 1
        return None if verdict == "unknown" else verdict != "different"
