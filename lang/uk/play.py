"""Ukrainian features for grounded speech. Reuse the existing analyser."""
from collections import defaultdict
from functools import lru_cache
import unicodedata
from lang.uk import utter

RELATIONS = {"місце": "at", "ім'я": "name", "вік": "age"}


NOUN_MARKS = frozenset(("anim", "inan", "Name", "Surn", "Patr", "masc", "femn", "neut",
                        "plur", "Pltm", "Abbr", "Fixd", "Infr"))


def normalize(text):
    return text.lower().replace("’", "'").replace("ʼ", "'")


def cues(reader, text, first):
    """A noun reading is scored from morphology and shape, never its lemma."""
    word = normalize(text)
    found = defaultdict(set)
    for i, (key, pos, tags, proper) in enumerate(reader.word(text, first)):
        if pos != "NOUN":
            continue
        for case in utter.CASES:
            if case not in tags:
                continue
            features = found[key, case]
            features.add("c=" + case)
            features.update(NOUN_MARKS.intersection(tags))
            flags = {"proper": proper, "cap": text[0].isupper(), "upper": text.isupper(),
                     "title": text.istitle(), "first": first, "literal": word == key,
                     "top": i == 0, "same": len(key) == len(word)}
            features.update(f for f, present in flags.items() if present)
    for (key, case), features in found.items():
        features.add("cases=" + str(sum(k == key for k, _ in found)))
        prefixes = {case} | (features & {"cap", "upper", "title", "first"})
        features.update(p + "*" + f for f in tuple(features) for p in prefixes)
        yield (key, case), tuple(sorted(features))


class Ukrainian:
    def __init__(self, reader=None, weights=None):
        self.weights = weights or {}
        self.reader = reader or utter.Reader()

    def governed(self, lemmas):
        """Never exclude a case when a possible governor is unknown."""
        if lemmas and all(v in self.reader.gov for v in lemmas):
            return set().union(*(self.reader.gov[v] for v in lemmas))

    def asks_who(self, text):
        return any(pos == "NPRO" and "anim" in tags and "pers" not in tags
                   for token in utter.words(text) for _, pos, tags, _ in self.reader.word(token, False))

    def possible_agent(self, value):
        if value.startswith("@"):
            return True
        noun = self.reader.noun(utter.words(value), 0)
        if not noun or noun == "other":
            return True
        return any("inan" not in tags for _, _, tags, _ in noun[0]["heads"])

    def agrees(self, back, entity):
        if entity.startswith("@"):
            return False
        genders = set(back.partition(":")[2].split("/"))
        if " " in entity:
            return any(set(m["agree"].get("gender", ())) & {utter.GENDERS.get(g) for g in genders}
                       for m in self.reader.spoken(entity))
        return any(pos == "NOUN" and key == entity and genders.intersection(tags)
                   for key, pos, tags, _ in self.reader.word(entity, False))

    @lru_cache(maxsize=4096)
    def forms(self, text, prep="", first=False):
        found = {}
        for key, pos, tags, name in self.reader.word(text, first):
            if pos == "NPRO":
                if key in utter.ME and "plur" not in tags:
                    key, pos = "@player", "NOUN"
                elif key == "ти":
                    key, pos = "@self", "NOUN"
                elif key in utter.THEY:
                    gender = next((g for g in utter.GENDERS if g in tags), "plur")
                    key, pos = "@back:" + gender, "NOUN"
            if pos == "PREP":
                key = utter.PREP.get(key, key)
            if pos in ("NOUN", "ADJF", "NPRO"):
                for case in utter.CASES:
                    if case in tags:
                        found[key, (pos, case, prep)] = None
                if any(t in tags for t in utter.CASES):
                    continue
            mood = next((v for v in ("impr", "pres", "past", "futr") if v in tags), "")
            found[key, (pos, mood, prep)] = None
        # A surface form can carry several genders in exactly the same case.
        # Keep all of them until a referent is available.
        back = defaultdict(list)
        for key, tag in found:
            if key.startswith("@back:"):
                back[tag].append(key[6:])
        for tag, genders in back.items():
            for g in genders:
                del found["@back:" + g, tag]
            found["@back:" + "/".join(sorted(genders)), tag] = None
        penalty = {}
        if self.weights:
            scores = {reading: sum(self.weights.get(x, 0) for x in features)
                      for reading, features in cues(self.reader, text, first)}
            peak = max(scores.values(), default=0)
            penalty = {k: peak - v for k, v in scores.items()}
        return tuple((k, tag, penalty.get((k, tag[1]), 0) if tag[0] == "NOUN" else 0)
                     for k, tag in found)

    def terms(self, text, *, any_case=False):
        """Nominal spellings and anchors before applying verb government.

        A fixed phrase can contain its own genitive, independent of the
        predicate. Leave those cases visible to the alignment learner.
        """
        pieces = utter.words(normalize(text))
        if pieces and pieces[-1] in ("?", ".", "!"):
            pieces.pop()
            pieces = [w for w in pieces if len(w) != 1 or unicodedata.category(w) != "Pd"]
        tokens = []
        for i, word in enumerate(pieces):
            forms = self.forms(word, first=i == 0)
            # Preserve the grammatical class of a personal pronoun alongside
            # its conversational identity. Other noun phrases stay lexical.
            cases = {case for _, pos, tags, _ in self.reader.word(word, i == 0)
                     if pos == "NPRO" and "pers" in tags for case in utter.CASES if case in tags}
            forms += tuple(("@person", ("NPRO", case, "pers"), 0) for case in sorted(cases))
            keys = (word, *((k, tag[0]) for k, tag, _ in forms
                            if tag[0] in ("NOUN", "ADJF") and (any_case or tag[1] == "nomn")))
            tokens.append((tuple(dict.fromkeys(keys)), forms))
        return tokens

    def questions(self, examples):
        """Expose the opening interrogative and the nominative participant.
        Every topic competes for the same opening, even if it has no slot.
        """
        for (key, _), row in examples:
            words = tuple(forms for _, forms in self.terms(row["question"]))
            i = next((n for n, w in enumerate(words) if not any(
                tag[0] == "PREP" for _, tag, _ in w)), len(words))
            if i == len(words) or not any(tag[0] == "NPRO" for _, tag, _ in words[i]):
                continue
            cue = tuple(tuple(x for x in w if x[1][0] in ("PREP", "NPRO")) for w in words[:i+1])
            slots = [n for n, w in enumerate(words) if any(
                k.startswith("@") and tag[:2] == ("NOUN", "nomn") for k, tag, _ in w)]
            yield key, row["key"], cue, words, slots[0] if len(slots) == 1 else None

    def encode(self, text, *, mentions=None, detached=None):
        pieces = utter.words(text)
        if pieces and pieces[-1] in (".", "!"):
            pieces.pop()
        # A subordinate answer is quoted as a single argument. Its embedded
        # text cannot be interpreted as a command or a separate assertion.
        if len(pieces) > 1 and pieces[0].lower() in self.reader.g["subordinators"] and "?" not in pieces:
            return self.sequence(pieces[:1]) + (((" ".join(pieces[1:]), ("CLAUSE", "", ""), 0),),)
        return self.sequence(pieces, mentions=mentions, detached=detached)

    def sequence(self, pieces, *, mentions=None, detached=None):
        parts, forms = [], []
        prep, until = "", 0
        for i, t in enumerate(pieces):
            if i < until:
                continue
            if t == "?":
                forms.append([])
                parts.append(((("punct", "?"), ("PUNCT", "", ""), 0),))
                continue
            variants = self.forms(t, prep, i == 0)
            prefix = next((v for v, tag, _ in variants if tag[0] == "PREP"), "")
            if prefix and not prep:
                prep = prefix
                continue
            readings = self.reader.word(t, i == 0)
            grouped = mentions is not None and not (detached and detached(variants))
            group = self.reader.noun(pieces, i) if grouped else None
            if group and group != "other" and group[0].get("mods"):
                noun, until = group
                mention = self.reader.mention(noun, None)
                mentions.append(mention)
                label = mention["label"].lower()
                readings = [(label, pos, tags, proper) for _, pos, tags, proper in noun["heads"]]
                variants = tuple((label, tag, cost) for _, tag, cost in self.forms(noun["said"], prep)
                                 if tag[0] == "NOUN")
            parts.append(variants)
            forms.append(readings)
            prep = ""
        if prep:
            forms.append([])
            parts.append(((prep, ("PREP", "", ""), 0),))
        verbs = [[x for x in word if x[1] == "VERB"] for word in forms]
        # A separately interpreted modifier cannot govern the arguments
        # of the remaining clause. Keep its token for full coverage.
        governors = [v for word, v in zip(parts, verbs) if v and not (detached and detached(word))]
        if len(governors) != 1 or "," in pieces:
            return tuple(parts)
        verbs = governors[0]
        lemmas = {x[0] for x in verbs}
        possible = self.governed(lemmas)
        if possible is not None:
            possible.add("nomn")

        def allowed(key, tag, readings):
            if tag[0] != "NOUN" or tag[2] or any(r[1] == "VERB" for r in readings):
                return True
            if possible is not None and tag[1] not in possible:
                return False
            if tag[1] != "nomn" or key.startswith("@"):
                return True
            heads = [r for r in readings if r[0] == key and r[1] == "NOUN"]
            return self.reader.agrees(verbs, {"heads": heads, "how": "noun"})

        return tuple(tuple(t for t in variants if allowed(t[0], t[1], readings))
                     for variants, readings in zip(parts, forms))
