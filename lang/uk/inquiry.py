"""Conversation controls and receipts. A public statement uses the reader's morphology."""
from functools import cache
import json
from pathlib import Path

from .. import QUOTED
from .utter import GENDERS, PREP, TOK


def asks_why(text):
    return " ".join(text.casefold().split()).rstrip("?!.") in (
        "чому", "звідки ти це знаєш", "джерело", "покажи джерела")


def control(text):
    body = text.strip()
    command = body.casefold().rstrip(".!")
    if command == "перевір знання":
        return "check", None
    number = command.removeprefix("відкликаю твердження ").removeprefix("№")
    if command.startswith("відкликаю твердження ") and number.isdecimal() and len(number) <= 18:
        return "withdraw", int(number)
    prefix = "джерело — "
    if command.startswith(prefix) and 0 < len(body[len(prefix):].strip()) <= 400:
        return "cite", body[len(prefix):].strip()
    return None, None


@cache
def sayings():
    with Path(__file__).with_name("sayings.jsonl").open(encoding="utf8") as source:
        return [json.loads(line) for line in source if line.strip()]


def predicates(reader, word):
    verbs = {lemma for lemma, pos, tags, _ in reader.word(word, False)
             if pos == "VERB" and "past" in tags}
    return (row for row in sayings() if row["say"][1].get("verb") in verbs)


def unit(reader, pattern, word, cases, modifiers=None):
    units = {lemma for lemma, pos, _, _ in reader.word(pattern[3]["word"], False)
             if pos == "NOUN"}
    return any(lemma in units and pos == "NOUN" and tags.intersection(cases)
               and (modifiers is None or any(tags & adj & GENDERS.keys() for adj in modifiers))
               for lemma, pos, tags, _ in reader.word(word, False))


def complement(reader, text, forms, constructions):
    # Consume the entire question outside a chain. Either the head names a
    # relation directly or it is the unit in one of the verbal sayings.
    words = text.casefold().split()
    if len(words) not in (3, 4):
        return None
    prep, pronoun, noun, *verb = words
    if not any(w == pronoun and any(r[0] == "ask" for r in rs) for w, rs in forms):
        return None
    prep = PREP.get(prep, prep)
    cases = set(reader.g["at"].get(prep, ()))
    if not verb:
        cases.update(reader.g["from"].get(prep, ()))
    modifiers = [tags for _, pos, tags, _ in reader.word(pronoun, False)
                 if pos == "NPRO" and cases & tags]
    if not verb:
        # Case agreement alone would equate proximity with membership.
        # The teacher must also use this preposition with this relation.
        concepts = {lemma for lemma, pos, tags, _ in reader.word(noun, False)
                    if pos == "NOUN" and any(tags & adj & cases and tags & adj & GENDERS.keys() for adj in modifiers)
                    for pre, post, emit, _ in constructions.get(noun, ())
                    if pre[1:3] == (prep, pronoun) and not post and emit == (lemma,)}
    elif "loct" in cases:
        concepts = {r["concept"] for r in predicates(reader, verb[0])
                    if r["say"][2].get("value") == "number" and unit(reader, r["say"], noun, cases, modifiers)}
    else:
        return None
    return concepts.pop() if len(concepts) == 1 else None


def statement_spans(text):
    """Keep quoted names as single spans. Punctuation inside belongs to the name."""
    start = 0
    for title in QUOTED.finditer(text):
        yield from TOK.finditer(text, start, title.start())
        yield title
        start = title.end()
    yield from TOK.finditer(text, start)


def assertion(reader, kinds, text):
    """Read complete slots only. Public names are still resolved by the store."""
    if len(text) > 500 or "\n" in text:
        return None
    body = text.strip().rstrip(".")
    basis = None
    spans = list(statement_spans(body))
    citation = "(джерело — "
    for i, token in enumerate(spans):
        if token[0] == "?":
            return None
        if token[0] == "(" and body.startswith(citation, token.start()):
            basis = body[token.start()+len(citation):-1].strip()
            if not body.endswith(")") or not basis:
                return None
            spans = spans[:i]
            break
    tokens = [m[0] for m in spans]

    def name(span, cases):
        if len(span) == 1 and span[0].re is QUOTED:
            return span[0].group()[1:-1].strip()
        if 0 < len(span) <= 8 and all(t.group()[0].isupper() for t in span):
            for _, pos, tags, _ in reader.word(span[-1].group(), False):
                if pos in ("NOUN", "ADJF") and tags.intersection(cases):
                    return body[span[0].start():span[-1].end()]

    def read(f, subject, value, case, value_cases=("nomn",)):
        if f not in kinds or not (who := name(subject, (case,))):
            return
        if kinds[f] == "year":
            what = value[0].group() if len(value) == 1 else ""
            if not what.isdecimal() or len(what) not in (3, 4):
                return
        elif kinds[f] in ("name", "word"):
            what = name(value, value_cases)
            if not what:
                return
        else:
            return
        return dict(subject=who, concept=f, value=what, domain=f, basis=basis)

    # Nominal predicate and genitive complement. The relation has to be a
    # declared concept, in full. Neither half can contain an unconsumed clause.
    if tokens.count("—") == 1:
        i = tokens.index("—")
        left, right = spans[:i], spans[i+1:]
        for predicate, value in ((left, right), (right, left)):
            for j in range(1, len(predicate)):
                f = " ".join(m[0] for m in predicate[:j]).casefold()
                if claim := read(f, predicate[j:], value, "gent"):
                    return claim
        return None

    # Invert the existing verbal sayings. The complement decides which
    # relation a verb denotes. Consume the whole utterance in either case.
    for i in range(1, min(len(tokens)-1, 9)):
        tail = tokens[i+1:]
        prep = PREP.get(tail[0].lower(), tail[0].lower())
        cases = reader.g["at"].get(prep)
        for row in predicates(reader, tokens[i]):
            pattern = row["say"]
            f, case = row["concept"], pattern[0]["thing"]
            if pattern[2].get("value") == "at" and pattern[2].get("prep") == prep and cases:
                if claim := read(f, spans[:i], spans[i+2:], case, cases):
                    return claim
            if pattern[2].get("value") == "number" and len(tail) == 2 + bool(cases):
                if unit(reader, pattern, tail[-1], cases or ("gent",)):
                    return read(f, spans[:i], spans[-2:-1], case)


def format_step(step):
    description = f"«{step['title']}» → {step['concept']} → {step['key']}"
    if step.get("recalled"):
        description += " (зі збережених доказів)"
    sources = []
    for proof in step.get("origins", ()):
        cell = proof.get("cell")
        origin = (cell or proof)["origin"]
        ref = origin.get("doc") or (cell or proof)["event"]
        if cell:
            ref += f" / {cell['field']}"
        if "rev" in origin:
            ref += f" (версія {origin['rev']})"
        if origin.get("derived_from"):
            ref += " ← " + ", ".join(origin["derived_from"])
        sources.append(f"{origin['source']} {ref}")
    return description + " (" + ", ".join(sources or step["witnesses"]) + ")"


def explain(receipt):
    if not receipt:
        return "У цій розмові немає попередньої відповіді з джерелом."
    parts = [format_step(s) for s in receipt.get("steps", ())]
    parts.extend(f"З нашої розмови — «{quote.rstrip('.')}»." for quote in receipt.get("quotes", ()) if quote)
    if receipt.get("source"):
        parts.append(f"Джерело — «{receipt['source']}». " + receipt.get("quote", ""))
    if receipt.get("status") == "budget":
        parts.append("Вичерпала час або ліміт перевірок.")
    elif receipt.get("status") == "unavailable":
        parts.append("Не вдалося прочитати джерело.")
    elif receipt.get("status") == "unverified":
        parts.append("Не маю перевірених першоджерел для цієї відповіді.")
    elif receipt.get("status") == "denied":
        parts.append("У базі є явне заперечення цього зв’язку.")
    elif receipt.get("status") == "conflict":
        parts.append("Знайшла несумісні свідчення.")
    elif receipt.get("status") == "unlinked":
        parts.append("Не можу однозначно пов’язати назву зі статтею.")
    if receipt.get("gap"):
        gap = receipt["gap"]
        if receipt["status"] == "relation":
            parts.append(f"Що саме ти хочеш дізнатися про «{gap['title']}»?")
        elif receipt["status"] == "multiple":
            parts.append(f"Для «{gap['title']}» у полі «{gap['concept']}» є кілька значень.")
        else:
            parts.append(f"Не вдалося перевірити «{gap['concept']}» для «{gap['title']}».")
    return "\n  ".join(parts) or "Не знайшла достатніх доказів."


def render(r):
    receipt = r["research"]
    if receipt["status"] == "relation":
        return explain(receipt)
    if not r["key"]:
        return "Не знаю. " + explain(receipt)
    steps = receipt["steps"]
    if len(steps) == 1:
        return f"{r['key']} (не певна). " + format_step(steps[0])
    chain = " → ".join([steps[0]["title"]] + [s["key"] for s in steps])
    return f"{r['key']} (не певна). {chain}."


def review_words(result):
    if "withdrawn" in result:
        return "Твердження відкликано." if result["withdrawn"] else "Не знайшла такого активного твердження."
    if "checked" in result:
        return (f"Перевірено зв’язків — {result['checked']}. Відкликано висновків — {result['invalidated']}. "
                f"Побудовано заново — {result['rebuilt']}.")
    note = result["assessment"]
    if note["status"] == "ambiguous":
        return f"Уточни повну назву предмета твердження №{note['id']}."
    receipt = result["research"]
    state = note["verdict"]
    if state == "accepted":
        msg = "Знайшла підтвердження."
    elif state in ("rejected", "disputed", "challenged"):
        msg = f"Твій варіант — «{note['proposed']}». У джерелах бачу «{result['key']}»."
    else:
        msg = "Поки бракує незалежних свідчень."
    msg += " " + explain(receipt).rstrip(".") + "."
    if result.get("citation"):
        return msg + " Занотувала посилання. Для підтвердження потрібна перевірка самого джерела."
    if state == "challenged":
        msg += " Твої попередні відповіді в цій темі підтверджувалися. Маєш ще одне незалежне джерело?"
    elif state != "accepted":
        msg += " На чому ґрунтується це твердження?"
    return msg + f" (твердження №{note['id']})"
