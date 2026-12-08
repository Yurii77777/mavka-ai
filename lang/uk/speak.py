# speak.py - the grammar of a sentence that says one fact. The fact is given (a thing, a concept, a value); the way to
# say it is given too (a saying of the teacher: the places of a sentence in their order). Here only the forms are made:
# a name in a case, a verb that agrees with the thing it speaks of, the preposition before a place.
#
# Where the forms come from: the dictionary (pymorphy3 with the Ukrainian dictionary). It says which forms a word has.
# When it gives several forms for one place ("у Нью-Йорку" / "у Нью-Йоркові", "народився" / "народивсь"), the one that
# the texts of the store write more often IN THAT PLACE is taken: the dictionary allows, the texts choose. For a name
# after a preposition the place is "right after that preposition": "базару" is written often, but as another case, and
# after "в" people write "базарі". When the texts say nothing there, the form is not sure. No form is made up: a word
# the dictionary does not know, or a group of words whose build is not sure, is not put in a case - then there is no
# sentence (None and the reason), and the one who asked says the fact plainly.
#
# The rules written here by heart: the turn of "у" and "в" (Український правопис 2019, § 23), and what a group of
# words is: adjectives that agree with a noun, then the noun.
import re, json, os
import pymorphy3
VOWELS = "аеєиіїоуюя"; GENDER = {"m": "masc", "f": "femn", "n": "neut"}; CASES = ("nomn", "gent", "datv", "accs", "ablt", "loct")
class Speaker:
    def __init__(s, count=None, grammar=None):       # count(word) -> how often the texts of the store write it
        s.m = pymorphy3.MorphAnalyzer(lang="uk"); s.count = count or (lambda w, before=None: 0)      # count(form, before) -> how often the texts write the form (right after the word "before", when given)
        s.at = next(json.loads(l)["at"] for l in open(grammar or os.path.join(os.path.dirname(os.path.abspath(__file__)), "grammar.jsonl"), encoding="utf-8") if '"at"' in l)
    def pick(s, forms, before=None):                 # of the forms the dictionary allows, the one the texts write most in that place; None when there are several and the texts choose none
        forms = list(dict.fromkeys(forms))
        if len(forms) < 2: return forms[0] if forms else None
        n = [s.count(f, before) for f in forms]; return forms[n.index(max(n))] if max(n) else None
    def like(s, word, form):                         # the capital letters of the word, put on its form
        if word.isupper() and len(word) > 1: return form.upper()
        return "-".join(f.capitalize() if w[:1].isupper() else f for w, f in zip(word.split("-"), form.split("-"))) if word.count("-") == form.count("-") else (form.capitalize() if word[:1].isupper() else form)
    def nouns(s, w):                                 # the readings of a word as a noun in the nominative, when the dictionary knows the word
        return [p for p in s.m.parse(w) if "NOUN" in p.tag and p.tag.case == "nomn"] if s.m.word_is_known(w) else []
    def cased(s, p, case):                           # a reading in a case: the forms of its word with the same number
        return [f.word for f in p.lexeme if f.tag.case == case and f.tag.number == p.tag.number and f.tag.POS == p.tag.POS and (p.tag.POS != "ADJF" or f.tag.gender == p.tag.gender)]
    def name(s, phrase, case, before=None):                       # a name in a case -> (the words, None) or (None, why not)
        W = phrase.split()
        if case == "nomn": return phrase, None
        if not W or not all(re.fullmatch(r"[^\W\d_]+(?:[-'’ʼ][^\W\d_]+)*", w) for w in W): return None, "not words alone"
        N = s.nouns(W[-1])
        if not N: return None, "a word the dictionary does not know"
        heads = {}; unsure = False
        for p in N:                                  # the noun: every reading must give the same form, or the name has two meanings and no sure form
            adj = []
            for w in W[:-1]:
                A = [a for a in s.m.parse(w) if "ADJF" in a.tag and a.tag.case == "nomn" and a.tag.number == p.tag.number and (p.tag.number == "plur" or a.tag.gender == p.tag.gender)] if s.m.word_is_known(w) else []
                if not A: adj = None; break
                adj.append(s.pick(s.cased(A[0], case), before if w is W[0] else None))
            if adj is None or None in adj: continue
            C = s.cased(p, case); f = s.pick(C, before if len(W) == 1 else None)
            if not f and len(set(C)) > 1: unsure = True
            if f: heads[tuple(adj) + (f,)] = 1
        if not heads: return None, "the dictionary gives several forms and the texts choose none" if unsure else "the build of the name is not sure" if len(W) > 1 else "the dictionary gives no form"
        if len(heads) > 1: return None, "the name has two readings"
        return " ".join(s.like(w, f) for w, f in zip(W, next(iter(heads)))), None
    def verb(s, lemma, gender, number):              # the past form that agrees with the thing -> (the word, None) or (None, why not)
        g = "plur" if number == "pl" else GENDER.get(gender)
        if not g: return None, "the gender of the thing is not known"
        F = [f.word for p in s.m.parse(lemma) if "VERB" in p.tag for f in p.lexeme if "past" in f.tag and (f.tag.number == "plur" if g == "plur" else f.tag.gender == g)]
        return (s.pick(F), None) if F else (None, "the dictionary gives no form")
    def prep(s, p, before, after):                   # "у" or "в" (Правопис 2019, § 23): by the sounds on both sides
        if p not in ("в", "у"): return p
        a = after.lower(); b = before.lower()[-1:] if before else ""
        if a[:1] in VOWELS: return "в"
        if a[:1] in "вф" or a[1:2] == "в" or a[:3] == "льв": return "у"
        return "в" if b in VOWELS else "у"
    def say(s, saying, thing, value, gender=None, number=None):      # a saying and a fact -> (the sentence, None) or (None, why not)
        out = []
        for part in saying:
            if "word" in part: out.append(part["word"]); continue
            if "verb" in part:
                w, why = s.verb(part["verb"], gender, number)
                if not w: return None, why
                out.append(w); continue
            what = thing if "thing" in part else value; how = part.get("thing", part.get("value"))
            if how == "number":                      # a number is said as it is written
                if not re.fullmatch(r"\d+", what): return None, "not a number"
                out.append(what); continue
            prep = part.get("prep"); case = s.at[prep][0] if how == "at" else how
            w, why = s.name(what, case, prep)
            if not w: return None, why
            out += ([s.prep(prep, out[-1] if out else "", w)] if prep else []) + [w]
        t = " ".join(out); return t[:1].upper() + t[1:] + ".", None
def selftest():
    T = {"народився": 9, "народивсь": 1, "народилася": 9, "народилась": 5, "в нью-йорку": 9, "в нью-йоркові": 1, "базару": 9, "в базарі": 2, "в львові": 9, "в моринцях": 3}; S = Speaker(count=lambda w, before=None: T.get((before + " " if before else "") + w, 0)); f = lambda c: [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "teacher", "sayings.jsonl"), encoding="utf-8") if c in l][0]["say"]
    born = f('"місце народження"'); cap = f('"столиця"'); year = f('"дата народження"')
    assert S.say(born, "Тарас Шевченко", "Моринці", "m", "sg") == ("Тарас Шевченко народився в Моринцях.", None), S.say(born, "Тарас Шевченко", "Моринці", "m", "sg")
    assert S.say(born, "Хтось", "Сполучені Штати Америки", "m", "sg") == (None, "the build of the name is not sure")      # a noun with another noun after it: which word takes the case is not sure, so there is no sentence
    assert S.say(born, "Хтось", "Нью-Йорк", "m", "sg")[0] == "Хтось народився в Нью-Йорку."      # the dictionary allows "Нью-Йоркові" too: the texts choose
    assert S.say(born, "Леся Українка", "Одеса", "f", "sg")[0] == "Леся Українка народилася в Одесі."
    assert S.say(born, "Іван Франко", "Львів", "m", "sg")[0] == "Іван Франко народився у Львові."
    assert S.say(born, "Хтось", "Російська імперія", "m", "sg")[0] == "Хтось народився в Російській імперії."
    assert S.say(born, "Хтось", "Базар", "m", "sg")[0] == "Хтось народився в Базарі." and S.say(born, "Хтось", "Майдан", "m", "sg") == (None, "the dictionary gives several forms and the texts choose none")      # "базару" is written often, as another case: what counts is what stands after "в"
    assert S.say(born, "Хтось", "Харлем", "m", "sg") == (None, "a word the dictionary does not know")
    assert S.say(born, "Хтось", "Одеса", "mf", "sg") == (None, "the gender of the thing is not known")
    assert S.say(cap, "Україна", "Київ")[0] == "Столиця України — Київ." and S.say(year, "Тарас Шевченко", "1814", "m", "sg")[0] == "Тарас Шевченко народився 1814 року."
    assert S.prep("в", "народився", "Одесі") == "в" and S.prep("в", "народилася", "Києві") == "в" and S.prep("в", "помер", "Києві") == "у" and S.prep("в", "народилася", "Франції") == "у"
    print("speak: a fact is said in a sentence, or not said at all")
if __name__ == "__main__": selftest()
