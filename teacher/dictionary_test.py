"""Small, offline counterexamples for the two source compilers."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from xml.etree.ElementTree import fromstring

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dictionary
from lang.uk import definition
import taxonomy
import typed


def article(word, meaning):
    return (f'<div style="margin-left:1em"><font color="maroon"><b>{word.upper()}</b></font>, а, ч.</div>'
            rf'\n<div style="margin-left:1em">1. {meaning}</div>')


class Extraction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = dictionary.playroom.Reader()

    def claims(self, text):
        index = {term: [(1, "row", article(term, meaning))] for term, meaning in (
            ("очищення", "Дія за знач. очищати."), ("гра", "Дія за знач. грати."),
            ("приведення", "Дія за знач. приводити."), ("збирання", "Дія за знач. збирати."),
            ("насіння", "Зерна рослин."))}
        return [(rel, value) for rel, value, _, _ in
                definition.extract(self.reader, text, dictionary.actions(index))]

    def test_structural_evidence_survives_a_new_headword_but_not_ambiguity(self):
        meaning = "Новий пристрій для очищення повітря."
        for word in ("растер", "лічильник"):
            body = article(word, meaning)
            extra = (r'\n<div style="margin-left:3em">Для пошуку води.</div>'
                     r'\n<div style="margin-left:1em">2. Прилад для писання.</div>')
            text, reason = dictionary.sense(word, body + extra)
            self.assertFalse(reason)
            self.assertEqual(self.claims(text), [("kind", "новий пристрій"),
                                                  ("purpose", "очищення повітря")])
            self.assertEqual(dictionary.sense(word, body + r"\n" + body)[1], "homonyms")
            self.assertFalse(dictionary.sense(word, article(word, "перен. " + meaning))[0])

    def test_incomplete_and_negated_definitions_cannot_supply_a_purpose(self):
        for text in ("Пристрій не для очищення.", "Пристрій для дітей.", "Пристрій для насіння.",
                     "Пристрій для збирання або", "Пристрій для приведення в дію речей."):
            self.assertNotIn("purpose", dict(self.claims(text)), text)
        self.assertIn(("purpose", "відкривати пляшку"),
                      self.claims("Ручний механізм, яким відкривають пляшку."))
        self.assertIn(("purpose", "відкривати пляшку"),
                      self.claims("Комплект ручних інструментів, якими відкривають пляшку."))
        self.assertNotIn("purpose", dict(self.claims("Коробка з ножем, яким відкривають пляшку.")))
        self.assertIn(("purpose", "гра"), self.claims("Предмет для гри."))
        self.assertIn(("part", "ланка"), self.claims("Намисто складається з ланок."))
        nested = self.claims("Пристрій з ланцюгом, що складається з ланок.")
        self.assertIn(("part", "ланцюг"), nested)
        self.assertNotIn(("part", "ланка"), nested)

    def test_ambiguous_prepositions_require_independent_agreement(self):
        word = "пристрій"
        body = article(word, "Пристрій з дерева.")
        rows = {word: [(11, "checksum", body)]}
        def facts(targets):
            return dictionary.project(self.reader, {word: "x"}, {"x"}, targets, rows)[0]
        self.assertFalse(facts({}))
        self.assertFalse(facts({("x", "part", "дерево"): {"id"}}))
        self.assertFalse(facts({("x", "material", "дерево"): {"a", "b"}}))
        self.assertEqual(list(facts({("x", "material", "дерево"): {"d"}})), [("x", "material", "d")])

    def test_a_known_identity_does_not_prove_a_new_edge(self):
        word = "прототип"
        rows = {word: [(1, "hash", article(word, "Малий пристрій."))]}
        existing = {("someone", "kind", "малий пристрій"): {"established"}}
        facts, _ = dictionary.project(self.reader, {word: "new"}, set(), existing, rows)
        self.assertEqual(list(facts), [("new", "kind", "established")])
        existing[("other", "kind", "малий пристрій")] = {"different"}
        facts, audit = dictionary.project(self.reader, {word: "new"}, set(), existing, rows)
        self.assertFalse(facts)
        self.assertEqual(audit[0][-1], "ambiguous-target")


class Ranks(unittest.TestCase):
    def test_shortening_rejects_a_shared_head_and_an_uncorroborated_form(self):
        def aliases(sid, *forms):
            return dict(id=sid, origin={"source": "demo"},
                        record=dict(type="names", thing=sid, names=dict.fromkeys(forms, 1)))
        base = [aliases("a", "сірий заєць", "заєць сірий"), aliases("b", "біла ворона"),
                aliases("term/зайчик", "зайчик")]
        index = {"зайчик": [(4, "hash", article("зайчик", "Зменш. до заєць."))]}
        with patch.object(dictionary, "articles", return_value=index):
            rows = list(taxonomy.aliases(base, {"a", "b"}, None))
            self.assertEqual({name for row in rows for name in row["record"]["names"]}, {"заєць", "зайчик"})
            self.assertEqual([r["target"] for r in rows if r["op"] == "replace"], ["term/зайчик"])
            base.append(aliases("c", "білий заєць"))
            self.assertFalse(list(taxonomy.aliases(base, {"a", "b"}, None)))

    def test_identifiers_are_joined_by_rank_and_source_record_not_by_label(self):
        xml = fromstring("<Taxon><LineageEx><Taxon><Rank>r</Rank><TaxId>44</TaxId></Taxon></LineageEx></Taxon>")
        row = dict(origin=dict(doc="https://example.org/?id=10", source="fixture", rev="v"),
                   record=dict(thing="item", concept="r", value=dict(thing="new")))
        def database(identifier):
            value = dict(rank="normal", mainsnak=dict(datavalue=dict(value=identifier)))
            return {"new": {"claims": {"P685": [value]}}}
        self.assertEqual(taxonomy.partitions([row], {"10": xml}, database("44")),
                         (("fixture", "v"), {"r": {"new": "44"}}))
        with self.assertRaises(ValueError):
            taxonomy.partitions([row], {"10": xml}, database("22"))
        declaration = dict(type="witness", witness="a", of="b")
        for malformed in ({}, {"r": {"a": "42", "b": "42"}}, {"r": {"x": None}}):
            self.assertTrue(typed.record(dict(declaration, partitions=malformed)))


if __name__ == "__main__":
    unittest.main()
