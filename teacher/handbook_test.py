"""Offline transfer, provenance and ambiguity checks for supplemental definitions."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import handbook as h
import meronyms
import proof
from reference import Statement


class Sources(unittest.TestCase):
    def test_match_entity_title_and_headword_separately(self):
        page = dict(title="Ротор", pageprops=dict(wikibase_item="Q8"),
                    extract="Ро́тор (англ. rotor) — рухома частина.")
        self.assertEqual(h.entry("ротор", "Q8", page), (("рухома частина",), ""))
        for bad in (dict(pageprops=dict(wikibase_item="Q4")),
                    dict(pageprops=dict(wikibase_item="Q8", disambiguation="")),
                    dict(title="Стартер"), dict(extract="Електроротор — рухома частина.")):
            self.assertFalse(h.entry("ротор", "Q8", page | bad)[0])

    def test_gloss_excludes_other_languages_examples_and_ambiguous_entries(self):
        def gloss(body):
            return h.gloss(dict(revisions=[dict(slots=dict(main=dict(content=body)))]))
        entry = ("{{=uk=}}\n{{імен uk}}\n==== Значення ====\n"
                 "# [[машина|Машина]] для [[роботи]] {{приклад|цитата}}\n# інше\n")
        self.assertEqual(gloss("{{=de=}}\n# eins\n" + entry + "{{=en=}}\n# two"), "Машина для роботи")
        self.assertFalse(gloss(entry.replace("=uk=", "=es=")))
        self.assertFalse(gloss(entry.replace("імен uk", "дієсл uk")))
        self.assertFalse(gloss(entry + "{{імен uk}}"))
        self.assertFalse(gloss(entry.replace("# [[", "# {{невідоме}} [[")))

    def test_unpinned_archives_are_rejected_before_parsing(self):
        with TemporaryDirectory() as root:
            bad = Path(root, "source.zip")
            bad.write_bytes(b"other version")
            with self.assertRaisesRegex(ValueError, "reference archive"):
                list(h.records(bad))
            with self.assertRaisesRegex(ValueError, "item archive"):
                meronyms.read(bad, bad, bad)

    def test_single_noun_is_required_even_when_the_first_sense_looks_useful(self):
        row = dict(title=["брус"], url=h.article_url(h.NEWSUM, "брус", ""), entries=1,
                   heading="БРУС, а, ч.", first='<span style="color:brown">1. Частина споруди.</span>')
        self.assertEqual(h.newsum("брус", row), (("частина споруди",), ""))
        for change in (dict(url="https://example.org/"), dict(entries=2), dict(heading="БРУС, а, ч., перен."),
                       dict(first=row["first"].replace("brown", "blue"))):
            self.assertFalse(h.newsum("брус", row | change)[0])

    def test_typed_pointers_only_at_the_correct_offset(self):
        data = (b"00000000 07 n 02 gadget 0 gizmo 1 05 %p 00000022 n 0000 %s 00000059 n 0000 "
                b"@ 00000015 n 0000 %p 00000016 v 0000 %s 00000023 n 0101 | %p 00000077 n 0000\n")
        self.assertEqual(list(meronyms.parts(data, "00000000-n")),
                         [("part", "00000022-n"), ("material", "00000059-n")])
        with self.assertRaises(ValueError):
            list(meronyms.parts(data, "00000000-v"))


class Transfer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = h.playroom.Reader()

    def candidates(self, text, pos=1):
        return {(rel, label) for rel, label, *_ in
                h.proposals(self.reader, "предмет", pos, text, {"очищення", "сушіння", "збирання"}, {})}

    def test_licensed_action_needs_an_owner_and_a_complete_argument(self):
        for text in ("прилад, призначений для очищення води", "машина для очищення води"):
            self.assertIn(("purpose", "очищення води"), self.candidates(text))
        self.assertIn(("purpose", "сушіння трави"), self.candidates("застосовується для сушіння трави", 2))
        for text, n in (("чохол з фільтром для очищення води", 1),
                        ("прилад не призначений для очищення води", 1),
                        ("машина для очищення води та", 1), ("машина для очищення від", 1),
                        ("набір для насіння", 1), ("машина для очищення води", 2),
                        ("застосовується пристрій для очищення води", 2)):
            self.assertNotIn("purpose", dict(self.candidates(text, n)), text)

    def test_parts_are_not_inherited_from_another_noun(self):
        good = self.candidates("блок, який складається з трубок і кілець")
        self.assertEqual({v for rel, v in good if rel == "part"}, {"трубка", "кільце"})
        for text in ("блок з ланцюгом, що складається з ланок", "блок складається з ланок або"):
            self.assertNotIn(("part", "ланка"), self.candidates(text))

    def test_two_independent_constraints_on_an_adjective(self):
        body = (r'<div style="margin-left:1em">СКЛЯНИЙ, а, е.</div>\n'
                r'<div style="margin-left:1em">// Зробл. зі скла.</div>')
        candidate = ("material", "скляний", "usual-adjective", "скляний")
        rows = {"скляний": [(45, "digest", body)]}
        self.assertFalse(h.licensed(self.reader, candidate, rows, set())[0])
        self.assertEqual(h.licensed(self.reader, candidate, rows, {"скло"}), ("скло", 45, "digest"))
        rows["скляний"].append((88, "other", body))
        self.assertFalse(h.licensed(self.reader, candidate, rows, {"скло"})[0])

    def test_similar_spellings_do_not_cut_off_a_list_or_hide_ambiguity(self):
        found = self.candidates("зроблений з тканини, гуми та скла")
        self.assertEqual({value for rel, value in found if rel == "material"}, {"тканина", "гума", "скло"})
        self.assertNotIn("material", dict(self.candidates("зроблений з тканини не для продажу")))

    def test_joint_action_keeps_the_shared_argument_once(self):
        found = self.candidates("ручний або автоматичний прилад для очищення та сушіння зерна")
        self.assertEqual([v for rel, v in found if rel == "purpose"], ["очищення та сушіння зерна"])
        self.assertNotIn("purpose", dict(self.candidates("прилад для очищення та заміни зерна")))

    def test_coverage_is_frozen_and_ambiguity_blocks_identity(self):
        doc = ("річ", "s", h.ENCYCLOPEDIA, "784", "digest", 1, "малий пристрій", "")
        old = Statement("x", "t", "малий пристрій", (), "definition")
        book = SimpleNamespace(inferred={}, cells={("a", "kind"): [old]})
        facts, _ = h.project(self.reader, book, [doc, doc], {})
        self.assertEqual(list(facts), [("s", "kind", "t")])
        self.assertFalse(any(e["id"] == "node/t" for e in h.events(facts, {"t"})))
        book.cells["b", "kind"] = [old._replace(target="y")]
        self.assertFalse(h.project(self.reader, book, [doc], {})[0])
        book.cells = {("s", "kind"): [old._replace(label="інша назва")]}
        self.assertFalse(h.project(self.reader, book, [doc], {})[0])

    def test_a_typical_material_does_not_prove_a_claim(self):
        doc = ("річ", "s", h.ENCYCLOPEDIA, "784", "digest", 2, "виготовляють зазвичай з паперу", "")
        book = SimpleNamespace(inferred={}, cells={})
        facts, _ = h.project(self.reader, book, [doc], {})
        (s, rel, target), = facts
        label, origin, basis = facts[s, rel, target]
        self.assertEqual((rel, label, basis), ("material", "папір", "context"))
        book.cells[s, rel] = [Statement("id", target, label, tuple(origin.items()), basis)]
        for sign in (-1, 1):
            self.assertFalse(proof.resolve(book, proof.Task("check", s, rel, target, sign)).facts)

    def test_pointers_need_a_unique_live_mapping_and_a_mention_of_the_part(self):
        def item(sense, rank="normal"):
            claim = dict(rank=rank, mainsnak=dict(snaktype="value", datavalue=dict(value=sense)))
            return dict(lastrevid=11, labels=dict(uk=dict(value="гвинт")), claims={"P8814": [claim]})

        def infer(targets, text="корпус із гвинтом"):
            doc = ("апарат", "source", h.ENCYCLOPEDIA, "772", "digest", 1, text, "")
            data = b"00000000 03 n 01 thing 0 01 %p 00000025 n 0000 | a noun\n"
            return list(meronyms.evidence(self.reader, [doc], {}, {"source": item("00000000-n")}, targets, data))

        ok = {"one": item("00000025-n")}
        key, _, origin, _, _ = infer(ok)[0]
        self.assertEqual(key, ("source", "part", "one"))
        self.assertIn("source@11 → one@11", origin["at"])
        self.assertIn("oldid=772", origin["at"])
        self.assertFalse(infer(ok, "корпус із кришкою"))
        self.assertFalse(infer(ok, "не містить гвинта"))
        self.assertFalse(infer(ok | {"two": item("00000025-n")}))
        self.assertFalse(infer({"one": item("00000025-n", "deprecated")}))
        mixed = item("00000025-n")
        mixed["claims"]["P8814"].extend(item("00000125-n")["claims"]["P8814"])
        self.assertFalse(infer({"one": mixed}))

    def test_a_shorter_restatement_does_not_suppress_distinct_arguments(self):
        def doc(text):
            return "річ", "s", h.ENCYCLOPEDIA, "91", "digest", 1, text, ""
        body = (r'<div style="margin-left:1em"><font color="maroon">МИТТЯ</font>, я, с.</div>\n'
                r'<div style="margin-left:1em">1. Дія за знач. мити.</div>')
        index = {"миття": [(1, "x", body)]}
        book = SimpleNamespace(inferred={}, cells={})
        docs = [doc("прилад для миття" + tail) for tail in ("", " скла", " посуду")]
        for items in (docs, docs[::-1]):
            facts, audit = h.project(self.reader, book, items, index)
            self.assertEqual({(rel, label) for (_, rel, _), (label, _, _) in facts.items()},
                             {("kind", "прилад"), ("purpose", "миття скла"), ("purpose", "миття посуду")})
            self.assertEqual([row[7] for row in audit if row[-1] == "more-specific"], ["миття"])

    def test_a_single_reverse_definition_can_disambiguate_an_observed_part(self):
        def noun(n, text):
            return (f'<div style="margin-left:1em"><font color="maroon">ГВИНТ{n}</font>, а, ч. '
                    f'{text}</div>' + r"\n")

        def parts(body, text="корпус із гвинтом", owner="мотор"):
            return list(h.reciprocal(self.reader, owner, text, {"гвинт": [(42, "sha", body)]}))

        a = noun("¹", "Різновид кріплення.")
        b = noun("²", "Деталь мотора, насоса.")
        for owner in ("мотор", "насос"):
            self.assertEqual(parts(a + b, owner=owner),
                             [("part", "гвинт", "reciprocal", h.Backlink("гвинт", 2, 1, ""))])
            self.assertEqual(parts(b + a, owner=owner)[0][1], "гвинт")
        self.assertFalse(parts(a + b, "корпус без кришки"))
        self.assertFalse(parts(a + b, "не містить гвинта"))
        self.assertFalse(parts(a + b, owner="корпус"))
        self.assertFalse(parts(a + b + noun("³", "Частина мотора.")))
        self.assertFalse(parts(a + noun("²", "Частина механізму мотора.")))
        self.assertFalse(parts(a + "<blockquote>Деталь мотора.</blockquote>"))
        numbered = a + r'<div style="margin-left:1em">2. Частина мотора.</div>'
        self.assertEqual(parts(numbered)[0][3], h.Backlink("гвинт", 1, 2, ""))

    def test_reverse_match_resolves_a_form_only_when_all_other_readings_were_checked(self):
        def article(name, gloss):
            body = f'<div style="margin-left:1em"><font color="maroon">{name}</font>, а, ч. {gloss}</div>'
            return [(42, "sha", body)]

        index = {"гвинт": article("ГВИНТ", "Частина мотора.")}

        def matches():
            return list(h.reciprocal(self.reader, "мотор", "x", index))

        with patch.object(h.definition, "noun_forms", return_value=[("гвинт", "болт")]):
            self.assertFalse(matches())
            index["болт"] = article("БОЛТ", "Частина верстата.")
            self.assertEqual(matches()[0][1], "гвинт")
            index["болт"] = article("БОЛТ", "Деталь мотора.")
            self.assertFalse(matches())

    def test_a_class_match_needs_an_existing_grounded_category_and_stays_tentative(self):
        # A noun in a relative clause, outside the direct attribute construction.
        doc = ("машина", "s", h.ENCYCLOPEDIA, "4", "digest", 1, "пристрій, у якому обертається гвинт", "")
        body = '<div style="margin-left:1em"><font color="maroon">ГВИНТ</font>, а, ч. Деталь мотора.</div>'
        book = SimpleNamespace(cells={}, inferred={})

        def components():
            facts, _ = h.project(self.reader, book, [doc], {"гвинт": [(42, "sha", body)]})
            return [v for (_, rel, _), v in facts.items() if rel == "part"]

        self.assertFalse(components())
        category = Statement("type-source", "t", "мотор", (), "context", "s", "kind")
        book.cells["s", "kind"] = [category]
        self.assertFalse(components())
        book.cells["s", "kind"] = [category._replace(basis="citation")]
        (label, origin, basis), = components()
        self.assertEqual((label, basis), ("гвинт", "context"))
        self.assertIn("type-source", origin["at"])
        self.assertIn("СУМ-11 42", origin["at"])


if __name__ == "__main__":
    unittest.main()
