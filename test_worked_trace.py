"""The construction example of the specification chapter, as a permanent test."""
import random
import unittest

from repair_store import *


def rule(head, *body):
    return (frozenset(body), head)


RULES = [rule("w<i", "r1"), rule("i<t", "g"), rule("t<i", "r2"),
         rule("w<t", "w<i", "i<t"), rule("i<w", "i<t", "t<w")]
CONFLICTS = [frozenset({"i<t", "t<i"})]


class Trace(unittest.TestCase):
    def test_before_the_invoice(self):
        self.assertIn("w<t", closure({"r1", "g"}, RULES))

    def test_the_dispute_and_its_resolution(self):
        premises = frozenset({"r1", "r2", "g"})
        found = resolutions(premises, RULES, CONFLICTS)
        self.assertEqual(found, {frozenset({"r2"}), frozenset({"g"})})
        self.assertIn("w<t", closure(premises - {"r2"}, RULES))
        other = closure(premises - {"g"}, RULES)
        self.assertNotIn("w<t", other)
        self.assertNotIn("t<w", other)
        self.assertIn("w<t", closure({"r1", "g"}, RULES))

    def test_a_faithful_copy_changes_no_saying(self):
        records = [("r1", "office", "w<i"), ("r3", "uploader", "w<i")]
        rules, level = copy_rules(records, [("r3", "r1")])
        held = {"g", "r1", "g:office:w<i", "g:uploader:w<i"}
        before = default_closure(held, rules, level)
        after = default_closure(held | {"r3", "c:r3:r1"}, rules, level)
        said = lambda x: {a for a in x if a.startswith("said:")}
        self.assertEqual(said(before), said(after))
        self.assertIn("w<i", after)


class Sizes(unittest.TestCase):
    def test_changed_within_recomputed_within_descendants(self):
        for seed in range(2000):
            rng = random.Random(seed)
            names, rules = random_store(rng)
            old, accepted = frozenset(), frozenset()
            for new in random_history(rng, names):
                got, done = cutoff_repair(accepted, old, new, rules)
                self.assertLessEqual(accepted ^ got, done, seed)
                self.assertLessEqual(done, descendants(old ^ new, rules), seed)
                old, accepted = new, got


class Redaction(unittest.TestCase):
    def test_removing_an_exception_creates_a_conclusion(self):
        rules = [(frozenset({"bird"}), frozenset({"injured"}), "flies")]
        level = {"bird": 0, "injured": 0, "flies": 1}
        then = default_closure({"bird", "injured"}, rules, level)
        redacted = default_closure({"bird"}, rules, level)
        self.assertEqual(redacted - then, {"flies"})


if __name__ == "__main__":
    unittest.main()
