import random
import unittest
from itertools import product

from repair_store import *


def rule(head, *body):
    return (frozenset(body), head)


class Cutoff(unittest.TestCase):
    def test_matches_full_recomputation(self):
        for seed in range(2000):
            rng = random.Random(seed)
            names, rules = random_store(rng)
            old, accepted = frozenset(), frozenset()
            for new in random_history(rng, names):
                got, done = cutoff_repair(accepted, old, new, rules)
                self.assertEqual(got, closure(new, rules), seed)
                self.assertLessEqual(done, descendants(old ^ new, rules))
                old, accepted = new, got

    def test_stops_at_an_unchanged_conclusion(self):
        rules = [rule("h", "p"), rule("h", "q")] + [rule(f"x{i}", "h") for i in range(50)]
        before = frozenset({"p", "q"})
        _, done = cutoff_repair(closure(before, rules), before, frozenset("q"), rules)
        self.assertEqual(done, {"p", "h"})


class Conflicts(unittest.TestCase):
    def cases(self):
        for seed in range(1500):
            rng = random.Random(seed)
            names, rules = random_store(rng, atoms=9, rules=10)
            premises = frozenset(rng.sample(names, 5))
            conflicts = [frozenset(rng.sample(names, 2)) for _ in range(2)]
            yield seed, premises, rules, conflicts

    def test_enumeration_is_complete(self):
        for seed, p, rules, conflicts in self.cases():
            self.assertEqual(resolutions(p, rules, conflicts),
                             brute_resolutions(p, rules, conflicts), seed)

    def test_hitting_set_characterisation(self):
        for seed, p, rules, conflicts in self.cases():
            for d in brute_resolutions(p, rules, conflicts):
                for c in conflicts:
                    self.assertTrue(any(all(s & d for s in supports(a, p, rules))
                                        for a in c), seed)

    def test_separate_conflicts_combine(self):
        tried = 0
        for seed, p, rules, (c, d) in self.cases():
            used = [frozenset().union(*(s for a in x for s in supports(a, p, rules)))
                    for x in (c, d)]
            if used[0] & used[1] or not (used[0] and used[1]):
                continue
            tried += 1
            apart = {x | y for x, y in product(resolutions(p, rules, [c]),
                                               resolutions(p, rules, [d]))}
            self.assertEqual(apart, resolutions(p, rules, [c, d]), seed)
        self.assertGreater(tried, 10)


def intended_origins(r, records, links, accepted_links):
    parents = [p for c, p in links if c == r and (c, p) in accepted_links]
    if not parents:
        return {s for n, s, _ in records if n == r}
    return set().union(*(intended_origins(p, records, links, accepted_links)
                         for p in parents))


class Copies(unittest.TestCase):
    records = [("r0", "ann", "w"), ("r1", "bo", "w"), ("r2", "cy", "w")]
    links = [("r1", "r0"), ("r2", "r1")]

    def said(self, premises, rules, level):
        return {a for a in default_closure(premises, rules, level)
                if a.startswith("said:")}

    def test_chain_after_a_middle_link_is_withdrawn(self):
        rules, level = copy_rules(self.records, self.links)
        self.assertEqual(self.said({"r2", "g", "c:r1:r0", "c:r2:r1"}, rules, level),
                         {"said:ann:w"})
        self.assertEqual(self.said({"r2", "g", "c:r2:r1"}, rules, level),
                         {"said:bo:w"})

    def test_fixing_the_speaker_at_link_time_is_wrong(self):
        rules, level = fixed_speaker_copy_rules(
            self.records, self.links, {"r1": "ann", "r2": "ann"})
        self.assertEqual(self.said({"r2", "g", "c:r2:r1"}, rules, level),
                         {"said:ann:w"})  # should be bo

    def test_every_history_and_repair(self):
        for seed in range(600):
            rng = random.Random(seed)
            records = [(f"r{i}", rng.choice("stuv"), "w") for i in range(5)]
            links = [(f"r{c}", f"r{p}") for c in range(5) for p in range(c)
                     if rng.random() < 0.3]
            rules, level = copy_rules(records, links)
            items = ["g"] + [r for r, _, _ in records] + \
                    [f"c:{c}:{p}" for c, p in links]
            old, accepted = frozenset(), default_closure(set(), rules, level)
            for new in random_history(rng, items):
                got = default_repair(accepted, old, new, rules, level)
                self.assertEqual(got, default_closure(new, rules, level), seed)
                held = {(c, p) for c, p in links if f"c:{c}:{p}" in new}
                want = {f"said:{t}:w" for r, _, _ in records
                        if r in new and "g" in new
                        for t in intended_origins(r, records, links, held)}
                self.assertEqual({a for a in got if a.startswith("said:")},
                                 want, seed)
                old, accepted = new, got


if __name__ == "__main__":
    unittest.main()
