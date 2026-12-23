import unittest

from bench import *

SEEDS = range(1000, 1012)


class Benchmarks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = measure(SEEDS)

    def test_exact_methods_make_no_errors(self):
        for name in ("Full", "Local"):
            self.assertEqual(self.found[name]["residual"], 0)
            self.assertEqual(self.found[name]["collateral"], 0)

    def test_local_repair_recomputes_less(self):
        full, local = self.found["Full"], self.found["Local"]
        self.assertLess(local["recomputed"], full["recomputed"] / 4)
        self.assertLess(local["cost"], full["cost"])

    def test_silence_looks_good_on_the_two_error_rates(self):
        silent, stale = self.found["Silent"], self.found["Stale"]
        self.assertEqual(silent["collateral"], 0)
        self.assertLess(silent["residual"], stale["residual"])
        self.assertEqual(silent["before"]["entailed"], 0)

    def test_redundant_reports_let_damage_show(self):
        def damage(redundancy):
            return measure(SEEDS, Settings(redundancy=redundancy),
                           (OverDelete,))["OverDelete"]["collateral"]
        self.assertEqual(damage(0.0), 0)
        self.assertGreater(damage(0.6), 0)

    def test_every_change_leaves_the_exact_store_correct(self):
        for seed in SEEDS:
            history = generate(seed)
            everyone = names_in(history)
            system = Local(everyone, list(opening(history).values()))
            for _, _, removed, added, after in changes(history):
                system.change(after, removed, added)
                self.assertEqual({q: system.answer(*q)
                                  for q in truth(everyone, after)},
                                 truth(everyone, after), seed)


if __name__ == "__main__":
    unittest.main()
