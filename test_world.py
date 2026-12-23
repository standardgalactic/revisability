import os
import subprocess
import sys
import unittest
from collections import Counter

from repair_store import order_status
from world import *

DIGEST = ("import hashlib, world; print(hashlib.sha256(repr("
          "[world.generate(s) for s in range(5)]).encode()).hexdigest())")


class Generator(unittest.TestCase):
    def test_a_seed_fixes_the_history_in_any_process(self):
        seen = {subprocess.run(
            [sys.executable, "-B", "-c", DIGEST], check=True,
            capture_output=True, text=True,
            env={**os.environ, "PYTHONHASHSEED": str(seed)}).stdout
            for seed in (1, 2, 3)}
        self.assertEqual(len(seen), 1)

    def test_answers_and_supports_agree_with_a_second_implementation(self):
        for seed in range(12):
            history = generate(seed)
            said, active = reports(history), {}
            for step in history:
                if step[0] == "report":
                    active[step[1]] = (step[2], step[3])
                elif step[0] == "withdraw":
                    del active[step[1]]
                elif step[0] == "query":
                    _, x, y, status, depth, support, _ = step
                    self.assertEqual(
                        order_status(x, y, set(active.values())), status)
                    self.assertEqual(len(support), depth)
                    self.assertLessEqual(set(support), set(active))

    def test_the_control_holds_the_same_evidence_and_answers(self):
        for seed in range(20):
            history = generate(seed)
            worlds = separate(history)
            self.assertEqual([a for _, a in worlds], revising(history)[1])
            for lines, label in worlds:
                numbers = {int(t.split(":")[0].split()[1])
                           for t in lines if t.startswith("Report")}
                self.assertEqual(numbers, set(range(1, len(numbers) + 1)))
                self.assertFalse(any("withdrawn" in t for t in lines))

    def test_accumulating_histories_never_change_an_entailment(self):
        for seed in range(20):
            for step in generate(seed, Settings(withdraw_rate=0.0)):
                self.assertNotEqual(step[0], "withdraw")
                if step[0] == "query" and step[6] not in (None, "undetermined"):
                    self.assertEqual(step[3], step[6])

    def test_withheld_wording_stays_withheld(self):
        for seed in range(20):
            self.assertFalse(any(t.split(": ")[-1].startswith("Before")
                                 for t in revising(generate(seed))[0]))

    def test_longer_strands_give_deeper_queries(self):
        def deepest(length):
            return max(st[4] for s in range(20)
                       for st in generate(s, Settings(length=length))
                       if st[0] == "query")
        self.assertGreater(deepest(11), deepest(5))


class Leakage(unittest.TestCase):
    """A model that sees only part of the evidence should not do well."""

    @staticmethod
    def data(seeds, repeated):
        out = []
        for seed in seeds:
            history = generate(seed)
            flags = [st[6] is not None for st in history if st[0] == "query"]
            out += [e for e, f in zip(examples(history), flags)
                    if f == repeated]
        return out

    def margins(self, repeated):
        train = self.data(range(150), repeated)
        test = self.data(range(1000, 1075), repeated)
        common = max(Counter(a for _, a in test).values()) / len(test)
        return {f.__name__: shortcut_accuracy(f, train, test) - common
                for f in (query_only, last_statement, word_counts,
                          role_counts)}

    def test_new_queries(self):
        for name, margin in self.margins(False).items():
            self.assertLess(margin, 0.05, name)

    def test_repeated_queries(self):
        found = self.margins(True)
        for name in ("query_only", "last_statement", "word_counts"):
            self.assertLess(found[name], 0.05, name)
        # known weakness: which side a name has appeared on still helps
        self.assertLess(found["role_counts"], 0.12)


if __name__ == "__main__":
    unittest.main()
