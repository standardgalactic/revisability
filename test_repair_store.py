import random
import unittest

from repair_store import *


def rule(head, *body):
    return (frozenset(body), head)


class Locality(unittest.TestCase):
    def test_change_stays_below_and_repair_is_exact(self):
        for seed in range(2000):
            rng = random.Random(seed)
            names, rules = random_store(rng)
            old, accepted = frozenset(), frozenset()
            for new in random_history(rng, names):
                truth = closure(new, rules)
                self.assertLessEqual(accepted ^ truth, descendants(old ^ new, rules), seed)
                self.assertEqual(repair(accepted, old, new, rules), truth, seed)
                old, accepted = new, truth

    def test_cycle_does_not_support_itself(self):
        rules = [rule("b", "a"), rule("c", "b"), rule("b", "c")]
        before = closure({"a"}, rules)
        self.assertEqual(repair(before, frozenset("a"), frozenset(), rules), frozenset())


class Indexed(unittest.TestCase):
    def test_matches_full_recomputation(self):
        for seed in range(2000):
            rng = random.Random(seed)
            names, rules = random_store(rng)
            index, accepted, premises = make_index(rules), set(), set()
            for new in random_history(rng, names):
                indexed_repair(index, accepted, premises, new - premises, premises - new)
                self.assertEqual(accepted, closure(new, rules), seed)

    def test_record_histories(self):
        props = [f"p{i}" for i in range(6)]
        base = [rule("p3", "p0", "p1"), rule("p4", "p3"), rule("p5", "p2/narrow")]
        seen = set()
        for seed in range(500):
            index, accepted, premises = make_index(base), set(), set()
            for event in record_history(random.Random(seed), props):
                seen.add(event.kind)
                apply_event(event, index, accepted, premises)
                self.assertEqual(accepted, closure(premises, index.rules), seed)
        self.assertEqual(seen, {"assert", "corroborate", "copy", "qualify", "withdraw"})

    def test_region_ignores_unrelated_rules(self):
        rules = [rule(f"q{i}", f"p{i}") for i in range(1000)]
        index, accepted, premises = make_index(rules), set(), set()
        indexed_repair(index, accepted, premises, added=[f"p{i}" for i in range(1000)])
        region = indexed_repair(index, accepted, premises, removed=["p7"])
        self.assertEqual(region, {"p7", "q7"})


def random_defaults(rng, atoms=12, rules=18):
    names = [f"a{i}" for i in range(atoms)]
    level = {a: i // 4 for i, a in enumerate(names)}
    made = []
    for _ in range(rules):
        head = rng.choice(names)
        same_or_lower = [a for a in names if level[a] <= level[head]]
        lower = [a for a in names if level[a] < level[head]]
        positive = frozenset(rng.sample(same_or_lower, rng.randint(1, 2)))
        negated = frozenset(rng.sample(lower, min(len(lower), rng.randint(0, 1))))
        made.append((positive, negated, head))
    return names, made, level


class Defaults(unittest.TestCase):
    RULES = [(frozenset({"bird"}), frozenset({"penguin"}), "flies")]
    LEVEL = {"bird": 0, "penguin": 0, "flies": 1}

    def test_adding_evidence_removes_a_conclusion(self):
        self.assertIn("flies", default_closure({"bird"}, self.RULES, self.LEVEL))
        self.assertNotIn("flies", default_closure({"bird", "penguin"},
                                                  self.RULES, self.LEVEL))

    def test_locality_and_exact_repair(self):
        for seed in range(3000):
            rng = random.Random(seed)
            names, rules, level = random_defaults(rng)
            old, accepted = frozenset(), default_closure((), rules, level)
            for new in random_history(rng, names):
                truth = default_closure(new, rules, level)
                self.assertLessEqual(accepted ^ truth,
                                     default_descendants(old ^ new, rules), seed)
                self.assertEqual(default_repair(accepted, old, new, rules, level),
                                 truth, seed)
                old, accepted = new, truth

    def test_cyclic_exception_is_rejected(self):
        rules = [(frozenset(), frozenset({"q"}), "p"),
                 (frozenset(), frozenset({"p"}), "q")]
        with self.assertRaises(ValueError):
            default_closure((), rules, {"p": 0, "q": 1})

    def test_exception_holds_only_for_its_interval(self):
        spans = timeline([("bird", 0, 10), ("penguin", 3, 5)],
                         self.RULES, self.LEVEL)
        self.assertEqual([(s, e, "flies" in a) for s, e, a in spans],
                         [(0, 3, True), (3, 5, False), (5, 10, True)])

    def test_timeline_matches_each_instant(self):
        for seed in range(500):
            rng = random.Random(seed)
            names, rules, level = random_defaults(rng)
            timed = [(a, s, s + rng.randint(1, 6))
                     for a in rng.sample(names, 6) for s in [rng.randint(0, 9)]]
            for start, end, accepted in timeline(timed, rules, level):
                for t in range(start, end):
                    now = {a for a, x, y in timed if x <= t < y}
                    self.assertEqual(accepted, default_closure(now, rules, level))


class Reading(unittest.TestCase):
    RULES = [rule("x<z", "x<y", "y<z")]

    def test_record_probabilities_do_not_fix_answers(self):
        joint = [(0.5, frozenset({"x<y", "y<z"})), (0.5, frozenset())]
        apart = independent_readings({"x<y": 0.5, "y<z": 0.5})
        self.assertEqual(acceptance("x<z", joint, set(), self.RULES), 0.5)
        self.assertEqual(acceptance("x<z", apart, set(), self.RULES), 0.25)

    def test_errors_accumulate_with_depth(self):
        chain = [rule(f"b{i+1}", f"b{i}", f"s{i}") for i in range(10)]
        readings = independent_readings({f"s{i}": 0.99 for i in range(10)})
        got = acceptance("b10", readings, {"b0"}, chain)
        self.assertAlmostEqual(got, 0.99 ** 10)
        self.assertLessEqual(1 - got, 10 * 0.01)

    def test_withdrawal_exposes_wrong_provenance(self):
        rules = [rule("A<B", "doc1"), rule("B<C", "doc2"),
                 rule("A<C", "A<B", "B<C")]
        faulty = rules + [rule("A<C", "doc2")]
        both, second = {"doc1", "doc2"}, {"doc2"}
        self.assertEqual(closure(both, rules), closure(both, faulty))
        self.assertNotIn("A<C", closure(second, rules))
        self.assertIn("A<C", closure(second, faulty))

    def test_distrusting_a_reader_version(self):
        rules = [rule("p", "r1", "v1"), rule("q", "r2", "v2"), rule("t", "p")]
        self.assertEqual(descendants({"v1"}, rules), {"v1", "p", "t"})


class Supports(unittest.TestCase):
    def test_survival_matches_supports(self):
        for seed in range(150):
            rng = random.Random(seed)
            names, rules = random_store(rng, atoms=8, rules=12)
            premises = frozenset(rng.sample(names, 5))
            for atom in names:
                family = supports(atom, premises, rules)
                for n in range(2 ** 5):
                    gone = {p for k, p in enumerate(sorted(premises)) if n >> k & 1}
                    self.assertEqual(atom in closure(premises - gone, rules),
                                     any(not s & gone for s in family), seed)

    def test_copy_entered_as_premise_looks_independent(self):
        naive = [rule("A", "r1"), rule("A", "r2")]
        linked = [rule("A", "r1")]
        self.assertIn("A", closure({"r2"}, naive))
        self.assertNotIn("A", closure({"r2"}, linked))


class Order(unittest.TestCase):
    def test_reversal_suspends_without_refuting(self):
        before = {("A", "B"), ("B", "C"), ("C", "D")}
        after = {("A", "B"), ("C", "B"), ("C", "D")}
        self.assertEqual(order_status("A", "D", before), "entailed")
        self.assertEqual(order_status("A", "D", after), "undetermined")


X, Y, Z, W = "?x", "?y", "?z", "?w"
TRANS = [((("b", X, Y), ("b", Y, Z)), ("b", X, Z))]
UNROLLED = [TRANS[0], ((("b", X, Y), ("b", Y, Z), ("b", Z, W)), ("b", X, W))]
TWO_ONLY = [((("e", X, Y), ("e", Y, Z)), ("b", X, Z))]


class Induction(unittest.TestCase):
    def test_redundant_rule_is_equivalent(self):
        self.assertTrue(uniformly_contained(TRANS, UNROLLED))
        self.assertTrue(uniformly_contained(UNROLLED, TRANS))

    def test_bounded_program_fails_the_test_and_at_depth(self):
        base = [((("e", X, Y),), ("b", X, Y))]
        general = base + [((("b", X, Y), ("e", Y, Z)), ("b", X, Z))]
        bounded = base + TWO_ONLY
        self.assertFalse(uniformly_contained(general, bounded))
        chain = [("e", str(i), str(i + 1)) for i in range(3)]
        self.assertIn(("b", "0", "3"), datalog_closure(chain, general))
        self.assertNotIn(("b", "0", "3"), datalog_closure(chain, bounded))


class Revision(unittest.TestCase):
    """States are premise sets; events toggle one premise."""

    def classes(self, premises, rules, queries):
        states = [frozenset(p for k, p in enumerate(premises) if n >> k & 1)
                  for n in range(2 ** len(premises))]
        update = lambda s, e: s ^ {e}
        observe = lambda s: tuple(q in closure(s, rules) for q in queries)
        return states, update, observe, revision_classes(states, premises, update, observe)

    def test_same_answers_now_different_later(self):
        rules = [rule("A", "r1"), rule("A", "r2")]
        _, _, observe, classes = self.classes(["r1", "r2"], rules, ["A"])
        one, both = frozenset({"r1"}), frozenset({"r1", "r2"})
        self.assertEqual(observe(one), observe(both))
        self.assertNotEqual(classes[one], classes[both])

    def test_updates_preserve_equivalence(self):
        for seed in range(100):
            rng = random.Random(seed)
            names, rules = random_store(rng, atoms=7, rules=10)
            premises = names[:5]
            states, update, _, classes = self.classes(premises, rules, names[5:])
            for x in states:
                for y in states:
                    if classes[x] == classes[y]:
                        for e in premises:
                            self.assertEqual(classes[update(x, e)], classes[update(y, e)])

    def test_exact_consolidation_floor(self):
        premises = [f"p{i}" for i in range(8)]
        _, _, _, classes = self.classes(premises, [], premises)
        self.assertEqual(len(set(classes.values())), 2 ** 8)


class Field(unittest.TestCase):
    def test_step_bound_keeps_density_nonnegative(self):
        nodes = range(6)
        for seed in range(2000):
            rng = random.Random(seed)
            density = {n: rng.random() for n in nodes}
            velocity = {(i, j): rng.uniform(-3, 3) for i in nodes for j in nodes if i < j}
            after = euler_step(density, velocity, 1 / max_outflow(nodes, velocity))
            self.assertGreaterEqual(min(after.values()), -1e-12, seed)
            self.assertAlmostEqual(sum(after.values()), sum(density.values()))

    def test_too_large_a_step_goes_negative(self):
        after = euler_step({0: 1.0, 1: 0.0}, {(0, 1): 1.0}, 2.0)
        self.assertLess(after[0], 0)


if __name__ == "__main__":
    unittest.main()
