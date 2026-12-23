import unittest
from collections import Counter

from persist import *
from repair_store import default_closure
from world import shortcut_accuracy

SMALL = Settings(objects=3, horizon=8, moves=3)


def by_the_two_rules(evidence, obj, first, last):
    """Ground the rules: starts gives holds next; holds persists unless
    something ends it."""
    rules, level, premises = [], {}, set()
    for t in range(first, last):
        here = {r for o, r, at in evidence if o == obj and at == t}
        for room in ROOMS:
            now, nxt = ("holds", room, t), ("holds", room, t + 1)
            end, begin = ("ends", room, t), ("starts", room, t)
            level.update({now: 1, nxt: 1, end: 0, begin: 0})
            rules.append((frozenset({begin}), frozenset(), nxt))
            rules.append((frozenset({now}), frozenset({end}), nxt))
            if room in here:
                premises.add(begin)
            if here - {room}:
                premises.add(end)
    held = default_closure(premises, rules, level)
    out = {}
    for t in range(first + 1, last + 1):
        rooms = [a[1] for a in held if a[0] == "holds" and a[2] == t]
        out[t] = (UNKNOWN if not rooms else
                  rooms[0] if len(rooms) == 1 else DISPUTED)
    return out


class Persistence(unittest.TestCase):
    def test_truth_agrees_with_the_two_rules(self):
        for seed in range(40):
            first = origin(seed)
            for _, _, _, _, after in changes(generate(seed, SMALL)):
                for obj in OBJECTS[:SMALL.objects]:
                    want = by_the_two_rules(after, obj, first,
                                            first + SMALL.horizon)
                    self.assertEqual(
                        {t: locate(after, obj, t) for t in want}, want, seed)

    def test_exact_methods_stay_exact_through_every_change(self):
        for seed in range(150):
            s = Settings()
            built = [k(OBJECTS[:s.objects], s.horizon, origin(seed))
                     for k in (Full, Forward, Cutoff)]
            for _, _, removed, added, after in changes(generate(seed)):
                want = truth(built[0].cells, after)
                for system in built:
                    system.change(removed, added)
                    self.assertEqual(system.table, want, seed)

    def test_answers_and_as_of_answers_follow_the_evidence(self):
        kinds = Counter()
        for seed in range(40):
            active, then = {}, {}
            history = generate(seed)
            for i, step in enumerate(history):
                if step[0] == "report":
                    active[step[1]] = step[2:5]
                    then[step[1]] = list(active.values())
                elif step[0] == "withdraw":
                    del active[step[1]]
                else:
                    _, obj, time, asof, answer, _ = step
                    held = then[asof] if asof else active.values()
                    self.assertEqual(locate(held, obj, time), answer)
                    kinds[bool(asof)] += 1
        self.assertGreater(kinds[True], 0)
        self.assertGreater(kinds[False], kinds[True])

    def test_reports_arrive_late(self):
        late = 0
        for seed in range(20):
            times = [s[4] for s in generate(seed) if s[0] == "report"]
            late += sum(b < a for a, b in zip(times, times[1:]))
        self.assertGreater(late, 100)


class Measures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.found = measure(range(1000, 1025))

    def test_cutoff_is_cheaper(self):
        cost = {n: m["cost"] for n, m in self.found.items()}
        self.assertLess(cost["Cutoff"], cost["Forward"])
        self.assertLess(cost["Forward"], cost["Full"])

    def test_each_flaw_shows_up(self):
        for name in ("Discard", "ArrivalOrder", "LastHeard"):
            self.assertGreater(self.found[name]["collateral"], 0, name)
            self.assertGreater(self.found[name]["residual"], 0, name)


class Leakage(unittest.TestCase):
    def test_shortcuts_stay_near_the_commonest_answer(self):
        data = lambda seeds: [e for s in seeds for e in examples(generate(s))]
        train, test = data(range(400)), data(range(1000, 1150))
        common = max(Counter(a for _, a in test).values()) / len(test)
        for f in (query_only, last_statement, last_about_object,
                  commonest_room):
            self.assertLess(shortcut_accuracy(f, train, test) - common,
                            0.05, f.__name__)


if __name__ == "__main__":
    unittest.main()
