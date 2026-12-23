"""Revision benchmarks on the ordering worlds. Standard library only.

A change is one withdrawal (with its replacement, if any) or one new report.
The queries are all ordered pairs of names. The correct answers come from
the generator's world, never from the system under test. Cost is the number
of report edges examined while searching, plus, for the local method, one for
each name it has to look at when choosing what to recompute.
"""
from collections import Counter

from world import Settings, generate, reachable

STATUSES = ("entailed", "refuted", "undetermined")


def search(after, start):
    """Names reachable from start, and the number of edges examined."""
    seen, stack, cost = set(), [start], 0
    while stack:
        for y in after.get(stack.pop(), ()):
            cost += 1
            if y not in seen:
                seen.add(y)
                stack.append(y)
    seen.discard(start)
    return seen, cost


def adjacency(edges):
    after = {}
    for x, y in edges:
        after.setdefault(x, []).append(y)
    return after


class System:
    """below[x] holds the names x is believed to be before."""

    def __init__(self, everyone, edges):
        self.everyone = everyone
        self.below, self.cost, self.recomputed = {}, 0, 0
        self.recompute(edges, everyone)
        self.cost = self.recomputed = 0

    def recompute(self, edges, sources):
        after = adjacency(edges)
        for x in sources:
            self.below[x], cost = search(after, x)
            self.cost += cost
            self.recomputed += 1

    def answer(self, x, y):
        if y in self.below[x]:
            return "entailed"
        return "refuted" if x in self.below[y] else "undetermined"


class Full(System):
    """The reference: derive everything again from the current evidence."""

    def change(self, edges, removed, added):
        self.recompute(edges, self.everyone)


class Local(System):
    """Recompute only the names that could reach a changed report."""

    def change(self, edges, removed, added):
        tails = {x for x, _ in removed + added}
        self.cost += len(self.everyone)  # finding the region is not free
        self.recompute(edges, [n for n in self.everyone
                               if n in tails or self.below[n] & tails])


class Stale(System):
    """Ignore every change."""

    def change(self, edges, removed, added):
        pass


class OverDelete(System):
    """Discard whatever might have used a withdrawn report; never rederive."""

    def change(self, edges, removed, added):
        for x, y in removed:
            lost = {y} | self.below[y]
            for n in self.everyone:
                if n == x or x in self.below[n]:
                    self.below[n] = self.below[n] - lost
        self.recompute(edges, [x for x, _ in added])


class DirectOnly(System):
    """Update the reports themselves but none of their consequences."""

    def change(self, edges, removed, added):
        for x, y in removed:
            self.below[x] = self.below[x] - {y}
        for x, y in added:
            self.below[x] = self.below[x] | {y}


class Silent(System):
    """Always answer undetermined."""

    def answer(self, x, y):
        return "undetermined"

    def change(self, edges, removed, added):
        pass


SYSTEMS = (Full, Local, OverDelete, DirectOnly, Stale, Silent)


def opening(history):
    """The reports that precede everything else."""
    edges = {}
    for step in history:
        if step[0] != "report":
            break
        edges[step[1]] = (step[2], step[3])
    return edges


def changes(history):
    """Yield (kind, edges before, removed, added, edges after)."""
    edges = opening(history)
    i = len(edges)
    while i < len(history):
        step, removed, added = history[i], [], []
        before = list(edges.values())
        if step[0] == "report":
            edges[step[1]] = (step[2], step[3])
            added.append((step[2], step[3]))
        elif step[0] == "withdraw":
            x, y = edges.pop(step[1])
            removed.append((x, y))
            following = history[i + 1] if i + 1 < len(history) else (None,)
            if following[0] == "report" and following[2:4] == (y, x):
                edges[following[1]] = (y, x)
                added.append((y, x))
                i += 1
        if removed or added:
            kind = "withdrawal" if removed else "addition"
            yield kind, before, removed, added, list(edges.values())
        i += 1


def truth(everyone, edges):
    below = reachable(dict(enumerate(edges)), everyone)
    return {(x, y): "entailed" if y in below[x] else
            "refuted" if x in below[y] else "undetermined"
            for x in everyone for y in everyone if x != y}


def names_in(history):
    return sorted({n for s in history if s[0] == "report" for n in s[2:4]})


def score(t, old, new, said, now):
    """Add one change to the tallies of one system."""
    affected = {q for q in new if old[q] != new[q]}
    wrong = {q for q in new if now[q] != new[q]}
    held = [q for q in new if old[q] == new[q] and said[q] == old[q]]
    t["changes"] += 1
    t["altered"] += len(affected)
    t["unchanged_world"] += not affected
    if affected:
        t["res"] += len(wrong & affected) / len(affected)
        t["res_n"] += 1
    if held:
        t["col"] += len(wrong & set(held)) / len(held)
        t["col_n"] += 1
    for status in set(old.values()):
        of = [q for q in old if old[q] == status]
        t[status] += sum(said[q] == status for q in of) / len(of)
        t[status + "_n"] += 1


def measure(seeds, settings=Settings(), systems=SYSTEMS, kind="withdrawal"):
    """Mean measures over all changes of one kind."""
    totals = {s.__name__: Counter() for s in systems}
    for seed in seeds:
        history = generate(seed, settings)
        everyone = names_in(history)
        built = [s(everyone, list(opening(history).values()))
                 for s in systems]
        for this, before, removed, added, after in changes(history):
            old, new = truth(everyone, before), truth(everyone, after)
            affected = [q for q in new if old[q] != new[q]]
            for system in built:
                said = {q: system.answer(*q) for q in new}
                cost, done = system.cost, system.recomputed
                system.change(after, removed, added)
                if this != kind:
                    continue
                t = totals[type(system).__name__]
                t["cost"] += system.cost - cost
                t["recomputed"] += system.recomputed - done
                score(t, old, new, said, {q: system.answer(*q) for q in new})

    def mean(t, key, count):
        return t[key] / t[count] if t[count] else None

    return {name: {
        "residual": mean(t, "res", "res_n"),
        "collateral": mean(t, "col", "col_n"),
        "before": {s: mean(t, s, s + "_n") for s in STATUSES},
        "cost": mean(t, "cost", "changes"),
        "recomputed": mean(t, "recomputed", "changes"),
        "altered": mean(t, "altered", "changes"),
        "changes": t["changes"],
        "without_effect": t["unchanged_world"]}
        for name, t in totals.items()}


def main(seeds=range(1000, 1040)):
    for kind in ("withdrawal", "addition"):
        found = measure(seeds, kind=kind)
        first = found["Full"]
        print(f"\n{first['changes']} {kind}s, {first['altered']:.1f} answers "
              f"altered on average, {first['without_effect']} without effect")
        print("system       residual collateral   cost  names   "
              "correct before (ent ref und)")
        for name, m in found.items():
            before = " ".join(f"{m['before'][s]:.2f}" for s in STATUSES)
            print(f"{name:12} {m['residual']:8.3f} {m['collateral']:10.3f} "
                  f"{m['cost']:6.0f} {m['recomputed']:6.1f}   {before}")


if __name__ == "__main__":
    main()
