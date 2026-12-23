"""Persistence worlds: objects move, reports arrive late and are corrected.

A move at time t takes effect from t + 1 and persists until the next move,
following the two rules of the chapter on change. The answer to "where was
the object at time t" is a room, "unknown" before the first known move, or
"disputed" when standing reports put the latest move in different rooms.

A history is a list of steps:
    ("report", number, object, room, time, template)
    ("withdraw", number)
    ("query", object, time, asof, answer, previous)
asof is None for the current evidence, or a report number k, meaning the
evidence as it stood just after report k was received.
"""
import random
from collections import Counter, namedtuple

from bench import score

ROOMS = ("kitchen", "study", "cellar", "porch")
OBJECTS = ("lamp", "key", "ladder", "kettle", "ledger", "drill")
UNKNOWN = "unknown"
DISPUTED = "disputed"
ANSWERS = ROOMS + (UNKNOWN, DISPUTED)
TEMPLATES = {
    "moved": "The {o} was moved to the {r} at {t}.",
    "fronted": "At {t}, the {o} went into the {r}.",
    "passive": "The {r} received the {o} at {t}.",
}
TRAIN_TEMPLATES = ("moved", "fronted")

Settings = namedtuple(
    "Settings",
    "objects horizon moves delay error_rate witness_rate asof_rate templates",
    defaults=(4, 20, 6, 4.0, 0.25, 0.15, 0.2, TRAIN_TEMPLATES))


def origin(seed):
    """The hour at which this world's clock starts. It differs between
    worlds, so that the number in a question says nothing by itself."""
    return random.Random(f"origin {seed}").randrange(100, 900)


def locate(evidence, obj, time):
    """The room of the latest move before the given time."""
    moves = [(t, r) for o, r, t in evidence if o == obj and t < time]
    if not moves:
        return UNKNOWN
    latest = max(t for t, _ in moves)
    rooms = {r for t, r in moves if t == latest}
    return rooms.pop() if len(rooms) == 1 else DISPUTED


def deliveries(rng, s, start):
    """Reports and corrections in the order in which they arrive."""
    out, number = [], 0
    for obj in OBJECTS[:s.objects]:
        hours = range(start, start + s.horizon)
        times = rng.sample(hours, s.moves)
        spare = [t for t in hours if t not in times]
        rng.shuffle(spare)
        for time in times:
            room = rng.choice(ROOMS)
            arrival = time + rng.expovariate(1 / s.delay)
            number += 1
            said = (obj, room, time)
            if rng.random() < s.error_rate and spare:
                if rng.random() < 0.5:
                    wrong = (obj, rng.choice([r for r in ROOMS if r != room]),
                             time)
                else:
                    wrong = (obj, room, spare.pop())
                later = arrival + rng.expovariate(1 / s.delay)
                out.append((arrival, [("report", number, *wrong)]))
                out.append((later, [("withdraw", number),
                                    ("report", number + 1, *said)]))
                number += 1
            else:
                out.append((arrival, [("report", number, *said)]))
            if rng.random() < s.witness_rate:
                number += 1
                out.append((arrival + rng.expovariate(1 / s.delay),
                            [("report", number, *said)]))
    out.sort(key=lambda d: d[0])
    # number the reports in order of arrival
    renamed = {}
    for _, group in out:
        for step in group:
            if step[0] == "report":
                renamed[step[1]] = len(renamed) + 1
    return [[(step[0], renamed[step[1]], *step[2:]) for step in group]
            for _, group in out]


def generate(seed, settings=Settings()):
    rng = random.Random(seed)
    s = settings
    history, active, then, asked = [], {}, {}, {}
    start = origin(seed)

    def ask():
        asof = None
        if then and rng.random() < s.asof_rate:
            asof = rng.choice(sorted(then))
        evidence = then[asof] if asof else set(active.values())
        # choose so that the room last heard of is no guide to the answer
        last = {}
        for obj, room, _ in (active.values() if not asof else then[asof]):
            last[obj] = room
        cells = [(o, t) for o in OBJECTS[:s.objects]
                 for t in range(start + 1, start + s.horizon + 1)]
        want_hit = rng.random() < 1 / len(ANSWERS)
        groups = {}
        for o, t in cells:
            truth = locate(evidence, o, t)
            if (truth == last.get(o, UNKNOWN)) == want_hit:
                groups.setdefault(truth, []).append((o, t))
        if not groups:
            return
        truth = rng.choice(sorted(groups))
        obj, time = rng.choice(groups[truth])
        history.append(("query", obj, time, asof, truth,
                        asked.get((obj, time, asof))))
        asked[obj, time, asof] = truth

    for group in deliveries(rng, s, start):
        for step in group:
            if step[0] == "report":
                _, number, obj, room, time = step
                active[number] = (obj, room, time)
                history.append(step + (rng.choice(s.templates),))
            else:
                del active[step[1]]
                history.append(step)
        newest = max(active)
        then[newest] = list(active.values())
        ask()
    return history


# Text

def render(step):
    if step[0] == "report":
        _, number, obj, room, time, template = step
        return f"Report {number}: " + TEMPLATES[template].format(
            o=obj, r=room, t=time)
    if step[0] == "withdraw":
        return f"Report {step[1]} is withdrawn."
    _, obj, time, asof = step[:4]
    before = f"Going by what was held after report {asof}, " if asof else ""
    return f"{before}where was the {obj} at {time}?"


def examples(history):
    """Pairs (visible lines, answer) for the revising presentation."""
    seen, out = [], []
    for step in history:
        line = render(step)
        if step[0] == "query":
            out.append((seen + [line], step[4]))
        seen.append(line)
    return out


# Shortcut models

def mentioned(line):
    return [w.strip(".,?:") for w in line.split()]


def rooms_heard(lines):
    """Rooms named in reports about the queried object, in order heard."""
    obj = next(w for w in mentioned(lines[-1]) if w in OBJECTS)
    return [w for line in lines[:-1] if obj in mentioned(line)
            for w in mentioned(line) if w in ROOMS]


def query_only(lines):
    return tuple(mentioned(lines[-1]))[-4:]


def last_statement(lines):
    words = mentioned(lines[-2]) if len(lines) > 1 else []
    return tuple(w for w in words if w in ROOMS)


def last_about_object(lines):
    return tuple(rooms_heard(lines)[-1:])


def commonest_room(lines):
    heard = Counter(rooms_heard(lines))
    return tuple(r for r, _ in heard.most_common(1))


# Systems

class System:
    """table[object, time] is the room believed; cost counts cells computed."""

    def __init__(self, objects, horizon, start):
        self.cells = [(o, t) for o in objects
                      for t in range(start + 1, start + horizon + 1)]
        self.end = start + horizon
        self.evidence = []  # (object, room, time) in order of arrival
        self.table = {c: UNKNOWN for c in self.cells}
        self.cost = self.recomputed = 0

    def compute(self, obj, time):
        self.cost += 1
        self.recomputed += 1
        return locate(self.evidence, obj, time)

    def change(self, removed, added):
        for report in removed:
            self.evidence.remove(report)
        self.evidence += added
        self.repair(removed, added)

    def answer(self, obj, time):
        return self.table[obj, time]


class Full(System):
    def repair(self, removed, added):
        for cell in self.cells:
            self.table[cell] = self.compute(*cell)


class Forward(System):
    """Recompute everything later than a changed report."""

    def repair(self, removed, added):
        for obj, start in starts(removed + added).items():
            for t in range(start + 1, self.end + 1):
                self.table[obj, t] = self.compute(obj, t)


class Cutoff(System):
    """Go forward and stop once a value is unchanged past every change."""

    def repair(self, removed, added):
        changed = removed + added
        for obj, start in starts(changed).items():
            last = max(t for o, _, t in changed if o == obj)
            for t in range(start + 1, self.end + 1):
                new = self.compute(obj, t)
                if t > last + 1 and new == self.table[obj, t]:
                    break
                self.table[obj, t] = new


class Discard(Cutoff):
    """Forget everything after a withdrawn report and never rederive it."""

    def repair(self, removed, added):
        for obj, start in starts(removed).items():
            for t in range(start + 1, self.end + 1):
                self.table[obj, t] = UNKNOWN
        super().repair([], added)


class ArrivalOrder(Full):
    """Take the report heard last to be the move that happened last."""

    def compute(self, obj, time):
        self.cost += 1
        for o, room, t in reversed(self.evidence):
            if o == obj and t < time:
                return room
        return UNKNOWN


class LastHeard(Full):
    """Ignore the time asked about."""

    def compute(self, obj, time):
        self.cost += 1
        for o, room, _ in reversed(self.evidence):
            if o == obj:
                return room
        return UNKNOWN


class AppendOnly(Cutoff):
    """Take in new reports and ignore every withdrawal."""

    def change(self, removed, added):
        super().change([], added)


class Silent(System):
    def change(self, removed, added):
        pass

    def answer(self, obj, time):
        return UNKNOWN


def starts(reports_):
    """The earliest changed time for each object."""
    found = {}
    for obj, _, time in reports_:
        found[obj] = min(time, found.get(obj, time))
    return found


SYSTEMS = (Full, Forward, Cutoff, Discard, ArrivalOrder, LastHeard,
           AppendOnly, Silent)


def changes(history):
    """Yield (kind, evidence before, removed, added, evidence after)."""
    active, i = {}, 0
    while i < len(history):
        step, removed, added = history[i], [], []
        before = list(active.values())
        if step[0] == "withdraw":
            removed.append(active.pop(step[1]))
            if i + 1 < len(history) and history[i + 1][0] == "report":
                i += 1
                step = history[i]
        if step[0] == "report":
            active[step[1]] = step[2:5]
            added.append(step[2:5])
        if removed or added:
            kind = "correction" if removed else "new report"
            yield kind, before, removed, added, list(active.values())
        i += 1


def truth(cells, evidence):
    return {c: locate(evidence, *c) for c in cells}


def measure(seeds, settings=Settings(), systems=SYSTEMS, kind="correction"):
    totals = {s.__name__: Counter() for s in systems}
    for seed in seeds:
        built = [s(OBJECTS[:settings.objects], settings.horizon, origin(seed))
                 for s in systems]
        cells = built[0].cells
        for this, before, removed, added, after in changes(
                generate(seed, settings)):
            old, new = truth(cells, before), truth(cells, after)
            for system in built:
                said = {c: system.answer(*c) for c in cells}
                cost = system.cost
                system.change(removed, added)
                if this == kind:
                    t = totals[type(system).__name__]
                    t["cost"] += system.cost - cost
                    score(t, old, new, said,
                          {c: system.answer(*c) for c in cells})

    def mean(t, key, count):
        return t[key] / t[count] if t[count] else None

    return {name: {
        "residual": mean(t, "res", "res_n"),
        "collateral": mean(t, "col", "col_n"),
        "cost": mean(t, "cost", "changes"),
        "altered": mean(t, "altered", "changes"),
        "unknown_before": mean(t, UNKNOWN, UNKNOWN + "_n"),
        "rooms_before": sum(t[r] for r in ROOMS) /
        sum(t[r + "_n"] for r in ROOMS),
        "changes": t["changes"],
        "without_effect": t["unchanged_world"]}
        for name, t in totals.items()}


def main(seeds=range(1000, 1060)):
    for kind in ("correction", "new report"):
        found = measure(seeds, kind=kind)
        first = found["Full"]
        print(f"\n{first['changes']} {kind}s, {first['altered']:.1f} answers "
              f"altered on average, {first['without_effect']} without effect")
        print("system        residual collateral  cost  rooms-before "
              "unknown-before")
        for name, m in found.items():
            print(f"{name:13} {m['residual']:8.3f} {m['collateral']:10.3f} "
                  f"{m['cost']:5.1f} {m['rooms_before']:9.2f} "
                  f"{m['unknown_before']:11.2f}")


if __name__ == "__main__":
    main()
