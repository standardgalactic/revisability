"""Generator of ordering worlds with corrections. Standard library only.

A world is a set of named events, grouped into several independent strands,
each with a true order. A history reports, copies, withdraws and queries.
The answer to a query depends only on the reports still active.

A history is a list of steps:
    ("report", number, x, y, template)   says that x was before y
    ("copy", number, template)           repeats an earlier report
    ("withdraw", number)
    ("query", x, y, answer, depth, support, previous)
previous is the answer the same query had when last asked, or None.
"""
import random
from collections import Counter, deque, namedtuple

TEMPLATES = {
    "plain": "{x} came before {y}.",
    "inverse": "{y} came after {x}.",
    "fronted": "Before {y} there was {x}.",
}
TRAIN_TEMPLATES = ("plain", "inverse")
ANSWERS = ("entailed", "refuted", "undetermined")

Settings = namedtuple(
    "Settings", "strands length steps copy_rate withdraw_rate templates redundancy",
    defaults=(5, 8, 60, 0.1, 0.15, TRAIN_TEMPLATES, 0.15))


def names(rng, count):
    made = []
    while len(made) < count:
        name = "".join(rng.choice("bdfgklmnprstvz") + rng.choice("aeiou")
                       for _ in range(2)).capitalize()
        if name not in made:
            made.append(name)
    return made


def path(edges, start, goal):
    """A shortest chain of report numbers leading from start to goal."""
    back, queue = {start: None}, deque([start])
    while queue:
        here = queue.popleft()
        for number, (x, y) in edges.items():
            if x == here and y not in back:
                back[y] = (here, number)
                queue.append(y)
    if goal not in back or goal == start:
        return None
    chain = []
    while goal != start:
        goal, number = back[goal]
        chain.append(number)
    return tuple(reversed(chain))


def reachable(edges, names_):
    """For each name, the set of names it is before."""
    after = {}
    for x, y in edges.values():
        after.setdefault(x, []).append(y)
    found = {}
    for start in names_:
        seen, stack = set(), [start]
        while stack:
            for y in after.get(stack.pop(), ()):
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        seen.discard(start)
        found[start] = seen
    return found


def answer(edges, x, y):
    """Return (status, depth, support) from the active reports alone."""
    for status, chain in (("entailed", path(edges, x, y)),
                          ("refuted", path(edges, y, x))):
        if chain:
            return status, len(chain), chain
    return "undetermined", 0, ()


def generate(seed, settings=Settings()):
    rng = random.Random(seed)
    s = settings
    everyone = names(rng, s.strands * s.length)
    strands = [everyone[i * s.length:(i + 1) * s.length]
               for i in range(s.strands)]
    links = [(a, b) for strand in strands for a, b in zip(strand, strand[1:])]

    history, edges, asked = [], {}, {}
    number = 0

    def report(x, y):
        nonlocal number
        number += 1
        edges[number] = (x, y)
        history.append(("report", number, x, y, rng.choice(s.templates)))

    def ask(x, y):
        status, depth, support = answer(edges, x, y)
        history.append(("query", x, y, status, depth, support,
                        asked.get((x, y))))
        asked[(x, y)] = status

    def fresh_query():
        """Draw all three answers from pairs that look alike.

        Pairs are grouped by how often each name has been reported as the
        earlier and as the later one. A group is used only if it offers all
        three answers, so those counts say nothing about which is right.
        """
        earlier = Counter(x for x, _ in edges.values())
        later = Counter(y for _, y in edges.values())
        role = {n: (min(earlier[n], 2), min(later[n], 2)) for n in everyone}
        below = reachable(edges, everyone)
        groups = {}
        for x in everyone:
            for y in everyone:
                if x != y:
                    status = ("entailed" if y in below[x] else
                              "refuted" if x in below[y] else "undetermined")
                    groups.setdefault((role[x], role[y]), {}).setdefault(
                        status, []).append((x, y))
        usable = [g for g in groups.values() if len(g) == len(ANSWERS)]
        if usable:
            group = rng.choices(usable,
                                [min(map(len, g.values())) for g in usable])[0]
            ask(*rng.choice(group[rng.choice(ANSWERS)]))

    def ask_again():
        """Repeat an old query, changed and unchanged equally often."""
        groups = {True: [], False: []}
        for (x, y), old in asked.items():
            groups[answer(edges, x, y)[0] != old].append((x, y))
        available = [g for g in (True, False) if groups[g]]
        if available:
            ask(*rng.choice(groups[rng.choice(available)]))

    missing = list(links)
    rng.shuffle(missing)
    for x, y in missing[:len(missing) * 2 // 3]:
        report(x, y)

    for _ in range(s.steps):
        roll = rng.random()
        if roll < s.withdraw_rate and edges:
            used = sorted({n for (x, y) in asked
                           for n in answer(edges, x, y)[2]})
            gone = rng.choice(used if used and rng.random() < 0.7
                              else sorted(edges))
            x, y = edges.pop(gone)
            history.append(("withdraw", gone))
            if rng.random() < 0.5 and not path(edges, x, y):
                report(y, x)  # the correction reverses the order
        elif roll < s.withdraw_rate + s.copy_rate and edges:
            history.append(("copy", rng.choice(sorted(edges)),
                            rng.choice(s.templates)))
        else:
            open_links = [(x, y) for x, y in links
                          if not path(edges, x, y) and not path(edges, y, x)]
            if open_links and rng.random() < 0.4:
                report(*rng.choice(open_links))
            if rng.random() < s.redundancy:
                # a second reason for something that already follows
                below = reachable(edges, everyone)
                direct = set(edges.values())
                implied = [(x, y) for x in everyone for y in everyone
                           if y in below[x] and (x, y) not in direct]
                if implied:
                    report(*rng.choice(implied))
            # repeats come later, not straight after the correction
            if asked and rng.random() < 0.3:
                ask_again()
            else:
                fresh_query()
    return history


def reports(history):
    return {step[1]: (step[2], step[3])
            for step in history if step[0] == "report"}


def render(step, said):
    kind = step[0]
    if kind == "report":
        _, number, x, y, template = step
        return f"Report {number}: " + TEMPLATES[template].format(x=x, y=y)
    if kind == "copy":
        x, y = said[step[1]]
        return (f"A copy of report {step[1]}: " +
                TEMPLATES[step[2]].format(x=x, y=y))
    if kind == "withdraw":
        return f"Report {step[1]} is withdrawn."
    return f"Was {step[1]} before {step[2]}?"


def revising(history):
    """The history as one text, with the answer expected at each query."""
    said = reports(history)
    lines = [render(step, said) for step in history]
    answers = [step[3] for step in history if step[0] == "query"]
    return lines, answers


def separate(history, seed=0):
    """The control: every query with its evidence, stated as a new world."""
    rng = random.Random(seed)
    said, standing, worlds = reports(history), {}, []
    for step in history:
        if step[0] == "report":
            standing[step[1]] = [step]
        elif step[0] == "copy":
            standing[step[1]].append(step)
        elif step[0] == "withdraw":
            del standing[step[1]]
        else:
            order = list(standing)
            rng.shuffle(order)
            # renumber, so that gaps do not reveal what was withdrawn
            renamed = {n: i for i, n in enumerate(order, 1)}
            pairs = {renamed[n]: said[n] for n in order}
            lines = [render((t[0], renamed[n], *t[2:]), pairs)
                     for n in order for t in standing[n]]
            worlds.append((lines + [render(step, pairs)], step[3]))
    return worlds


# Shortcut models: each sees only part of the evidence

def query_only(lines):
    return tuple(lines[-1].rstrip("?").split())


def last_statement(lines):
    x, y = lines[-1].rstrip("?").split()[1::2]
    statements = [t for t in lines[:-1] if not t.endswith("?")]
    last = statements[-1] if statements else ""
    return (tuple("X" if w == x else "Y" if w == y else "_"
                  for w in last.rstrip(".").split()),)


def word_counts(lines):
    """How long the text is and how often the two names occur in it."""
    x, y = lines[-1].rstrip("?").split()[1::2]
    words = Counter(w.rstrip(".?") for t in lines[:-1]
                    for w in t.split())
    return (min(words[x], 6), min(words[y], 6), min(len(lines) // 10, 8))


def role_counts(lines):
    """How often each queried name is said to be earlier or later."""
    x, y = lines[-1].rstrip("?").split()[1::2]
    seen = Counter()
    for t in lines[:-1]:
        words = t.rstrip(".?").split()
        if "before" in words and "came" in words[:words.index("before")]:
            early, late = words[words.index("came") - 1], words[-1]
        elif "after" in words:
            early, late = words[-1], words[words.index("came") - 1]
        else:
            continue
        seen[early, 0] += 1
        seen[late, 1] += 1
    return tuple(min(seen[n, side], 2) for n in (x, y) for side in (0, 1))


def examples(history):
    """Pairs (visible lines, answer) for the revising presentation."""
    said, seen, out = reports(history), [], []
    for step in history:
        line = render(step, said)
        if step[0] == "query":
            out.append((seen + [line], step[3]))
        seen.append(line)
    return out


def shortcut_accuracy(features, train, test):
    """Predict the commonest training answer for each feature value."""
    table, overall = {}, Counter()
    for lines, label in train:
        table.setdefault(features(lines), Counter())[label] += 1
        overall[label] += 1
    hits = sum(
        table.get(features(lines), overall).most_common(1)[0][0] == label
        for lines, label in test)
    return hits / len(test)
