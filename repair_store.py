"""Exact reference implementation for Learning and Repair. Standard library only.

A rule is a pair (body, head), with body a frozenset of atoms.
In Datalog rules an atom is a tuple (predicate, term, ...) and variables are
strings beginning with '?'.
"""
import random
from collections import namedtuple
from itertools import combinations


# Justification store

def closure(premises, rules, fixed=frozenset()):
    """Least set containing premises and fixed atoms and closed under rules."""
    accepted = set(premises) | set(fixed)
    changed = True
    while changed:
        changed = False
        for body, head in rules:
            if head not in accepted and body <= accepted:
                accepted.add(head)
                changed = True
    return frozenset(accepted)


def descendants(seed, rules):
    reached = set(seed)
    changed = True
    while changed:
        changed = False
        for body, head in rules:
            if head not in reached and body & reached:
                reached.add(head)
                changed = True
    return frozenset(reached)


def repair(accepted, old_premises, new_premises, rules):
    """Recompute only below the changed premises."""
    region = descendants(old_premises ^ new_premises, rules)
    outside = accepted - region
    local = [(b, h) for b, h in rules if h in region]
    return closure(new_premises & region, local, fixed=outside)


def supports(atom, premises, rules):
    """Minimal premise sets deriving atom. Exponential; for small stores."""
    found = []
    ordered = sorted(premises)
    for size in range(len(ordered) + 1):
        for chosen in map(frozenset, combinations(ordered, size)):
            if not any(s <= chosen for s in found) and atom in closure(chosen, rules):
                found.append(chosen)
    return found


# Indexed store: work is proportional to the rules touching the affected region

Index = namedtuple("Index", "rules by_body by_head")


def make_index(rules=()):
    index = Index([], {}, {})
    for body, head in rules:
        add_rule(index, body, head)
    return index


def add_rule(index, body, head):
    number = len(index.rules)
    index.rules.append((body, head))
    for atom in body:
        index.by_body.setdefault(atom, []).append(number)
    index.by_head.setdefault(head, []).append(number)


def indexed_repair(index, accepted, premises, added=(), removed=()):
    """Update the sets accepted and premises in place; return the region.

    A rule added since the last call must have a body atom among the
    changed premises, so that its head falls inside the region.
    """
    changed = set(added) | set(removed)
    premises.difference_update(removed)
    premises.update(added)

    region, stack = set(changed), list(changed)
    while stack:
        for r in index.by_body.get(stack.pop(), ()):
            head = index.rules[r][1]
            if head not in region:
                region.add(head)
                stack.append(head)

    accepted.difference_update(region)
    unmet, ready = {}, [a for a in region if a in premises]
    for atom in region:
        for r in index.by_head.get(atom, ()):
            unmet[r] = sum(1 for b in index.rules[r][0] if b not in accepted)
            if unmet[r] == 0:
                ready.append(atom)

    while ready:
        atom = ready.pop()
        if atom in accepted:
            continue
        accepted.add(atom)
        for r in index.by_body.get(atom, ()):
            if r in unmet:
                unmet[r] -= 1
                if unmet[r] == 0:
                    ready.append(index.rules[r][1])
    return region


# Temporal order

def order_status(x, y, premises):
    """premises is a set of pairs (a, b) meaning a is before b."""
    reach = set(premises)
    changed = True
    while changed:
        new = {(a, d) for a, b in reach for c, d in reach if b == c} - reach
        reach |= new
        changed = bool(new)
    if any(a == b for a, b in reach):
        return "inconsistent"
    if (x, y) in reach:
        return "entailed"
    if (y, x) in reach:
        return "refuted"
    return "undetermined"


# Datalog rules

def is_var(term):
    return term.startswith("?")


def match(pattern, fact, binding):
    if pattern[0] != fact[0] or len(pattern) != len(fact):
        return None
    result = dict(binding)
    for term, value in zip(pattern[1:], fact[1:]):
        if is_var(term):
            if result.setdefault(term, value) != value:
                return None
        elif term != value:
            return None
    return result


def datalog_closure(facts, program):
    known = set(facts)
    changed = True
    while changed:
        changed = False
        for body, head in program:
            bindings = [{}]
            for pattern in body:
                bindings = [m for b in bindings for f in known
                            if (m := match(pattern, f, b)) is not None]
            for b in bindings:
                derived = (head[0],) + tuple(b.get(t, t) for t in head[1:])
                if derived not in known:
                    known.add(derived)
                    changed = True
    return frozenset(known)


def freeze(atom):
    return (atom[0],) + tuple("c_" + t[1:] for t in atom[1:])


def uniformly_contained(first, second):
    return all(freeze(head) in datalog_closure(map(freeze, body), second)
               for body, head in first)


# Revisional equivalence of finite machines

def revision_classes(states, events, update, observe):
    """Partition refinement. Returns {state: class number}."""
    def number(key):
        ids = {}
        return {s: ids.setdefault(key(s), len(ids)) for s in states}

    classes = number(observe)
    while True:
        refined = number(lambda s: (classes[s],) +
                         tuple(classes[update(s, e)] for e in events))
        if len(set(refined.values())) == len(set(classes.values())):
            return refined
        classes = refined


# Field transport

def euler_step(density, velocity, h):
    """velocity maps (i, j) to v_ij, stored once per edge."""
    result = dict(density)
    for (i, j), v in velocity.items():
        flux = h * (max(v, 0) * density[i] - max(-v, 0) * density[j])
        result[i] -= flux
        result[j] += flux
    return result


def max_outflow(nodes, velocity):
    out = {n: 0.0 for n in nodes}
    for (i, j), v in velocity.items():
        out[i if v > 0 else j] += abs(v)
    return max(out.values())


# Histories

def random_store(rng, atoms=12, rules=18):
    names = [f"a{i}" for i in range(atoms)]
    made = [(frozenset(rng.sample(names, rng.randint(1, 2))), rng.choice(names))
            for _ in range(rules)]
    return names, made


def random_history(rng, names, length=20):
    """Yield successive premise sets, each differing by one assert or withdraw."""
    premises = frozenset()
    for _ in range(length):
        premises ^= {rng.choice(names)}
        yield premises


# Histories of records

Event = namedtuple("Event", "kind record proposition source")


def record_history(rng, propositions, length=40):
    """Yield assert, corroborate, copy, qualify and withdraw events.

    A record lives until it is withdrawn or qualified. A copy names its
    source and supports nothing by itself.
    """
    live = {}  # record -> proposition, originating records only
    for step in range(length):
        record = f"r{step}"
        kind = rng.choice(["assert", "copy", "qualify", "withdraw"] if live
                          else ["assert"])
        if kind == "assert":
            proposition = rng.choice(propositions)
            if proposition in live.values():
                kind = "corroborate"
            live[record] = proposition
            yield Event(kind, record, proposition, None)
            continue
        source = rng.choice(sorted(live))
        if kind == "copy":
            yield Event(kind, record, live[source], source)
        elif kind == "withdraw":
            del live[source]
            yield Event(kind, source, None, None)
        else:
            narrower = live.pop(source) + "/narrow"
            live[record] = narrower
            yield Event(kind, record, narrower, source)


def apply_event(event, index, accepted, premises):
    if event.kind == "copy":
        return set()  # provenance only; no change in support
    if event.kind == "withdraw":
        return indexed_repair(index, accepted, premises, removed=[event.record])
    add_rule(index, frozenset([event.record]), event.proposition)
    removed = [event.source] if event.kind == "qualify" else []
    return indexed_repair(index, accepted, premises, [event.record], removed)


# Defaults and exceptions: stratified rules (positive, negated, head)

def check_levels(rules, level):
    """level maps every atom to a stratum number."""
    for positive, negated, head in rules:
        if any(level[b] > level[head] for b in positive) or \
           any(level[n] >= level[head] for n in negated):
            raise ValueError(f"not stratified at rule for {head}")


def default_closure(premises, rules, level):
    check_levels(rules, level)
    accepted = set()
    for i in sorted(set(level.values())):
        live = [(pos, head) for pos, neg, head in rules
                if level[head] == i and not neg & accepted]
        here = {a for a in premises if level[a] == i}
        accepted = set(closure(here, live, fixed=accepted))
    return frozenset(accepted)


def default_descendants(seed, rules):
    return descendants(seed, [(pos | neg, head) for pos, neg, head in rules])


def default_repair(accepted, old_premises, new_premises, rules, level):
    """Recompute the affected atoms, stratum by stratum."""
    region = default_descendants(old_premises ^ new_premises, rules)
    result = set(accepted - region)
    for i in sorted({level[a] for a in region}):
        here = {a for a in region if level[a] == i}
        live = [(pos, head) for pos, neg, head in rules
                if head in here and not neg & result]
        result = set(closure(new_premises & here, live, fixed=result))
    return frozenset(result)


# Time: a premise (atom, start, end) holds for start <= t < end

def timeline(timed_premises, rules, level):
    """Return [(start, end, accepted)] between consecutive endpoints."""
    ends = sorted({t for _, s, e in timed_premises for t in (s, e)})
    return [(s, e, default_closure({a for a, x, y in timed_premises
                                    if x <= s and e <= y}, rules, level))
            for s, e in zip(ends, ends[1:])]


# Readings: a distribution is a list of (probability, set of premises)

def acceptance(atom, readings, held, rules):
    return sum(p for p, s in readings if atom in closure(held | s, rules))


def independent_readings(records):
    """records maps each premise to its probability of being read."""
    out = [(1.0, frozenset())]
    for atom, p in records.items():
        out = [(q * w, s | extra) for q, s in out
               for w, extra in ((p, {atom}), (1 - p, set()))]
    return out


# Repair that stops where nothing changes

def components(atoms, rules):
    """Strongly connected components of the atoms, bodies before heads."""
    below = {a: descendants({a}, rules) & atoms for a in atoms}
    groups = {frozenset(b for b in below[a] if a in below[b]) for a in atoms}
    return sorted(groups, key=lambda g: (-len(below[min(g)]), sorted(g)))


def cutoff_repair(accepted, old_premises, new_premises, rules):
    """Return (accepted, atoms recomputed). Rules are fixed."""
    delta = old_premises ^ new_premises
    result, changed, done = set(accepted), set(), set()
    for group in components(descendants(delta, rules), rules):
        local = [(b, h) for b, h in rules if h in group]
        entering = {a for b, _ in local for a in b} - group
        if not (group & delta or entering & changed):
            continue
        done |= group
        new = closure(new_premises & group, local,
                      fixed=result - group) & group
        changed |= (result & group) ^ new
        result = (result - group) | new
    return frozenset(result), frozenset(done)


# Conflicts: a conflict is a set of atoms not to be accepted together

def active(conflicts, accepted):
    return [c for c in conflicts if c <= accepted]


def minimal(sets):
    return {s for s in sets if not any(t < s for t in sets)}


def brute_resolutions(premises, rules, conflicts):
    ordered, found = sorted(premises), []
    for size in range(len(ordered) + 1):
        for d in map(frozenset, combinations(ordered, size)):
            if not any(f <= d for f in found) and \
               not active(conflicts, closure(premises - d, rules)):
                found.append(d)
    return set(found)


def resolutions(premises, rules, conflicts):
    """Branch on one surviving support of each member of an active conflict."""
    found, seen = set(), set()

    def search(withdrawn):
        if withdrawn in seen:
            return
        seen.add(withdrawn)
        left = premises - withdrawn
        now = active(conflicts, closure(left, rules))
        if not now:
            found.add(withdrawn)
            return
        choices = set()
        for atom in now[0]:
            choices |= supports(atom, left, rules)[0]
        for premise in choices:
            search(withdrawn | {premise})

    search(frozenset())
    return minimal(found)


# Copies. A record is (name, speaker, proposition); a link (child, parent)
# is the hypothesis that the child faithfully copies the parent.

def copy_rules(records, links):
    speakers = {s for _, s, _ in records}
    rules, level = [], {"g": 0}
    for r, s, a in records:
        mine = frozenset(f"c:{c}:{p}" for c, p in links if c == r)
        rules.append((frozenset(), mine, f"origin:{r}:{s}"))
        level.update({r: 0, a: 3, f"g:{s}:{a}": 0})
        for t in speakers:
            rules.append((frozenset({r, "g", f"origin:{r}:{t}"}),
                          frozenset(), f"said:{t}:{a}"))
            rules.append((frozenset({f"said:{t}:{a}", f"g:{t}:{a}"}),
                          frozenset(), a))
            level.update({f"origin:{r}:{t}": 1, f"said:{t}:{a}": 2,
                          f"g:{t}:{a}": 0})
    for c, p in links:
        level[f"c:{c}:{p}"] = 0
        for t in speakers:
            rules.append((frozenset({f"c:{c}:{p}", f"origin:{p}:{t}"}),
                          frozenset(), f"origin:{c}:{t}"))
    return rules, level


def fixed_speaker_copy_rules(records, links, speaker_at_link_time):
    """The earlier template: the original speaker is fixed when linking."""
    rules, level = [], {"g": 0}
    content = {r: a for r, _, a in records}
    for r, s, a in records:
        mine = frozenset(f"c:{c}:{p}" for c, p in links if c == r)
        rules.append((frozenset({r, "g"}), mine, f"said:{s}:{a}"))
        level.update({r: 0, a: 3, f"g:{s}:{a}": 0, f"said:{s}:{a}": 2})
    for c, p in links:
        t, a = speaker_at_link_time[c], content[c]
        level.update({f"c:{c}:{p}": 0, f"said:{t}:{a}": 2, f"g:{t}:{a}": 0})
        rules.append((frozenset({c, "g", f"c:{c}:{p}"}), frozenset(),
                      f"said:{t}:{a}"))
    for atom in [x for x in level if x.startswith("said:")]:
        _, t, a = atom.split(":")
        rules.append((frozenset({atom, f"g:{t}:{a}"}), frozenset(), a))
    return rules, level
