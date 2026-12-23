"""Records and state transitions of the system specification. Standard library only.

The state is changed only by apply(). Every event is a dict with a "kind"
and a "principal", and carries every output of a nondeterministic component,
so that the log and the documents it names reproduce the state.

Propositions here have a predicate, arguments and a polarity. Modality,
scope and intervals of validity are not yet represented.
"""
import copy
import hashlib
from itertools import combinations

from repair_store import default_closure

OPERATOR = "operator"
RESTATEMENTS = {"copy", "translation"}
DERIVATIONS = RESTATEMENTS | {"summary", "generation"}


class Rejected(Exception):
    """A precondition failed. The message never repeats event content."""


def require(condition, reason):
    if not condition:
        raise Rejected(reason)


def proposition(predicate, *args, positive=True):
    return (predicate, tuple(args), positive)


def opposite(p):
    return (p[0], p[1], not p[2])


def new_state():
    return {"documents": {}, "records": {}, "rules": {}, "conflicts": {},
            "links": {}, "versions": set(), "components": {},
            "premises": set(), "removed": set(), "log": [], "rejected": []}


def fresh(state, table, name):
    require(name not in state[table] and (table, name) not in state["removed"],
            "identifier already used")


def add_record(state, record, producer, span):
    fresh(state, "records", record["id"])
    state["records"][record["id"]] = {
        "proposition": record["proposition"], "speaker": record["speaker"],
        "producer": producer, "span": span, "time": len(state["log"])}


def speakers(state):
    return {r["speaker"] for r in state["records"].values()}


def known(state, atom):
    """Is atom a record, guard or hypothesis of this state?"""
    kind = atom[0]
    if kind == "record":
        return atom[1] in state["records"]
    if kind == "version":
        return atom[1] in state["versions"] or any(
            r["producer"] == atom[1] for r in state["records"].values())
    if kind == "rule":
        return atom[1] in state["rules"]
    if kind == "standing":
        return atom[1] in speakers(state) and any(
            r["proposition"] == atom[2] for r in state["records"].values())
    if kind == "depends":
        return atom[1:] in state["links"]
    return False


def authorised(state, principal, atom):
    """An operator may change any premise. A source may change its standing,
    and whoever entered a record may change that record."""
    if principal == OPERATOR:
        return True
    if atom[0] == "standing":
        return atom[1] == principal
    if atom[0] == "record":
        record = state["records"][atom[1]]
        return record["span"] is None and record["producer"] == principal
    return False


def has_path(links, start, goal):
    return start == goal or any(
        has_path(links, parent, goal)
        for child, parent in links if child == start)


# Transitions

def ingest(state, e):
    fresh(state, "documents", e["id"])
    state["documents"][e["id"]] = {
        "bytes": e["bytes"], "digest": hashlib.sha256(e["bytes"]).hexdigest(),
        "principal": e["principal"]}


def read(state, e):
    document, start, end = e["span"]
    require(document in state["documents"], "unknown document")
    require(0 <= start <= end <= len(state["documents"][document]["bytes"]),
            "span outside document")
    require(e["version"] in state["versions"], "unregistered reader")
    for record in e["records"]:
        add_record(state, record, e["version"], e["span"])


def enter(state, e):
    require(e["principal"] == OPERATOR or
            e["record"]["speaker"] == e["principal"],
            "not permitted to testify for this speaker")
    add_record(state, e["record"], e["principal"], None)


def activate(state, e):
    atom = e["atom"]
    require(known(state, atom), "unknown premise")
    require(atom not in state["premises"], "already active")
    require(authorised(state, e["principal"], atom), "no authority")
    state["premises"].add(atom)


def withdraw(state, e):
    atom = e["atom"]
    require(atom in state["premises"], "not active")
    require(authorised(state, e["principal"], atom), "no authority")
    state["premises"].remove(atom)


def link(state, e):
    child, parent = e["child"], e["parent"]
    records = state["records"]
    require(child in records and parent in records, "unknown record")
    require(e["derivation"] in DERIVATIONS, "unknown derivation")
    require(bool(e["grounds"]), "no grounds")
    require((child, parent) not in state["links"], "already linked")
    require(not has_path(state["links"], parent, child), "cycle of parents")
    if e["derivation"] in RESTATEMENTS:
        require(records[child]["proposition"] == records[parent]["proposition"],
                "a restatement must carry the same proposition")
    state["links"][(child, parent)] = e["derivation"]


def admit(state, e):
    fresh(state, "rules", e["id"])
    require(bool(e["body"]), "empty body")
    require(all(p in state["records"] for p in e.get("provenance", ())),
            "unknown provenance")
    state["rules"][e["id"]] = {"body": tuple(e["body"]), "head": e["head"],
                               "provenance": tuple(e.get("provenance", ()))}


def declare(state, e):
    fresh(state, "conflicts", e["id"])
    require(len(e["members"]) > 1 and bool(e["grounds"]), "incomplete conflict")
    state["conflicts"][e["id"]] = frozenset(e["members"])


def register(state, e):
    if "training" not in e:
        require(e["id"] not in state["versions"], "identifier already used")
        state["versions"].add(e["id"])
        return
    fresh(state, "components", e["id"])
    require(all(r in state["records"] for r in e["training"]),
            "unknown training record")
    require(bool(e["contract"]) and bool(e["tests"]), "no contract or tests")
    state["components"][e["id"]] = {
        "training": tuple(e["training"]), "contract": e["contract"],
        "tests": e["tests"], "enabled": True}


def transaction(state, e):
    for step in e["steps"]:
        require(step["kind"] not in ("transaction", "forget"),
                "not allowed inside a transaction")
        TRANSITIONS[step["kind"]](state, step)


# Forgetting

def lineage(state, documents, records):
    """Everything derived from the named documents and records."""
    documents, records = set(documents), set(records)
    while True:
        more = {r for r, v in state["records"].items()
                if v["span"] and v["span"][0] in documents}
        more |= {c for c, p in state["links"] if p in records}
        docs = {state["records"][r]["span"][0] for r in more
                if state["records"][r]["span"] and
                any((r, p) in state["links"] for p in records)}
        if more <= records and docs <= documents:
            return documents, records
        records |= more
        documents |= docs


def forget(state, e):
    require(e["principal"] == OPERATOR, "no authority")
    documents, records = lineage(state, e.get("documents", ()),
                                 e.get("records", ()))
    require(documents <= set(state["documents"]) and
            records <= set(state["records"]), "unknown object")
    lost = {state["records"][r]["proposition"] for r in records}
    for r in records:
        del state["records"][r]
    for d in documents:
        del state["documents"][d]
    lost -= {v["proposition"] for v in state["records"].values()}
    lost |= {opposite(p) for p in lost} - \
        {v["proposition"] for v in state["records"].values()}
    state["links"] = {k: v for k, v in state["links"].items()
                      if not records & set(k)}
    rules = {n for n, r in state["rules"].items()
             if records & set(r["provenance"]) or
             lost & {r["head"], *r["body"]}}
    conflicts = {n for n, m in state["conflicts"].items() if lost & m}
    for name in rules:
        del state["rules"][name]
    for name in conflicts:
        del state["conflicts"][name]
    for component in state["components"].values():
        if records & set(component["training"]):
            component["enabled"] = False
    for table, names in (("documents", documents), ("records", records),
                         ("rules", rules), ("conflicts", conflicts)):
        state["removed"] |= {(table, n) for n in names}
    state["premises"] = {a for a in state["premises"] if known(state, a)}
    state["log"] = [redact(state["removed"], lost, old) for old in state["log"]]


def redact(removed, lost, event):
    """Return the event, or a marker if it names anything removed."""
    def touches(x):
        if isinstance(x, dict):
            names = {"ingest": "documents", "admit": "rules",
                     "declare": "conflicts"}.get(x.get("kind"))
            if names and (names, x.get("id")) in removed:
                return True
            if "speaker" in x and ("records", x.get("id")) in removed:
                return True
            if any(("records", x.get(k)) in removed
                   for k in ("child", "parent")):
                return True
            if any(("records", t) in removed for t in x.get("training", ())):
                return True
            return any(touches(v) for v in x.values())
        if isinstance(x, (tuple, list, set, frozenset)):
            if any(x == p for p in lost):
                return True
            if len(x) > 1 and isinstance(x, tuple):
                if x[0] == "record" and ("records", x[1]) in removed:
                    return True
                if x[0] == "depends" and \
                        {("records", r) for r in x[1:]} & removed:
                    return True
            return any(touches(v) for v in x)
        return False

    if event["kind"] == "transaction":
        return {**event, "steps": [redact(removed, lost, step)
                                   for step in event["steps"]]}
    if event["kind"] == "forget" or not touches(event):
        return event
    return {"kind": "marker", "was": event["kind"]}


def marker(state, e):
    """A redacted event changes nothing on replay."""


TRANSITIONS = {f.__name__: f for f in (
    ingest, read, enter, activate, withdraw, link, admit, declare, register,
    transaction, forget, marker)}


def apply(state, event):
    """Return the next state. A rejected event leaves the state unchanged."""
    result = copy.deepcopy(state)
    try:
        require(event["kind"] in TRANSITIONS, "unknown transition")
        TRANSITIONS[event["kind"]](result, event)
    except Rejected as error:
        state["rejected"].append((event.get("kind"), str(error)))
        return state
    result["log"].append(forget_record(event) if event["kind"] == "forget"
                         else copy.deepcopy(event))
    return result


def forget_record(event):
    return {"kind": "forget", "principal": event["principal"],
            "documents": tuple(event.get("documents", ())),
            "records": tuple(event.get("records", ()))}


def replay(log):
    """Rebuild a state. After forgetting the result is a redacted replay."""
    state = new_state()
    for event in log:
        if event["kind"] != "forget":
            state = apply(state, event)
        else:
            state["log"].append(event)
    return state


def is_redacted(log):
    return any(e["kind"] == "marker" or
               (e["kind"] == "transaction" and is_redacted(e["steps"]))
               for e in log)


# Derived state

def templates(state):
    """Stratified rules (positive, negated, head) and the level of each atom."""
    records, links = state["records"], state["links"]
    voices = speakers(state)
    rules, level = [], {}

    def place(atom, n):
        level[atom] = n
        return atom

    for r, v in records.items():
        a, own = v["proposition"], v["speaker"]
        mine = frozenset(place(("depends", c, p), 0)
                         for (c, p), d in links.items()
                         if c == r and d in RESTATEMENTS)
        rules.append((frozenset(), mine, place(("origin", r, own), 1)))
        for s in voices:
            body = frozenset({place(("record", r), 0),
                              place(("version", v["producer"]), 0),
                              place(("origin", r, s), 1)})
            said = place(("said", s, a), 2)
            rules.append((body, frozenset(), said))
            rules.append((frozenset({said, place(("standing", s, a), 0)}),
                          frozenset(), place(a, 3)))
    for (c, p), derivation in links.items():
        place(("depends", c, p), 0)
        if derivation in RESTATEMENTS:
            for s in voices:
                rules.append((frozenset({("depends", c, p),
                                         place(("origin", p, s), 1)}),
                              frozenset(), place(("origin", c, s), 1)))
    for name, rule in state["rules"].items():
        body = {place(p, 3) for p in rule["body"]}
        body.add(place(("rule", name), 0))
        rules.append((frozenset(body), frozenset(), place(rule["head"], 3)))
    for atom in state["premises"]:
        level.setdefault(atom, 0)
    return rules, level


def accepted(state, premises=None):
    rules, level = templates(state)
    premises = state["premises"] if premises is None else premises
    for atom in premises:
        level.setdefault(atom, 0)
    return default_closure(premises, rules, level)


def conflicts(state):
    found = set(state["conflicts"].values())
    for _, _, head in templates(state)[0]:
        if len(head) == 3 and isinstance(head[1], tuple) and head[2]:
            found.add(frozenset({head, opposite(head)}))
    return found


def resolutions(state, fixed=frozenset()):
    """Minimal sets of premises to withdraw. Exponential; for small states."""
    free = sorted(state["premises"] - fixed, key=repr)
    against, found = conflicts(state), []
    for size in range(len(free) + 1):
        for d in map(frozenset, combinations(free, size)):
            if any(f <= d for f in found):
                continue
            now = accepted(state, state["premises"] - d)
            if not any(c <= now for c in against):
                found.append(d)
    return found


def status(state, p, fixed=frozenset()):
    seen = set()
    for d in resolutions(state, fixed):
        now = accepted(state, state["premises"] - d)
        seen.add("entailed" if p in now else
                 "refuted" if opposite(p) in now else "undetermined")
    if not seen:
        return "inconsistent rules"
    return seen.pop() if len(seen) == 1 else "disputed"


def well_formed(state):
    records = state["records"]
    spans = all(v["span"] is None or v["span"][0] in state["documents"]
                for v in records.values())
    parents = all(c in records and p in records and
                  not has_path(state["links"], p, c)
                  for c, p in state["links"])
    training = all(not c["enabled"] or set(c["training"]) <= set(records)
                   for c in state["components"].values())
    premises = all(known(state, a) for a in state["premises"])
    rules, level = templates(state)
    stratified = all(all(level[b] <= level[h] for b in pos) and
                     all(level[n] < level[h] for n in neg)
                     for pos, neg, h in rules)
    return spans and parents and training and premises and stratified
