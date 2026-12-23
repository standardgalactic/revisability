"""Sentences with character labels, and scoring of a reader. Standard library.

A reader turns one line of text into (kind, fields), where kind is report,
copy, withdraw or question, and fields maps some of "number", "first",
"second", "time" and "asof" to strings copied from the line. In ordering
sentences "first" is the earlier event and "second" the later one. In
persistence sentences "first" is the object and "second" the room.
"""
import random
import re

import persist
import world

KINDS = ("report", "copy", "withdraw", "question")
FIELDS = ("number", "first", "second", "time", "asof")  # tag 0 is "none"

FORMS = []  # (domain, kind, wording, pattern)
for name, body in world.TEMPLATES.items():
    body = body.replace("{x}", "{first}").replace("{y}", "{second}")
    FORMS += [("order", "report", name, "Report {number}: " + body),
              ("order", "copy", name, "A copy of report {number}: " + body)]
FORMS.append(("order", "question", None, "Was {first} before {second}?"))
for name, body in persist.TEMPLATES.items():
    body = body.replace("{o}", "{first}").replace("{r}", "{second}")
    body = body.replace("{t}", "{time}")
    FORMS.append(("persist", "report", name, "Report {number}: " + body))
FORMS += [
    (None, "withdraw", None, "Report {number} is withdrawn."),
    ("persist", "question", None, "where was the {first} at {time}?"),
    ("persist", "question", None, "Going by what was held after report "
     "{asof}, where was the {first} at {time}?")]

HELD_OUT = {"order": "fronted", "persist": "passive"}
RESERVED = set(persist.OBJECTS) | set(persist.ROOMS)


def fill(pattern, values):
    """Return the line and a tag for each character."""
    line, tags = "", []
    for i, part in enumerate(re.split(r"\{(\w+)\}", pattern)):
        text = values[part] if i % 2 else part
        line += text
        tags += [FIELDS.index(part) + 1 if i % 2 else 0] * len(text)
    return line, tags


def word(rng):
    """A made-up word, never one of the reserved real words."""
    while True:
        text = "".join(rng.choice("bcdfghjklmnprstvwz") + rng.choice("aeiouy")
                       + rng.choice(("", "", "n", "r", "l", "t", "tch", "ng"))
                       for _ in range(rng.randint(1, 3)))
        if rng.random() < 0.5:
            text = text.capitalize()
        if text not in RESERVED:
            return text


def sample(rng, held_out=False, real_words=False, table=None, kinds=KINDS):
    """One labelled sentence: (line, tags, kind). A table of forms replaces
    the default one and is used as it stands."""
    weight = dict(zip(KINDS, (5, 1, 1, 3)))
    kind = rng.choices(kinds, [weight[k] for k in kinds])[0]
    forms = [f for f in table or FORMS if f[1] == kind]
    if table is None and kind in ("report", "copy"):
        forms = [f for f in forms if (f[2] == HELD_OUT[f[0]]) == held_out]
    domain, _, _, pattern = rng.choice(forms)
    number = lambda: str(rng.randint(1, 300))
    values = {"number": number(), "asof": number(),
              "time": str(rng.randint(0, 999)),
              "first": word(rng), "second": word(rng)}
    if real_words and domain == "persist":
        values["first"] = rng.choice(persist.OBJECTS)
        values["second"] = rng.choice(persist.ROOMS)
    return (*fill(pattern, values), KINDS.index(kind))


def fields_from_tags(line, tags):
    """Read off the first run of characters carrying each tag."""
    found = {}
    for i, name in enumerate(FIELDS, 1):
        if i in tags:
            start = end = tags.index(i)
            while end < len(tags) and tags[end] == i:
                end += 1
            found[name] = line[start:end]
    return found


def perfect_reader(lines, table=None):
    """The ceiling: match each line against the known sentence forms."""
    out = []
    for line in lines:
        for _, kind, _, pattern in table or FORMS:
            regex = re.sub(r"\\\{(\w+)\\\}", r"(?P<\1>\\w+)",
                           re.escape(pattern))
            found = re.fullmatch(regex, line)
            if found:
                out.append((kind, found.groupdict()))
                break
        else:
            raise ValueError(line)
    return out


# The reader in front of the exact store

def order_answer(edges, q):
    return world.answer(edges, q.get("first"), q.get("second"))[0]


def persist_answer(evidence_then, active, q):
    asof = q.get("asof", "")
    held = evidence_then.get(asof, []) if asof else active.values()
    if not q.get("time", "").isdigit():
        return None
    return persist.locate(held, q.get("first"), int(q["time"]))


def pipeline(domain, reader, seeds, held_out=False, templates=None):
    """Fraction of queries answered correctly from the text alone."""
    right = total = 0
    for seed in seeds:
        wording = templates or ((HELD_OUT[domain],) if held_out else None)
        if domain == "order":
            settings = world.Settings()
            if wording:
                settings = settings._replace(templates=wording)
            history = world.generate(seed, settings)
            said = world.reports(history)
            lines = [world.render(step, said) for step in history]
            gold = [s[3] for s in history if s[0] == "query"]
        else:
            settings = persist.Settings()
            if wording:
                settings = settings._replace(templates=wording)
            history = persist.generate(seed, settings)
            lines = [persist.render(step) for step in history]
            gold = [s[4] for s in history if s[0] == "query"]
        active, then, said_now = {}, {}, []
        for line, (kind, f) in zip(lines, reader(lines)):
            number = f.get("number")
            if line.endswith("?"):  # scored even if taken for something else
                said_now.append(
                    None if kind != "question" else
                    order_answer(active, f) if domain == "order"
                    else persist_answer(then, active, f))
            elif kind == "withdraw":
                active.pop(number, None)
            elif "first" in f and "second" in f and number:
                if domain == "order" and kind == "report":
                    active[number] = (f["first"], f["second"])
                elif domain == "persist" and f.get("time", "").isdigit():
                    active[number] = (f["first"], f["second"], int(f["time"]))
                    then[number] = list(active.values())
        right += sum(a == b for a, b in zip(said_now, gold))
        total += len(gold)
    return right / total
