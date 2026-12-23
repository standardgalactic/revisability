"""How many sentence forms must a reader see before it reads new ones?

    python3 study.py                 3 seeds at each number of forms
    python3 study.py --seeds 1       a shorter first pass
    python3 study.py --summary       print the table from saved runs

Each run trains a fresh reader on N report forms of each domain, drawn from
wording.POOL, and scores it on report sentences only. A finished run is saved
under runs/study and not repeated.
"""
import argparse
import json
import random
import time
from pathlib import Path

import persist
import wording
import world
from reading import FORMS, fields_from_tags, perfect_reader, pipeline, sample

COUNTS = (2, 4, 8, 16, 25)
GROUPS = {"pool": wording.POOL, "rearranged": wording.REARRANGED,
          "unseen": wording.UNSEEN}
DOMAINS = ("order", "persist")
MODULES = {"order": world, "persist": persist}


def names(group, domain):
    return [f"{group}-{i}" for i in range(len(GROUPS[group][domain]))]


def register():
    """Let the world generators render reports in these forms."""
    for group, forms in GROUPS.items():
        for domain in DOMAINS:
            MODULES[domain].TEMPLATES.update(
                zip(names(group, domain), forms[domain]))


register()


def earlier_slot_first(domain, form):
    a, b = ("{x}", "{y}") if domain == "order" else ("{o}", "{r}")
    return form.index(a) < form.index(b)


def chosen(domain, count, seed):
    """The pool forms one run trains on. A larger run contains the smaller
    ones, and the two argument orders take turns, so two forms are never both
    the same way round."""
    rng = random.Random(f"forms {domain} {seed}")
    sides = [[], []]
    for name, form in zip(names("pool", domain), wording.POOL[domain]):
        sides[earlier_slot_first(domain, form)].append(name)
    for side in sides:
        rng.shuffle(side)
    if rng.random() < 0.5:
        sides.reverse()
    mixed = []
    while any(sides):
        mixed += [side.pop() for side in sides if side]
    return mixed[:count]


def table(domain, forms):
    """Forms in the shape reading.py uses."""
    out = []
    for name in forms:
        body = MODULES[domain].TEMPLATES[name]
        for old, new in (("{x}", "{first}"), ("{y}", "{second}"),
                         ("{o}", "{first}"), ("{r}", "{second}"),
                         ("{t}", "{time}")):
            body = body.replace(old, new)
        out.append((domain, "report", name, "Report {number}: " + body))
        if domain == "order":
            out.append((domain, "copy", name,
                        "A copy of report {number}: " + body))
    return out


OTHERS = [f for f in FORMS if f[1] in ("withdraw", "question")]


def training_table(count, seed):
    return [row for d in DOMAINS
            for row in table(d, chosen(d, count, seed))] + OTHERS


def all_forms(domain):
    return [n for group in GROUPS for n in names(group, domain)]


def score(read_lines, domain, forms, count=2000):
    """Exact-record accuracy on fresh report sentences in the given forms."""
    rng = random.Random(f"study test {domain} {forms}")
    rows = table(domain, forms)
    items = [sample(rng, table=rows, kinds=("report",)) for _ in range(count)]
    got = read_lines([line for line, _, _ in items])
    return sum(kind == "report" and fields == fields_from_tags(line, tags)
               for (line, tags, _), (kind, fields) in zip(items, got)) / count


def evaluate(read_lines, trained, histories=40):
    """Score the trained forms and both held-out groups, per domain."""
    results = {}
    seeds = range(5000, 5000 + histories)
    for domain in DOMAINS:
        sets = {"trained": trained[domain],
                "rearranged": names("rearranged", domain),
                "unseen": names("unseen", domain)}
        for group, forms in sets.items():
            results[f"{domain} {group}"] = {
                "sentences": score(read_lines, domain, forms),
                "answers": pipeline(domain, read_lines, seeds,
                                    templates=tuple(forms))}
    return results


def exact_reader(lines):
    """The ceiling: knows every form."""
    rows = [row for d in DOMAINS for row in table(d, all_forms(d))] + OTHERS
    return perfect_reader(lines, rows)


def run(count, seed, a):
    import torch
    from reader import Reader, read, train

    torch.manual_seed(seed)
    model = Reader(a.hidden).to(a.device)
    start = time.time()
    train(model, random.Random(f"train {count} {seed}"), a.steps, a.batch,
          a.device, training_table(count, seed), quiet=True)
    seconds = time.time() - start
    model.eval()

    def plain(lines):
        return [(k, f) for k, f, _ in read(model, lines, a.device)]

    trained = {d: chosen(d, count, seed) for d in DOMAINS}
    return {"forms": count, "seed": seed, "steps": a.steps,
            "batch": a.batch, "hidden": a.hidden, "device": a.device,
            "training_seconds": round(seconds, 1),
            "trained_on": {d: [MODULES[d].TEMPLATES[n] for n in trained[d]]
                           for d in DOMAINS},
            "results": evaluate(plain, trained)}


def summary(runs):
    """Mean over seeds, with the range, for sentences and for answers."""
    out = []
    for measure in ("sentences", "answers"):
        out.append(f"\n{measure}, percent correct: mean (lowest-highest)")
        keys = [f"{d} {g}" for d in DOMAINS
                for g in ("trained", "rearranged", "unseen")]
        out.append("forms seeds " + "".join(f"{k:>22}" for k in keys))
        for count in sorted({r["forms"] for r in runs}):
            group = [r for r in runs if r["forms"] == count]
            cells = []
            for key in keys:
                v = [100 * r["results"][key][measure] for r in group]
                cells.append(f"{sum(v) / len(v):.0f} ({min(v):.0f}-"
                             f"{max(v):.0f})")
            out.append(f"{count:5d} {len(group):5d} "
                       + "".join(f"{c:>22}" for c in cells))
    return "\n".join(out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts", type=int, nargs="+", default=COUNTS)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default="runs/study")
    p.add_argument("--summary", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        if a.device is None:
            import torch
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        todo = [(n, s) for s in range(a.seeds) for n in a.counts]
        for i, (count, seed) in enumerate(todo, 1):
            path = out / f"n{count}-s{seed}-t{a.steps}-h{a.hidden}.json"
            if path.exists():
                continue
            print(f"run {i} of {len(todo)}: {count} forms, seed {seed}",
                  flush=True)
            result = run(count, seed, a)
            path.write_text(json.dumps(result, indent=2) + "\n")
    runs = [json.loads(f.read_text()) for f in sorted(out.glob("n*.json"))]
    if not runs:
        print("no saved runs")
        return
    text = summary(runs)
    print(text)
    (out / "summary.txt").write_text(text + "\n")
    (out / "all.json").write_text(json.dumps(runs, indent=1) + "\n")


if __name__ == "__main__":
    main()
