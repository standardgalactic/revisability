"""Train a small character-level reader from random weights. Needs PyTorch.

    python3 reader.py                      train and evaluate
    python3 reader.py --steps 200 --out runs/quick
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from reading import (FIELDS, KINDS, fields_from_tags, perfect_reader,
                     pipeline, sample)


def encode(lines, device):
    ids = [torch.tensor([min(ord(c), 127) for c in line]) for line in lines]
    lengths = torch.tensor([len(x) for x in ids])
    return nn.utils.rnn.pad_sequence(ids, batch_first=True).to(device), lengths


class Reader(nn.Module):
    def __init__(self, hidden=48):
        super().__init__()
        self.embed = nn.Embedding(128, 32)
        self.gru = nn.GRU(32, hidden, 2, batch_first=True, bidirectional=True)
        self.tag = nn.Linear(2 * hidden, len(FIELDS) + 1)
        self.kind = nn.Linear(2 * hidden, len(KINDS))

    def forward(self, ids, lengths):
        packed = pack_padded_sequence(self.embed(ids), lengths,
                                      batch_first=True, enforce_sorted=False)
        states, _ = pad_packed_sequence(self.gru(packed)[0], batch_first=True,
                                        total_length=ids.shape[1])
        inside = torch.arange(ids.shape[1], device=ids.device)[None, :] < \
            lengths.to(ids.device)[:, None]
        pooled = states.masked_fill(~inside[:, :, None], -1e9).amax(1)
        return self.tag(states), self.kind(pooled)


def batch(rng, size, device, table=None):
    items = [sample(rng, table=table) for _ in range(size)]
    ids, lengths = encode([line for line, _, _ in items], device)
    tags = torch.full(ids.shape, -100)
    for i, (_, t, _) in enumerate(items):
        tags[i, :len(t)] = torch.tensor(t)
    kinds = torch.tensor([k for _, _, k in items])
    return ids, lengths, tags.to(device), kinds.to(device)


@torch.no_grad()
def read(model, lines, device):
    """Return [(kind, fields, confidence)] for each line."""
    out = []
    for start in range(0, len(lines), 512):
        part = lines[start:start + 512]
        tag_logits, kind_logits = model(*encode(part, device))
        tag_p, tags = tag_logits.softmax(-1).max(-1)
        kind_p, kinds = kind_logits.softmax(-1).max(-1)
        for i, line in enumerate(part):
            n = len(line)
            sure = min(tag_p[i, :n].min().item(), kind_p[i].item())
            out.append((KINDS[kinds[i]],
                        fields_from_tags(line, tags[i, :n].tolist()), sure))
    return out


def score(model, device, count=2000, **split):
    """Exact-record accuracy, calibration and abstention on fresh sentences."""
    rng = random.Random(f"test {sorted(split.items())}")
    items = [sample(rng, **split) for _ in range(count)]
    got = read(model, [line for line, _, _ in items], device)
    right = [kind == KINDS[k] and fields == fields_from_tags(line, tags)
             for (line, tags, k), (kind, fields, _) in zip(items, got)]
    kept = [r for r, (_, _, sure) in zip(right, got) if sure >= 0.99]
    return {
        "exact": sum(right) / count,
        "brier": sum((sure - r) ** 2
                     for r, (_, _, sure) in zip(right, got)) / count,
        "answered_at_0.99": len(kept) / count,
        "exact_when_answered": sum(kept) / len(kept) if kept else None}


def evaluate(model, device, histories=40):
    results = {
        "sentences": {
            "familiar wording": score(model, device),
            "real words never trained": score(model, device, real_words=True),
            "new wording": score(model, device, held_out=True)},
        "answers": {}}

    def plain(lines):
        return [(k, f) for k, f, _ in read(model, lines, device)]

    seeds = range(5000, 5000 + histories)  # never used in development
    for domain in ("order", "persist"):
        for held_out in (False, True):
            name = f"{domain}, {'new' if held_out else 'familiar'} wording"
            results["answers"][name] = {
                "learned reader": pipeline(domain, plain, seeds, held_out),
                "perfect reader": pipeline(domain, perfect_reader, seeds,
                                           held_out)}
    return results


def train(model, rng, steps, size, device, table=None, quiet=False):
    optimiser = torch.optim.Adam(model.parameters(), lr=4e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps)
    loss_of = nn.CrossEntropyLoss()
    start = time.time()
    for step in range(1, steps + 1):
        ids, lengths, tags, kinds = batch(rng, size, device, table)
        tag_logits, kind_logits = model(ids, lengths)
        loss = loss_of(tag_logits.flatten(0, 1), tags.flatten()) + \
            loss_of(kind_logits, kinds)
        optimiser.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        if not quiet and (step % max(1, steps // 10) == 0 or step == 1):
            print(f"step {step:5d}  loss {loss.item():.4f}  "
                  f"{time.time() - start:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    out = Path(a.out or f"runs/reader-h{a.hidden}-s{a.seed}")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    rng = random.Random(f"train {a.seed}")
    model = Reader(a.hidden).to(a.device)
    size = sum(x.numel() for x in model.parameters())
    where = (torch.cuda.get_device_name() if a.device == "cuda" else "CPU")
    print(f"{size} parameters on {where}")
    start = time.time()
    train(model, rng, a.steps, a.batch, a.device)
    trained = time.time() - start

    model.eval()
    results = evaluate(model, a.device)
    results["run"] = dict(vars(a), parameters=size, device_name=where,
                          training_seconds=round(trained, 1),
                          torch=torch.__version__)
    if a.device == "cuda":
        results["run"]["peak_memory_bytes"] = torch.cuda.max_memory_allocated()
    torch.save(model.state_dict(), out / "reader.pt")
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
