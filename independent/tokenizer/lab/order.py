"""Two-word counterfactuals with the same prefix. No pretrained parameters."""

import itertools
import json
import random

import torch
from torch import nn
from torch.nn import functional as F

from . import HERE, Codec
from .check import spans
from .probe import COLOURS, Reader

MODES = ("literal", "opaque", "mean", "ordered")


def examples(n, test, seed):
    rng = random.Random(seed)
    combos = [
        (i, j)
        for i, j in itertools.combinations(range(8), 2)
        if (j - i in (1, 7)) == test
    ]
    for k in range(n):
        a, b = combos[k % len(combos)]
        length = (4, 6)[(k // len(combos)) % 2]
        rest = rng.sample([i for i in range(8) if i not in (a, b)], length - 2)
        rows = [(a, b), (b, a)] + list(zip(rest, rest[1:] + rest[:1]))
        rng.shuffle(rows)

        def words(i, j):
            return f" {COLOURS[i]} {COLOURS[j]}"

        prefix = "".join(f"{j}#{words(*p)}\n" for j, p in enumerate(rows)) + "Find"
        for query in ((a, b), (b, a)):
            yield prefix + words(*query), query, length


def data():
    plain, copy = Codec(), Codec(True)
    mapping = {0: 0}
    out = {}
    for test, count, seed in [(False, 2400, 5218), (True, 1024, 5219)]:
        seqs = {mode: [] for mode in MODES}
        labels, lengths, hits = [], [], []
        for text, y, length in examples(count, test, seed):
            base = plain.encode(text)
            packed = copy.encode(text)
            parts = list(spans(packed))
            assert [i for x in parts for i in x] == base
            seqs["literal"].append([[i] for i in base])
            seqs["opaque"].append([[i] for i in packed])
            seqs["mean"].append(parts)
            seqs["ordered"].append(parts)
            for i in base + packed:
                mapping.setdefault(i, len(mapping))
            labels.append(y)
            lengths.append(length)
            hits.append(int(packed[-1] >= 55296))
        arms = {}
        for mode, seq in seqs.items():
            width = max(map(len, seq))
            depth = max(len(p) for row in seq for p in row)
            x = torch.tensor(
                [
                    [[mapping[i] for i in p] + [0] * (depth - len(p)) for p in row]
                    + [[0] * depth] * (width - len(row))
                    for row in seq
                ]
            )
            arms[mode] = (x, torch.tensor(list(map(len, seq))) - 1)
        out[test] = (
            arms,
            torch.tensor(labels),
            torch.tensor(lengths),
            torch.tensor(hits),
        )
    return out, len(mapping)


class OrderReader(Reader):
    def __init__(self, v, ordered):
        super().__init__(v)
        self.head[-1] = nn.Linear(64, 16)
        self.ordered = ordered

    def forward(self, x, last):
        parts = self.emb(x)
        if self.ordered:
            # The test uses two-word copies. Rotate alternating slots for longer spans.
            parts = torch.stack(
                [h.roll(16 * (i % 2), -1) for i, h in enumerate(parts.unbind(2))], 2
            )
        h = parts.sum(2) / x.ne(0).sum(-1, keepdim=True).clamp(min=1)
        h = h + self.pos[: h.shape[1]]
        q, k, v = self.qkv(h).chunk(3, -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.head((h + y)[torch.arange(len(x)), last]).reshape(-1, 2, 8)


def main():
    torch.set_num_threads(1)
    ds, v = data()
    train, labels, _, _ = ds[False]
    test, targets, lengths, hits = ds[True]
    stats = {
        "n": len(targets),
        "both_compressed": int(hits.view(-1, 2).all(1).sum()),
        "runs": [],
    }
    for seed in (1221, 1222, 1223):
        plan = torch.randint(
            len(labels), (240, 48), generator=torch.Generator().manual_seed(seed)
        )
        for mode in MODES:
            torch.manual_seed(seed)
            model = OrderReader(v, mode == "ordered")
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            x, last = train[mode]
            for idx in plan:
                opt.zero_grad(set_to_none=True)
                pred = model(x[idx], last[idx])
                F.cross_entropy(pred.flatten(0, 1), labels[idx].flatten()).backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            with torch.no_grad():
                ok = (model(*test[mode]).argmax(-1) == targets).all(1)
                pairs = ok.view(-1, 2).all(1)
                stats["runs"].append(
                    {
                        "seed": seed,
                        "mode": mode,
                        "single": int(ok.sum()),
                        "four": int(pairs[lengths[::2] == 4].sum()),
                        "six": int(pairs[lengths[::2] == 6].sum()),
                    }
                )
    (HERE / "order.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
