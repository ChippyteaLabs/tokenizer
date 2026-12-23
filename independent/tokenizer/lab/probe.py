"""Artificial prefix-reading task. Train no model on benchmark text."""

import json
import random

import torch
from torch import nn
from torch.nn import functional as F

from . import HERE, Codec
from .check import spans

COLOURS = ["red", "blue", "green", "black", "white", "brown", "silver", "gold"]
NOUNS = ["moon", "sun", "sky", "sea", "air", "fire", "hill", "tree"]
MODES = ("literal", "opaque", "mean")


def stories(n, length, test, seed):
    rng = random.Random(seed)
    for i in range(n):
        target = i % 8
        colours = rng.sample([j for j in range(8) if j != target], length - 1) + [
            target
        ]
        while True:
            nouns = rng.sample(range(8), length)
            if all(
                ((a + b) % 4 == 0) == (test and a == target)
                for a, b in zip(colours, nouns)
            ):
                break
        pairs = [f" {COLOURS[a]} {NOUNS[b]}" for a, b in zip(colours, nouns)]
        query = pairs[-1]
        rng.shuffle(pairs)
        yield (
            "".join(f"{j}#{p}\n" for j, p in enumerate(pairs)) + "Find" + query,
            target,
        )


def tensors():
    static, copy = Codec(), Codec(True)
    # Compact the tiny task vocabulary only. Allocate the same rows to every arm.
    mapping = {0: 0}
    datasets = {}
    for name, length, n, seed in [
        ("train", 4, 4096, 3107),
        ("novel", 4, 1024, 3108),
        ("long", 6, 1024, 3109),
    ]:
        sequences = {m: [] for m in MODES}
        labels = []
        refs = 0
        for text, target in stories(n, length, name != "train", seed):
            plain = static.encode(text)
            packed = copy.encode(text)
            parts = list(spans(packed))
            assert [i for s in parts for i in s] == plain
            refs += int(packed[-1] >= 55296)
            sequences["literal"].append([[x] for x in plain])
            sequences["opaque"].append([[x] for x in packed])
            sequences["mean"].append(parts)
            labels.append(target)
            for x in plain + packed:
                mapping.setdefault(x, len(mapping))
        ds = {}
        for mode, seqs in sequences.items():
            width = max(map(len, seqs))
            depth = max(len(x) for seq in seqs for x in seq)
            data = torch.tensor(
                [
                    [[mapping[i] for i in x] + [0] * (depth - len(x)) for x in seq]
                    + [[0] * depth] * (width - len(seq))
                    for seq in seqs
                ]
            )
            ds[mode] = (
                data,
                torch.tensor(list(map(len, seqs))) - 1,
                torch.tensor(labels),
            )
        datasets[name] = (ds, refs)
    return datasets, len(mapping)


class Reader(nn.Module):
    def __init__(self, v):
        super().__init__()
        d = 32
        self.emb = nn.Embedding(v, d, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(64, d) * 0.1)
        self.qkv = nn.Linear(d, d * 3)
        self.head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 8)
        )

    def forward(self, x, last):
        h = self.emb(x).sum(2) / x.ne(0).sum(-1, keepdim=True).clamp(min=1)
        h = h + self.pos[: h.shape[1]]
        q, k, v = self.qkv(h).chunk(3, -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.head((h + y)[torch.arange(len(x)), last])


def main():
    torch.set_num_threads(1)
    ds, v = tensors()
    result = {"last_is_ref": {k: b for k, (_, b) in ds.items()}, "rows": v, "runs": []}
    for seed in (123, 456, 789):
        plan = torch.randint(
            4096, (240, 48), generator=torch.Generator().manual_seed(seed)
        )
        for mode in MODES:
            torch.manual_seed(seed)
            m = Reader(v)
            opt = torch.optim.AdamW(m.parameters(), lr=0.004)
            x, l, y = ds["train"][0][mode]
            for idx in plan:
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(m(x[idx], l[idx]), y[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
                opt.step()
            with torch.no_grad():
                row = {"mode": mode, "seed": seed}
                for key, (arms, _) in ds.items():
                    x, l, y = arms[mode]
                    row[key] = int((m(x, l).argmax(-1) == y).sum())
                result["runs"].append(row)
    print(result)
    (HERE / "probe.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
