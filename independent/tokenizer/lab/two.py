"""Restrict contextual references to two IDs. A separate CPU mechanism check."""

import itertools
import json
import random

import torch
from torch import nn
from torch.nn import functional as F

from . import HERE, Codec
from .check import spans
from .probe import COLOURS
from .score import complete_prefix, fresh


class Pairs:
    vocab_size = 56320

    def __init__(self):
        self.codec = Codec(True)

    def encode(self, text):
        out = []
        for token, parts in zip((ids := self.codec.encode(text)), spans(ids)):
            if token < 55296:
                out.append(token)
            else:
                pair = 55296 + (token - 55296) % 1024
                out.extend([pair] * (len(parts) // 2))
                if len(parts) % 2:
                    out.append(parts[-1])
        return out

    def decode(self, ids):
        if any(i >= self.vocab_size for i in ids):
            raise ValueError("oversize copy")
        return self.codec.decode(ids)


def make(n, test, seed):
    rng = random.Random(seed)
    combos = [
        (i, j) for i, j in itertools.combinations(range(8), 2) if (j - i == 4) == test
    ]
    for k in range(n):
        a, b = combos[k % len(combos)]
        length = (4, 6)[(k // len(combos)) % 2]
        rest = rng.sample([i for i in range(8) if i not in (a, b)], length - 2)
        rows = [(a, b), (b, a)] + list(zip(rest, rest[1:] + rest[:1]))
        rng.shuffle(rows)

        def pair(i, j):
            return f" {COLOURS[i]} {COLOURS[j]}"

        prefix = "".join(f"{i}#{pair(*p)}\n" for i, p in enumerate(rows)) + "Find"
        for target in ((a, b), (b, a)):
            yield prefix + pair(*target), target, length


def dataset():
    encoder = Pairs()
    mapping = {0: 0}
    out = []
    for test, count, seed in [(False, 2400, 8311), (True, 1024, 8312)]:
        packed, full, labels, lengths, hits = [], [], [], [], []
        for s, label, length in make(count, test, seed):
            ids = encoder.encode(s)
            source = list(spans(ids))
            seq = [x for group in source for x in group]
            for x in seq:
                mapping.setdefault(x, len(mapping))
            # Causal local two-word windows in both arms. At a copy consume both
            # source items in one step. At a literal retain the preceding item.
            windows = [[mapping[a], mapping[b]] for a, b in zip([0] + seq, seq)]
            full.append(windows)
            packed.append(
                [windows[i - 1] for i in itertools.accumulate(map(len, source))]
            )
            labels.append(label)
            hits.append(ids[-1] >= 55296)
            lengths.append(length)

        def pad(xs):
            width = max(map(len, xs))
            return torch.tensor(
                [x + [[0, 0]] * (width - len(x)) for x in xs]
            ), torch.tensor(list(map(len, xs))) - 1

        out.append(
            (
                pad(full),
                pad(packed),
                torch.tensor(labels),
                torch.tensor(lengths),
                sum(hits),
            )
        )
    return out, len(mapping)


class Slots(nn.Module):
    def __init__(self, v, mean):
        super().__init__()
        self.emb = nn.Embedding(v, 16, padding_idx=0)
        self.pos = nn.Parameter(torch.randn(64, 32) * 0.1)
        self.qkv = nn.Linear(32, 96)
        self.head = nn.Sequential(nn.LayerNorm(16), nn.Linear(16, 8))
        self.mean = mean

    def forward(self, x, last):
        z = self.emb(x)
        if self.mean:
            z = z.mean(2, keepdim=True).expand_as(z)
        h = z.flatten(2) + self.pos[: x.shape[1]]
        q, k, v = self.qkv(h).chunk(3, -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.head((h + y)[torch.arange(len(x)), last].view(-1, 2, 16))


def main():
    torch.set_num_threads(1)
    tokenizer = Pairs()
    rows = []
    for group, key, s in fresh():
        ids = tokenizer.encode(s)
        assert tokenizer.decode(ids) == s
        rows.append(
            {
                "group": group,
                "file": key,
                "ids": len(ids),
                "prefix": complete_prefix(s, ids, tokenizer.decode),
            }
        )
    (train, test), v = dataset()
    result = {"ids": sum(r["ids"] for r in rows), "last_is_ref": test[-1], "runs": []}
    for seed in (862, 863, 864):
        plan = torch.randint(
            len(train[2]), (240, 48), generator=torch.Generator().manual_seed(seed)
        )
        for mode in ("literal", "average", "slots"):
            arm = int(mode != "literal")
            torch.manual_seed(seed)
            model = Slots(v, mode == "average")
            opt = torch.optim.AdamW(model.parameters(), lr=0.004)
            x, l = train[arm]
            for idx in plan:
                opt.zero_grad(set_to_none=True)
                pred = model(x[idx], l[idx])
                F.cross_entropy(pred.flatten(0, 1), train[2][idx].flatten()).backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            with torch.no_grad():
                ok = (model(*test[arm]).argmax(-1) == test[2]).all(1).view(-1, 2).all(1)
                result["runs"].append(
                    {
                        "mode": mode,
                        "seed": seed,
                        "four": int(ok[test[3][::2] == 4].sum()),
                        "six": int(ok[test[3][::2] == 6].sum()),
                    }
                )
    print(result)
    result["slices"] = rows
    (HERE / "two.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
