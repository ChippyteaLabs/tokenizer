"""One matched research run. Only aggregate metrics and hashes leave RAM."""

import hashlib
import io
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import END, FAMILIES, prepare
from .model import Decoder, generate, pack, teach

HERE = Path(__file__).resolve().parent
SEEDS = (3401, 3402, 3403)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def sync():
    if DEVICE == "mps":
        torch.mps.synchronize()


def fingerprint(model):
    return hashlib.sha256(
        b"".join(p.detach().cpu().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def evaluate(model, rows, tensors):
    start = time.perf_counter()
    x, end, y = tensors
    pred = torch.cat(
        [
            generate(model, x[i : i + 64], end[i : i + 64]).cpu()
            for i in range(0, len(x), 64)
        ]
    )
    ok = (pred == y.cpu()).all(dim=1)
    complete = ok.view(-1, 2).all(1)
    per_family = {
        name: int(complete[[r[3] == name for r in rows[::2]]].sum())
        for name in FAMILIES
    }
    return {
        "seconds": time.perf_counter() - start,
        "single": int(ok.sum()),
        "complete": int(complete.sum()),
        "families": per_family,
        "bad_stop": int(((pred[:, 2] != END) | (pred[:, :2] == END).any(1)).sum()),
        "same": int((pred[::2] == pred[1::2]).all(1).sum()),
    }, complete.numpy().astype(int)


def run(seed, arm, data, plan, start_hash):
    torch.manual_seed(seed)
    m = Decoder()
    digest = fingerprint(m)
    assert start_hash is None or digest == start_hash
    stat = {
        "seed": seed,
        "arm": ["literal", "pairs"][arm],
        "initial": digest,
        "parameters": sum(p.numel() for p in m.parameters()),
    }
    start = time.perf_counter()
    m.to(DEVICE)
    packed = {k: tuple(x.to(DEVICE) for x in pack(v[0], arm)) for k, v in data.items()}
    x, end, y = packed["train"]
    inputs, pos = teach(x, end, y)
    opt = torch.optim.AdamW(m.parameters(), lr=0.003, weight_decay=0.01, foreach=False)
    sync()
    stat["tensor_setup_s"] = time.perf_counter() - start
    stat["positions_processed"] = inputs.shape[1] * len(inputs) * 3
    start = time.perf_counter()
    losses = []
    for step, idx in enumerate(plan, 1):
        lr = (
            0.003
            * min(step / 30, 1)
            * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * step / 600)))
        )
        opt.param_groups[0]["lr"] = lr
        opt.zero_grad(set_to_none=True)
        logits = m(inputs[idx], pos[idx])
        loss = F.cross_entropy(logits.flatten(0, 1), y[idx].flatten())
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, foreach=False)
        loss_value = float(loss.detach().item())
        if not math.isfinite(loss_value) or not math.isfinite(norm.item()):
            raise ValueError("nonfinite")
        opt.step()
        losses.append(loss_value)
        if step % 100 == 0:
            print(
                seed,
                stat["arm"],
                step,
                round(sum(losses[-100:]) / 100, 4),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    sync()
    stat["train_s"] = time.perf_counter() - start
    stat["loss_by_100"] = [
        sum(losses[i : i + 100]) / 100 for i in range(0, len(losses), 100)
    ]
    stat["final"] = fingerprint(m)
    if not all(torch.isfinite(x.detach().cpu()).all() for x in m.parameters()):
        raise ValueError("nonfinite model")
    buf = io.BytesIO()
    torch.save({k: v.cpu() for k, v in m.state_dict().items()}, buf)
    buf.seek(0)
    reload = Decoder()
    reload.load_state_dict(torch.load(buf, weights_only=True))
    assert fingerprint(reload) == stat["final"]
    buf.close()
    model = reload.to(DEVICE).eval()
    scores = {}
    for key in ("facts", "wording"):
        stat[key], scores[key] = evaluate(model, data[key][0], packed[key])
    print(seed, stat["arm"], [(k, stat[k]["complete"]) for k in scores], flush=True)
    return stat, scores


def compare(scores, split):
    diff = np.stack([scores[s, 1][split] - scores[s, 0][split] for s in SEEDS])
    values = diff.mean(axis=0).reshape(3, 192)
    rng = np.random.default_rng(2366)
    draws = (
        sum(v[rng.integers(192, size=(10000, 192))].mean(axis=1) for v in values) / 3
    )
    return {
        "wins": [int((v > 0).sum()) for v in diff],
        "losses": [int((v < 0).sum()) for v in diff],
        "seed_pp": (100 * diff.mean(axis=1)).tolist(),
        "mean_pp": 100 * float(values.mean()),
        "ci_pp": (100 * np.quantile(draws, [0.025, 0.975])).tolist(),
        "pairs_mean": float(np.mean([scores[s, 1][split].mean() for s in SEEDS])),
    }


def main():
    if not __debug__:
        raise ValueError("enable assertions")
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        digest, filename = line.split()
        if hashlib.sha256((HERE / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(filename)
    torch.set_num_threads(6)
    path = HERE / "aggregate.json"
    if path.exists():
        raise FileExistsError("preserve aggregate before replay")
    start = time.perf_counter()
    data = prepare()
    for key, pin in zip(data, ("5fdf5ee8", "9280b89e", "638ac4c8")):
        assert data[key][1]["sha256"].startswith(pin)
    results = {
        "prep_s": time.perf_counter() - start,
        "torch": str(torch.__version__),
        "device": DEVICE,
        "splits": {k: v[1] for k, v in data.items()},
        "runs": [],
    }
    scores = {}
    for i, seed in enumerate(SEEDS):
        rng = torch.Generator().manual_seed(9000 + seed)
        plan = (
            torch.cat([torch.randperm(9600, generator=rng) for _ in range(3)])
            .view(600, 48)
            .to(DEVICE)
        )
        initial = None
        for arm in (i % 2, 1 - i % 2):
            stat, scores[seed, arm] = run(seed, arm, data, plan, initial)
            initial = stat["initial"]
            results["runs"].append(stat)
    passed = True
    for split in ("facts", "wording"):
        result = compare(scores, split)
        meta = data[split][1]
        result["fraction_saved"] = 1 - meta["pairs"] / meta["literal"]
        results[split] = result
        passed &= (
            result["fraction_saved"] >= 0.05
            and result["ci_pp"][0] > -2
            and min(result["seed_pp"]) >= -5
            and result["pairs_mean"] >= 0.75
        )
    results["pass"] = passed
    results["wall_s"] = time.perf_counter() - start
    with path.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print("complete", passed, results["facts"], results["wording"])


if __name__ == "__main__":
    main()
