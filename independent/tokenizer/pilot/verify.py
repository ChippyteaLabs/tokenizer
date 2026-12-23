"""Recheck the published counts and the inputs. No training or model files needed."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

from .data import prepare

HERE = Path(__file__).resolve().parent
SEEDS = (3401, 3402, 3403)
ARMS = ("literal", "pairs")


def check():
    if not __debug__:
        raise RuntimeError("enable assertions")
    for line in (HERE / "frozen.sha256").read_text().splitlines():
        digest, path = line.split()
        assert hashlib.sha256((HERE / path).read_bytes()).hexdigest() == digest, path

    result = json.loads((HERE / "aggregate.json").read_text())
    data = prepare()
    seen = [set(), set()]
    for split, (rows, meta) in data.items():
        saved = result["splits"][split]
        assert all(saved[k] == v for k, v in meta.items() if not k.endswith("seconds"))
        assert len(rows) == (9600 if split == "train" else 1152)
        for left, right in zip(rows[::2], rows[1::2], strict=True):
            assert left[2] != right[2] and left[3] == right[3]
            for i in range(2):
                # Use the resolved model inputs, including the boundary, not raw IDs.
                assert left[i] != right[i]
                for row in (left, right):
                    key = tuple(row[i])
                    assert key not in seen[i], (split, ARMS[i])
                    seen[i].add(key)
        print(split, len(rows) // 2, "distinct question pairs in both representations")

    runs = {(r["seed"], r["arm"]): r for r in result["runs"]}
    assert len(runs) == len(result["runs"]) == 6
    assert len({r["initial"] for r in runs.values()}) == 3
    assert len({r["final"] for r in runs.values()}) == 6
    for seed in SEEDS:
        assert runs[seed, "literal"]["initial"] == runs[seed, "pairs"]["initial"]
        for i, arm in enumerate(ARMS):
            r = runs[seed, arm]
            assert len(r["loss_by_100"]) == 6 and all(map(math.isfinite, r["loss_by_100"]))
            assert r["parameters"] == 2943696
            width = max(data["train"][1]["lengths"][i]) + 2
            assert r["positions_processed"] == 3 * 9600 * width

    passed = True
    for split in ("facts", "wording"):
        metrics = result[split]
        meta = data[split][1]
        scores = []
        diffs = []
        for i, seed in enumerate(SEEDS):
            a, b = (runs[seed, arm][split] for arm in ARMS)
            for r in (a, b):
                assert set(r["families"]) == set(meta["families"])
                assert all(0 <= v <= 192 for v in r["families"].values())
                assert sum(r["families"].values()) == r["complete"]
                assert 0 <= r["same"] <= 576 - r["complete"]
                assert 2 * r["complete"] <= r["single"] <= 576 + r["complete"]
                assert 0 <= r["bad_stop"] <= 1152 - r["single"]
            wins, losses = metrics["wins"][i], metrics["losses"][i]
            assert 0 <= wins <= b["complete"] and 0 <= losses <= a["complete"]
            assert b["complete"] - wins == a["complete"] - losses
            diffs.append(100 * (wins - losses) / 576)
            assert math.isclose(diffs[-1], metrics["seed_pp"][i])
            scores.append(b["complete"] / 576)
        assert math.isclose(mean(scores), metrics["pairs_mean"])
        assert math.isclose(mean(diffs), metrics["mean_pp"])
        savings = 1 - meta["pairs"] / meta["literal"]
        assert math.isclose(savings, metrics["fraction_saved"])
        # The bootstrap interval is recorded at scoring time. Individual outcomes
        # are not retained, so totals cannot independently recreate that interval.
        passed &= (savings >= .05 and metrics["ci_pp"][0] > -2
                   and min(diffs) >= -5 and mean(scores) >= .75)
        print(split, "Pairs accuracy", f"{mean(scores):.3%}", "saved", f"{savings:.2%}")
    assert passed == result["pass"]
    print("Verified decision:", "advance" if passed else "hold")


if __name__ == "__main__":
    check()
