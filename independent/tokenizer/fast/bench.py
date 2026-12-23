"""Measure exactly matching streams, excluding weight training and model execution."""

import json
import platform
import statistics
from pathlib import Path
from time import perf_counter_ns

from ..lab.pair_speed import PairCodec
from ..lab.score import QWEN, FastQwen, fresh, tokenizers
from ..lab.transfer import passages
from .runtime import Tokenizer

HERE = Path(__file__).resolve().parent


def bench(texts, rounds=12):
    old = PairCodec()
    q = FastQwen()
    hf = tokenizers.Tokenizer.from_file(str(QWEN))
    gold = [old.encode(t) for t in texts]
    assert all(q.encode(t) == hf.encode(t, add_special_tokens=False).ids for t in texts)
    paths = {"previous": old.encode, "qwen": q.encode}
    for mode in range(4):
        codec = Tokenizer(mode)
        assert [codec.encode(s) for s in texts] == gold
        paths["native" + str(mode)] = codec.encode
    rows = {}
    n = sum(len(s.encode()) for s in texts)
    keys = list(paths)
    for i in range(rounds):
        for name in keys[i % len(keys) :] + keys[: i % len(keys)]:
            fn = paths[name]
            start = perf_counter_ns()
            for s in texts:
                fn(s)
            rows.setdefault(name, []).append(n * 1000 / (perf_counter_ns() - start))
    return {"bytes": n, "ids": sum(map(len, gold)), "rates": rows}


def batch(texts):
    reference = PairCodec()
    gold = [reference.encode(s) for s in texts]
    n = sum(len(s.encode()) for s in texts)
    rates = {}
    workers = [1, 4, 8, 12, 16, 20, 24, 32]
    for j in range(16):
        for w in workers[j % 8 :] + workers[: j % 8]:
            codec = Tokenizer(mode=1, workers=w)
            start = perf_counter_ns()
            rows = codec.batch(texts, True)
            elapsed = perf_counter_ns() - start
            rates.setdefault(w, []).append(n * 1000 / elapsed)
            if j == 0:
                assert [memoryview(r).cast("H").tolist() for r in rows] == gold
    return {"bytes": n, "docs": len(texts), "rates": rates}


def main():
    t = [s for _, s in passages()]
    f = [s for _, _, s in fresh()]
    report = {
        "short": bench([s[:256] for s in t + f]),
        "long": bench(t),
        "mixed": bench(f),
        "batch": batch((t + f) * 6),
        "python": platform.python_version(),
    }
    for k, v in report.items():
        if k != "python":
            print(
                k,
                {key: round(statistics.median(x), 2) for key, x in v["rates"].items()},
            )
    (HERE / "bench.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("assertions required")
    main()
