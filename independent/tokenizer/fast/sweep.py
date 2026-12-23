"""Replicate the two top paths on packed training batches, rotating timing order."""

import json
import statistics
from time import perf_counter_ns

from .bench import HERE, PairCodec, Tokenizer, fresh, passages


def run():
    texts = ([s for _, s in passages()] + [s for _, _, s in fresh()]) * 6
    oracle = PairCodec()
    ids = [oracle.encode(s) for s in texts]
    nb = sum(len(t.encode()) for t in texts)
    options = [(mode, w) for mode in (1, 3) for w in (12, 16, 20, 24, 32)]
    scores = {f"{mode}/{w}": [] for mode, w in options}
    for i in range(30):
        for mode, w in options[i % 10 :] + options[: i % 10]:
            codec = Tokenizer(mode, w)
            start = perf_counter_ns()
            rows = codec.batch(texts, True)
            scores[f"{mode}/{w}"].append(nb * 1000 / (perf_counter_ns() - start))
            if i == 0:
                assert [memoryview(x).cast("H").tolist() for x in rows] == ids
    med = {k: round(statistics.median(v), 2) for k, v in scores.items()}
    print(med)
    (HERE / "sweep.json").write_text(
        json.dumps({"median": med, "passes": scores}, indent=2) + "\n"
    )


if __name__ == "__main__":
    run()
