"""Pick one layout and size on development data only. Save the exact ranks."""

import json
import statistics

from . import FILE, Chippytea, unpack
from .corpus import CACHE, HERE, python_text, samples, sha
from .train import PATTERNS, serialize


def main():
    data = samples(python_text(), "dev")
    rows = []
    for name in PATTERNS:
        path = CACHE / (name + ".ct")
        for size in (16384, 24576, 32768, 40960, 49152):
            t = Chippytea(path, size)
            counts = {}
            for domain, texts in data.items():
                ids = [t.encode(s) for s in texts]
                if [t.decode(x) for x in ids] != texts:
                    raise ValueError("failed round trip")
                counts[domain] = sum(map(len, ids))
            rows.append(
                {
                    "layout": name,
                    "vocab": size,
                    "counts": counts,
                    "hash_full": sha(path.read_bytes()),
                }
            )
    for row in rows:
        row["relative"] = statistics.mean(
            row["counts"][d] / rows[0]["counts"][d] for d in data
        )
    # Within 2% of the best mean normalised token count, minimise tied table size.
    limit = 1.02 * min(r["relative"] for r in rows)
    win = min(
        (r for r in rows if r["relative"] <= limit),
        key=lambda r: (r["vocab"], r["relative"]),
    )
    pattern, pieces = unpack((CACHE / (win["layout"] + ".ct")).read_bytes())
    model = serialize(pieces[: win["vocab"] - 3], pattern)
    result = (
        json.dumps({"winner": win, "sha256": sha(model), "grid": rows}, indent=2) + "\n"
    )
    if FILE.exists() and FILE.read_bytes() != model:
        raise ValueError("refusing to replace different tokenizer")
    FILE.write_bytes(model)
    (HERE / "development.json").write_text(result)
    for row in rows:
        print(
            row["layout"],
            row["vocab"],
            round(row["relative"], 4),
            *row["counts"].values(),
        )
    print(win, len(model), sha(model))


if __name__ == "__main__":
    main()
