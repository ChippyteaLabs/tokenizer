"""Second, matched-size pilot. Add varied texts and numeric formats, keep layout fixed."""

import json
import random
import tarfile

from .corpus import HERE, SOURCES, blocks, book, python_text, sha, source, train
from .train import PATTERNS, fit, serialize

EXTRA = (2229, 7205, 6342, 13951, 23863, 3300)
AUDIT = {"english": 120, "german": 2407, "french": 14155, "chinese": 24273}
V2 = HERE / "expanded.ct"
for i in (*EXTRA, *AUDIT.values()):
    SOURCES[f"{i}.txt"] = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"


def c_text():
    # Keep all C out of both training mixes. Use independent implementation code.
    with tarfile.open(source("python.tar.xz"), "r|xz") as arc:
        for f in arc:
            if f.isfile() and "/Objects/" in f.name and f.name.endswith(".c"):
                yield arc.extractfile(f).read().decode()


def records(test=False):
    rng = random.Random(2281 if test else 2280)
    for _ in range(8000 if test else 24000):
        a, b, c = (rng.randrange(100000) for i in range(3))
        if test:
            yield f'[{a},{b},{c}], "balance": {a - b + c}.{b % 100:02d}, "ref": "AB{c:06d}"\n'
        else:
            yield f"{a:05d} | {b}.{c % 100:02d} | {a + b} | {a * b}\n"
            yield (
                json.dumps(
                    {"qty": b, "price": c / 100, "count": a, "ok": b > c},
                    separators=(",", ":"),
                )
                + "\n"
            )


def audit_data():
    texts = {name: book(i) for name, i in AUDIT.items()}
    texts.update(c_code="\n".join(c_text()), records="".join(records(True)))
    out = {}
    for name, s in texts.items():
        if len(s) < 24 * 3072:
            raise ValueError(name)
        out[name] = [
            s[j : j + 3072] for j in [(len(s) - 3072) * i // 23 for i in range(24)]
        ]
    return out


def main():
    rows = list(train(python_text()))
    for i in EXTRA:
        rows.extend(blocks(book(i)))
    rows.extend(records())
    pattern = PATTERNS["triple"]
    model = serialize(fit(rows, pattern, 40960), pattern)
    if V2.exists() and V2.read_bytes() != model:
        raise ValueError("different build")
    V2.write_bytes(model)
    print(len(rows), sum(len(s.encode()) for s in rows), len(model), sha(model))


if __name__ == "__main__":
    main()
