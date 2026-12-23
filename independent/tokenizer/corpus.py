"""Public pilot only. Hash inputs before use. No model, project corpus or benchmark inputs."""

import hashlib
import json
import random
import re
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path.home() / "Library/Caches/chippytea-tokenizer"
BOOKS = {
    "train": [1342, 2701, 1661, 1400, 98, 2600, 76, 17489, 2000, 23950],
    "dev": [11, 17519, 24294],
    "test": [84, 345, 22367, 24264],
}
SOURCES = {
    f"{i}.txt": f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"
    for group in BOOKS.values()
    for i in group
}
SOURCES["python.tar.xz"] = (
    "https://www.python.org/ftp/python/3.13.9/Python-3.13.9.tar.xz"
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def source(name):
    pin = json.loads((HERE / "sources.json").read_text())[name]
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCES[name], timeout=90) as f:
            raw = f.read()
        if sha(raw) != pin:
            raise ValueError(f"Source changed: {name}")
        path.write_bytes(raw)
    if sha(path.read_bytes()) != pin:
        raise ValueError(f"Cache changed: {name}")
    return path


def book(i):
    s = source(f"{i}.txt").read_text(encoding="utf-8-sig")
    return re.split(
        r"(?m)^\*\*\* (?:START|END) OF THE PROJECT GUTENBERG EBOOK .*?\*\*\*", s
    )[1].strip()


def python_text():
    groups = {split: {"docs": [], "code": []} for split in BOOKS}
    with tarfile.open(source("python.tar.xz"), "r|xz") as arc:
        for member in arc:
            if not member.isfile() or member.size > 250000:
                continue
            name = member.name.split("/", 1)[-1]
            if name.startswith("Doc/") and name.endswith(".rst"):
                key = "docs"
            elif (
                name.startswith("Lib/")
                and name.endswith(".py")
                and not re.search(
                    r"(^|/)(test|tests|ensurepip|idlelib|turtledemo)/", name
                )
            ):
                key = "code"
            else:
                continue
            # Partition by filename. Never run or extract the archive.
            bucket = int(sha(name.encode()), 16) % 20
            split = "test" if bucket < 2 else "dev" if bucket < 4 else "train"
            groups[split][key].append(arc.extractfile(member).read().decode("utf-8"))
    return groups


def structured(split):
    rng = random.Random({"train": 110, "dev": 111, "test": 112}[split])
    for _ in range(12000 if split == "train" else 2400):
        a, b, c = (rng.randrange(10 ** rng.randint(1, 7)) for _ in range(3))
        if split == "train":
            yield (
                json.dumps({"total": a, "offset": b, "active": c % 2 == 0})
                + f"\n({a} - {b}) + {c} = {a - b + c}\n"
            )
        elif split == "dev":
            yield f'{{"key":{c},"diff":{a - b}}}\n{a} − {b} = {a - b}\n'
        else:
            yield f'{{"amount":{a}.{b % 100:02d},"id":"UK-{c:08d}"}}\n£{a} × {b} = £{a * b}\n'


def blocks(text, size=4096):
    return [text[i : i + size] for i in range(0, len(text), size)]


def train(groups):
    for i in BOOKS["train"]:
        yield from blocks(book(i))
    for docs in groups["train"].values():
        for s in docs:
            yield from blocks(s)
    yield from structured("train")


def samples(groups, split):
    assert split in ("dev", "test")
    books = BOOKS[split]
    texts = {k: "\n".join(v) for k, v in groups[split].items()}
    texts.update(
        english="\n".join(book(i) for i in books[:-2]),
        european=book(books[-2]),
        chinese=book(books[-1]),
        numeric="".join(structured(split)),
    )
    # Evenly spaced complete character slices. Same documents for every tokenizer.
    return {
        k: [s[j : j + 3072] for j in [(len(s) - 3072) * i // 23 for i in range(24)]]
        for k, s in texts.items()
    }
