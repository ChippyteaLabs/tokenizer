"""Held-out CPU screen only. All paths start with str and return lists of Python IDs."""

import json
import platform
import random
import re
import statistics
import time
import unicodedata
from collections import defaultdict

import tiktoken
import tokenizers

from .. import Chippytea
from ..bench import QWEN, complete_prefix, functions
from ..train import byte_map
from . import HERE, Codec
from .build import URL, read, sha

FILES = {
    "types.ts": URL + "microsoft/TypeScript/v5.8.3/src/compiler/types.ts",
    "reader.go": URL + "golang/go/go1.24.0/src/archive/zip/reader.go",
    "path.rs": URL + "rust-lang/rust/1.86.0/library/std/src/path.rs",
    "models.py": URL + "django/django/5.2/django/db/models/base.py",
}
BOOKS = (829, 14162, 23865, 7207)
GUIDES = ("en-us", "ja", "ru", "ko", "zh-cn")
TEST = dict(FILES)
for lang in GUIDES:
    repo = "content" if lang == "en-us" else "translated-content"
    TEST[f"functions-{lang}.md"] = (
        URL + f"mdn/{repo}/main/files/{lang}/web/javascript/guide/functions/index.md"
    )
for i in BOOKS:
    TEST[f"{i}.txt"] = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"


def fresh():
    groups = {}
    for name in TEST:
        s = read(name, TEST, "test_inputs.json").replace("\r\n", "\n")
        if name.endswith(".txt"):
            s = re.split(
                r"(?m)^\*\*\* (?:START|END) OF THE PROJECT GUTENBERG EBOOK .*?\*\*\*", s
            )[1].strip()
            group = "books"
        else:
            group = "code" if name in FILES else "guides"
        groups[name] = (group, s)
    rng = random.Random(868975)
    records = "\n".join(
        f"{rng.getrandbits(72):018x}\t{rng.randrange(10**9):09d}\t{rng.randint(-999999, 999999):+d}.{rng.randrange(100):02d}"
        for _ in range(1000)
    )
    groups["numbers"] = ("numbers", records)
    out = []
    for key, (group, s) in groups.items():
        if len(s) < 5 * 3072:
            raise ValueError(key)
        for j in range(5):
            start = j * (len(s) - 3072) // 4
            out.append((group, key, s[start : start + 3072]))
    return out


class FastQwen:
    """Ordinary text only. Verify on every passage before using this control."""

    def __init__(self):
        raw = json.loads(QWEN.read_text())
        rev = byte_map()
        ranks = {bytes(rev[c] for c in k): v for k, v in raw["model"]["vocab"].items()}
        pat = raw["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        self.backend = tiktoken.Encoding(
            name="Qwen3-ordinary", pat_str=pat, mergeable_ranks=ranks, special_tokens={}
        )
        self.vocab_size = len(ranks) + len(raw["added_tokens"])

    def encode(self, x):
        return self.backend.encode_ordinary(unicodedata.normalize("NFC", x))

    def decode(self, ids):
        return self.backend.decode(ids, errors="strict")


def main():
    for row in (HERE / "frozen.sha256").read_text().splitlines():
        pin, name = row.split()
        if sha((HERE / name).read_bytes()) != pin:
            raise ValueError(name)
    data = fresh()
    texts = [x for _, _, x in data]
    nb = sum(len(s.encode()) for s in texts)
    result = {
        "bytes": nb,
        "samples": len(texts),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "hf": tokenizers.__version__,
        "tiktoken": tiktoken.__version__,
        "qwen_sha256": sha(QWEN.read_bytes()),
        "models": {},
    }
    if (
        result["qwen_sha256"]
        != "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    ):
        raise ValueError("baseline changed")
    jobs = {}
    for name, loader in [
        ("Qwen", lambda: tokenizers.Tokenizer.from_file(str(QWEN))),
        ("QwenFast", FastQwen),
        ("Reserve", Chippytea),
        ("Static", Codec),
        ("Copy", lambda: Codec(True)),
    ]:
        start = time.perf_counter()
        model = loader()
        load = (time.perf_counter() - start) * 1e3
        enc, dec, size = functions(model)
        ids = [enc(t) for t in texts]
        if name == "QwenFast" and ids != jobs["Qwen"][2]:
            raise ValueError("accelerated Qwen mismatch")
        if [dec(s) for s in ids] != texts:
            raise ValueError(name + " lossy")
        jobs[name] = (enc, dec, ids)
        parts = []
        for (group, key, text), seq in zip(data, ids):
            parts.append(
                {
                    "group": group,
                    "file": key,
                    "bytes": len(text.encode()),
                    "ids": len(seq),
                    "prefix": complete_prefix(text, seq, dec),
                    "references": sum(i >= 55296 for i in seq) if name == "Copy" else 0,
                }
            )
        groups = {}
        for k in ("all", "code", "books", "guides", "numbers"):
            a = [r for r in parts if k == "all" or r["group"] == k]
            groups[k] = {
                "ids": sum(r["ids"] for r in a),
                "prefix": statistics.mean(r["prefix"] for r in a),
            }
        result["models"][name] = {
            "groups": groups,
            "slices": parts,
            "size": size,
            "load_ms": load,
            "table_bytes": getattr(model, "table_bytes", None),
        }
        print(name, groups, flush=True)
    # Same warmup and number of samples. Rotate the starting encoder in each round.
    for mode in ("encode", "decode"):
        samples = defaultdict(list)
        keys = list(jobs)
        for i in range(10):
            for key in keys[i % len(keys) :] + keys[: i % len(keys)]:
                enc, dec, ids = jobs[key]
                fn, args = (enc, texts) if mode == "encode" else (dec, ids)
                start = time.perf_counter_ns()
                for x in args:
                    fn(x)
                samples[key].append(nb * 1000 / (time.perf_counter_ns() - start))
        for key, rates in samples.items():
            result["models"][key][mode] = {
                "MB_s": statistics.median(rates),
                "runs": rates,
            }
            print(mode, key, round(statistics.median(rates), 2))
    (HERE / "fresh.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
