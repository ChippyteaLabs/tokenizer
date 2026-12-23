"""Compare source text on the same projected Chippytea geometry. No model needed."""

import hashlib
import json
import os
import platform
import statistics
import time

import tiktoken
import tokenizers

from . import FILE, Chippytea
from .corpus import CACHE, HERE, python_text, samples, sha

# Hypothetical grown V4, full BF16 KV and 256-position allocation increments.
KV_BYTES = 24 * 2 * 1 * 128 * 2
CAP = 7 * 1024**2 // (KV_BYTES * 256) * 256
RESERVE = 96
LIMIT = CAP - RESERVE
SMOL = CACHE / "smollm2.json"
QWEN = CACHE / "qwen3.json"


def encoders():
    yield "Chippytea", FILE, lambda: Chippytea(FILE)
    for key, path in (("SmolLM2", SMOL), ("Qwen", QWEN)):
        yield key, path, lambda path=path: tokenizers.Tokenizer.from_file(str(path))
    url = "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    os.environ["TIKTOKEN_CACHE_DIR"] = str(CACHE)
    path = CACHE / hashlib.sha1(url.encode()).hexdigest()
    downloaded = CACHE / "cl100k_base.tiktoken"
    if not path.exists() and downloaded.is_file():
        path.write_bytes(downloaded.read_bytes())
    yield "cl100k", path, lambda: tiktoken.get_encoding("cl100k_base")


def functions(t):
    if isinstance(t, tokenizers.Tokenizer):
        return (
            lambda s: t.encode(s, add_special_tokens=False).ids,
            lambda ids: t.decode(ids, skip_special_tokens=False),
            t.get_vocab_size(),
        )
    if isinstance(t, tiktoken.Encoding):
        return t.encode_ordinary, lambda ids: t.decode(ids, errors="strict"), t.n_vocab
    return t.encode, t.decode, t.vocab_size


def complete_prefix(text, ids, decode):
    for n in range(min(LIMIT, len(ids)), -1, -1):
        try:
            prefix = decode(ids[:n])
        except UnicodeDecodeError:
            continue
        if text.startswith(prefix):
            return len(prefix.encode())
    raise AssertionError("no valid prefix")


def rate(func, items, nbytes):
    times = []
    for _ in range(5):
        start = time.perf_counter()
        for item in items:
            func(item)
        times.append(time.perf_counter() - start)
    return round(nbytes / statistics.median(times) / 1e6, 3)


def measure(data, loader):
    start = time.perf_counter()
    encode, decode, size = functions(loader())
    load_ms = (time.perf_counter() - start) * 1000
    stats, texts, tokens = {}, [], []
    for domain, items in data.items():
        ids = [encode(s) for s in items]
        if [decode(x) for x in ids] != items:
            raise ValueError(f"failed round trip in {domain}")
        prefixes = [complete_prefix(s, x, decode) for s, x in zip(items, ids)]
        stats[domain] = {
            "bytes": sum(len(s.encode()) for s in items),
            "tokens": sum(map(len, ids)),
            "mean_prefix_bytes": statistics.mean(prefixes),
            "per_slice": prefixes,
        }
        texts.extend(items)
        tokens.extend(ids)
    nb = sum(d["bytes"] for d in stats.values())
    return {
        "vocab": size,
        "load_ms": round(load_ms, 2),
        "source_bytes": nb,
        "tokens": sum(map(len, tokens)),
        "encode_MB_s": rate(encode, texts, nb),
        "decode_MB_s": rate(decode, tokens, nb),
        "mean_prefix_bytes": statistics.mean(
            s["mean_prefix_bytes"] for s in stats.values()
        ),
        "domains": stats,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--audit", action="store_true")
    group.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    output = (
        "stress.json"
        if args.stress
        else ("audit.json" if args.audit else "benchmark.json")
    )
    loaders = list(encoders())
    if args.audit or args.stress:
        from .extend import V2, audit_data
        from .stress import stress_data

        loaders.append(("Expanded", V2, lambda: Chippytea(V2)))
        data = stress_data() if args.stress else audit_data()
    else:
        data = samples(python_text(), "test")
    report = {
        "arch": platform.machine(),
        "python": platform.python_version(),
        "tiktoken": tiktoken.__version__,
        "hf": tokenizers.__version__,
        "kv_bytes": KV_BYTES,
        "cap": CAP,
        "reserved": RESERVE,
        "results": {},
    }
    for name, path, loader in loaders:
        row = measure(data, loader)
        row["sha256"] = sha(path.read_bytes())
        report["results"][name] = row
        print(name, {k: v for k, v in row.items() if k != "domains"}, flush=True)
        print(
            {
                k: (v["tokens"], round(v["mean_prefix_bytes"]))
                for k, v in row["domains"].items()
            },
            flush=True,
        )
    (HERE / output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
