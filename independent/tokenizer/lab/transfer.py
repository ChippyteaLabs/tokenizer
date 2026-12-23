"""New publishers and codebases. All paths fixed before reading the scores."""

import json
import re
import statistics
import unicodedata
from time import perf_counter_ns

import tokenizers

from ..bench import QWEN, complete_prefix
from . import HERE, Codec
from .build import URL, read
from .pair_speed import PairCodec
from .score import FastQwen

LINKS = {
    "client.py": URL + "psf/requests/v2.32.4/src/requests/sessions.py",
    "index.ts": URL + "vuejs/core/v3.5.13/packages/reactivity/src/effect.ts",
    "flow.go": URL + "gin-gonic/gin/v1.10.0/gin.go",
    "ser.rs": URL + "serde-rs/json/v1.0.140/src/ser.rs",
}
for lang in ("en", "ja", "ko", "ru", "zh-CN"):
    sub = "" if lang == "en" else f"translations/{lang}/"
    LINKS[f"ml-{lang}.md"] = URL + f"microsoft/ML-For-Beginners/main/{sub}README.md"
for i in (2274, 13846, 23864):
    LINKS[f"{i}.txt"] = f"https://www.gutenberg.org/cache/epub/{i}/pg{i}.txt"


def passages():
    for name in LINKS:
        text = read(name, LINKS, "transfer_inputs.json").replace("\r\n", "\n")
        if name.endswith(".txt"):
            text = re.split(
                r"(?m)^\*\*\* (?:START|END) OF THE PROJECT GUTENBERG EBOOK .*?\*\*\*",
                text,
            )[1].strip()
        count = min(4, len(text) // 3072)
        assert count >= 2
        for i in range(count):
            start = (len(text) - 3072) * i // (count - 1)
            yield name, text[start : start + 3072]


def main():
    hf = tokenizers.Tokenizer.from_file(str(QWEN))
    models = {
        "Qwen": FastQwen(),
        "Static": Codec(),
        "Copy": Codec(True),
        "Pairs": PairCodec(),
    }
    result = {}
    for n in (256, 1024, 3072):
        docs = list(passages())
        original = [x[:n] for _, x in docs]
        texts = [unicodedata.normalize("NFC", s) for s in original]
        summary = {
            "nfc_changes": sum(s != t for s, t in zip(original, texts)),
            "bytes": sum(len(s.encode()) for s in texts),
        }
        for key, t in models.items():
            parts = []
            for (name, _), raw, s in zip(docs, original, texts):
                ids = t.encode(s)
                assert t.decode(ids) == s
                if key == "Qwen":
                    assert hf.encode(s, add_special_tokens=False).ids == ids
                else:
                    assert t.decode(t.encode(raw)) == raw
                parts.append(
                    {
                        "file": name,
                        "tokens": len(ids),
                        "prefix": complete_prefix(s, ids, t.decode),
                    }
                )
            summary[key] = {
                "tokens": sum(x["tokens"] for x in parts),
                "prefix": statistics.mean(x["prefix"] for x in parts),
                "parts": parts,
            }
        names = list(models)
        for j in range(12):
            for key in names[j % 4 :] + names[: j % 4]:
                enc = models[key].encode
                start = perf_counter_ns()
                for s in texts:
                    enc(s)
                summary[key].setdefault("runs", []).append(
                    summary["bytes"] * 1000 / (perf_counter_ns() - start)
                )
        print(n, "NFC changes", summary["nfc_changes"], summary["bytes"])
        for key in models:
            a = summary[key]
            a["MB_s"] = statistics.median(a["runs"])
            a["wins"] = sum(
                x["tokens"] < q["tokens"]
                for x, q in zip(a["parts"], summary["Qwen"]["parts"])
            )
            print(
                key,
                a["tokens"],
                round(100 * (1 - a["tokens"] / summary["Qwen"]["tokens"]), 2),
                round(a["MB_s"], 2),
                round(a["prefix"]),
                a["wins"],
            )
        result[n] = summary
    (HERE / "transfer.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
