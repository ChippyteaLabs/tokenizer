"""Download just the two public reference tokenizers and verify the measured hashes."""

import urllib.request

from .corpus import CACHE, sha

FILES = {
    "smollm2.json": (
        "HuggingFaceTB/SmolLM2-1.7B",
        "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    ),
    "qwen3.json": (
        "Qwen/Qwen3-4B",
        "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    ),
}


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    for filename, (model, digest) in FILES.items():
        target = CACHE / filename
        if target.exists():
            raw = target.read_bytes()
        else:
            url = f"https://huggingface.co/{model}/resolve/main/tokenizer.json"
            with urllib.request.urlopen(url, timeout=60) as reply:
                raw = reply.read()
        if sha(raw) != digest:
            raise ValueError(f"unexpected tokenizer for {model}")
        if not target.exists():
            target.write_bytes(raw)
        print(model, digest)


if __name__ == "__main__":
    main()
