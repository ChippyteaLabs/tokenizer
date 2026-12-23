"""Append script-specific merges to the frozen expanded ranks. No MDN inputs."""

import itertools
from collections import Counter

import regex

from . import Chippytea, unpack
from .corpus import HERE, SOURCES, sha, source
from .extend import V2
from .train import serialize

V3 = HERE / "reserve.ct"
KUBE = "https://raw.githubusercontent.com/kubernetes/website/main/content"
PATHS = ("overview/components", "architecture/nodes", "containers/images")
MORE = (
    "services-networking/service",
    "workloads/controllers/deployment",
    "configuration/configmap",
)
LINKS = {
    f"k-{lang}-{f.split('/')[-1]}.md": f"{KUBE}/{lang}/docs/concepts/{f}.md"
    for lang in ("ru", "ja", "ko")
    for f in PATHS + (("overview/what-is-kubernetes",) if lang == "ru" else MORE)
}


def extend(size=2048):
    SOURCES.update(LINKS)
    backend = Chippytea(V2)
    pattern, pieces = unpack(V2.read_bytes())
    seen = set(pieces)
    words = Counter()
    for name in LINKS:
        # Use script runs only, regardless of Markdown context.
        words.update(
            regex.findall(
                r"[\p{Cyrillic}]+|[\p{Hangul}]+|[\p{Hiragana}\p{Katakana}]+",
                source(name).read_text(),
            )
        )
    sequences = [
        (backend.backend.decode_tokens_bytes(backend.encode(w)), n)
        for w, n in words.items()
    ]
    # Recount after short batches. Only adjacent pairs of reachable tokens can enter.
    while size:
        score = Counter()
        for seq, n in sequences:
            for a, b in itertools.pairwise(seq):
                if len(a) + len(b) <= 24 and a + b not in seen:
                    score[a + b] += n
        best = sorted(score, key=lambda p: (-score[p], p))[: min(32, size)]
        if not best:
            raise ValueError("exhausted script data")
        for piece in best:
            used = False
            for seq, _ in sequences:
                if len(seq) < 2 or piece not in b"".join(seq):
                    continue
                k = 0
                while k + 1 < len(seq):
                    if seq[k] + seq[k + 1] == piece:
                        seq[k : k + 2] = [piece]
                        used = True
                    k += 1
            if used:
                pieces.append(piece)
                seen.add(piece)
                size -= 1
    return serialize(pieces, pattern)


if __name__ == "__main__":
    model = extend()
    if V3.exists() and V3.read_bytes() != model:
        raise ValueError("different build")
    V3.write_bytes(model)
    print(len(model), sha(model))
