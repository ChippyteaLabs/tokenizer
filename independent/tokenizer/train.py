"""Train byte-pair ranks without importing any other tokenizer's vocabulary."""

import time

from tokenizers import Regex, Tokenizer, models, trainers
from tokenizers import pre_tokenizers as pre

from .corpus import CACHE, python_text, sha, train

# Keep numeric, letter and punctuation boundaries visible. Try attaching
# short function words to their successors as one BPE search region.
WORD = r" ?[\p{L}\p{M}]+"
PHRASE = r" (?:a|an|of|to|by|on|is|in|as|for|at|from|and|or|it|that|with|if|not|can|will|this|has|have|be|are|was|would|should|de|la|que|el|le|du|et) [\p{L}\p{M}]+|"
TAIL = r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|[ \t]*[\r\n]+|[ \t]+(?!\S)|\s"
PATTERNS = {
    "single": WORD + r"|\p{N}" + TAIL,
    "phrase": PHRASE + WORD + r"|\p{N}" + TAIL,
    "triple": PHRASE + WORD + r"|\p{N}{1,3}" + TAIL,
}


def byte_map():
    # Reverse the reversible byte display alphabet used by HF ByteLevel.
    simple = [
        i for i in range(256) if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255
    ]
    rest = [i for i in range(256) if i not in simple]
    return {chr(i): i for i in simple} | {chr(256 + j): i for j, i in enumerate(rest)}


def fit(rows, pattern, size=49152):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre.Sequence(
        [
            pre.Split(Regex(pattern), "isolated"),
            pre.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    # Reserve three control IDs only at export. Train all 256 bytes, no unknown token.
    trainer = trainers.BpeTrainer(
        vocab_size=size - 3,
        min_frequency=2,
        show_progress=False,
        initial_alphabet=pre.ByteLevel.alphabet(),
        max_token_length=32,
    )
    tok.train_from_iterator(iter(rows), trainer=trainer, length=len(rows))
    rev = byte_map()
    ranks = []
    vocab = tok.get_vocab()
    for piece in sorted(vocab, key=vocab.get):
        ranks.append(bytes(rev[c] for c in piece))
    if len(ranks) != size - 3 or set(ranks[:256]) != {bytes([i]) for i in range(256)}:
        raise ValueError("missing byte or insufficient vocabulary")
    return ranks


def serialize(ranks, pattern):
    return (
        b"CT01"
        + pattern.encode()
        + b"\0"
        + b"".join(bytes([len(x)]) + x for x in ranks)
    )


def main():
    rows = list(train(python_text()))
    print(len(rows), sum(len(s.encode()) for s in rows), flush=True)
    for name, pattern in PATTERNS.items():
        start = time.monotonic()
        data = serialize(fit(rows, pattern), pattern)
        (CACHE / (name + ".ct")).write_bytes(data)
        print(
            name, sha(data), len(data), round(time.monotonic() - start, 2), flush=True
        )


if __name__ == "__main__":
    main()
