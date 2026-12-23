"""Offline Chippytea research tokenizer. Incompatible with existing checkpoints."""

import hashlib
from pathlib import Path

FILE = Path(__file__).with_name("chippytea.ct")
DEFAULT = FILE.with_name("reserve.ct")
CONTROLS = {"<|endoftext|>": 0, "<|im_start|>": 1, "<|im_end|>": 2}


def unpack(data):
    if not data.startswith(b"CT01"):
        raise ValueError("unknown tokenizer format")
    pattern, raw = data[4:].split(b"\0", 1)
    pieces = []
    i = 0
    while i < len(raw):
        n = raw[i]
        i += 1
        if n == 0 or i + n > len(raw):
            raise ValueError("bad piece length")
        pieces.append(raw[i : i + n])
        i += n
    if len(set(pieces)) != len(pieces) or set(pieces[:256]) != {
        bytes([i]) for i in range(256)
    }:
        raise ValueError("duplicate piece or missing byte")
    return pattern.decode(), pieces


class Chippytea:
    pad_id, im_start, eos_id = 0, 1, 2

    def __init__(self, path=DEFAULT, size=None):
        import tiktoken

        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if (
            Path(path) == DEFAULT
            and self.sha256
            != "fc3f690433117365438327150194edb6115be4bb787971d10eb98d3bcc24455c"
        ):
            raise ValueError("unexpected default tokenizer hash")
        pattern, pieces = unpack(raw)
        if size is not None:
            if not 259 <= size <= len(pieces) + 3:
                raise ValueError("vocabulary out of bounds")
            pieces = pieces[: size - 3]
        self.vocab_size = len(pieces) + 3
        self.backend = tiktoken.Encoding(
            name="chippytea-pilot",
            pat_str=pattern,
            mergeable_ranks={x: i for i, x in enumerate(pieces, 3)},
            special_tokens=CONTROLS,
            explicit_n_vocab=self.vocab_size,
        )
        self.lengths = bytes([0, 0, 0] + [len(p) for p in pieces])

    def encode(self, text):
        # encode_ordinary would silently replace unpaired UTF-16 surrogates.
        if not text.isascii():
            text.encode("utf-8", errors="strict")
        return self.backend.encode_ordinary(text)

    def decode(self, ids):
        return self.backend.decode(ids, errors="strict")

    def prompt(self, user, system=""):
        ids = []
        for role, message in (("system", system), ("user", user)):
            if role == "system" and not message:
                continue
            ids.extend([1, *self.encode(role + "\n" + message), 2, *self.encode("\n")])
        return ids + [1, *self.encode("assistant\n")]

    def spans(self, text):
        """Return token IDs and half-open source byte offsets, including split code points."""
        pos = 0
        for token in self.encode(text):
            end = pos + self.lengths[token]
            yield token, pos, end
            pos = end

    def prefix(self, text, budget):
        """Longest complete UTF-8 prefix of the original ID sequence within budget."""
        if budget < 0:
            raise ValueError("negative budget")
        ids = self.encode(text)[:budget]
        while ids:
            try:
                return ids, self.decode(ids)
            except UnicodeDecodeError:
                ids.pop()
        return [], ""
