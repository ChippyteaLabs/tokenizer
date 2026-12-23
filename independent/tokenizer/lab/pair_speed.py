"""Native two-position variant. Check against the slow transformation before timing."""

import ctypes as c
import json
import statistics
import time
from array import array

from . import HERE, LIMIT, Codec
from .score import FastQwen, complete_prefix, fresh


class PairCodec(Codec):
    def __init__(self):
        super().__init__(True)
        self.vocab_size = 56320
        self.lib.ct_pairs.argtypes = self.lib.ct_encode.argtypes
        self.lib.ct_pair_decode.argtypes = self.lib.ct_decode.argtypes[:-1]

    def encode(self, text):
        raw = text.encode()
        n = len(raw)
        if n > LIMIT:
            raise ValueError("oversize input")
        out = array("H", [0]) * n
        tmp = array("H", [0]) * n
        size = self.lib.ct_pairs(
            self.handle, raw, n, out.buffer_info()[0], tmp.buffer_info()[0]
        )
        del out[size:]
        return out.tolist()

    def decode(self, ids):
        try:
            src = array("H", ids)
        except OverflowError as err:
            raise ValueError("ID outside uint16") from err
        if len(src) > LIMIT:
            raise ValueError("oversize input")
        cap = min(LIMIT, 8 * len(src) + 64)
        while True:
            out = c.create_string_buffer(cap)
            n = self.lib.ct_pair_decode(
                self.handle, src.buffer_info()[0], len(src), out, cap
            )
            if n >= 0:
                return out[:n].decode()
            if n == -1 or cap == LIMIT:
                raise ValueError("invalid code or decoded byte limit")
            cap = min(LIMIT, 4 * cap)


def main():
    from ..bench import QWEN, tokenizers
    from .two import Pairs

    source = fresh()
    texts = [s for _, _, s in source]
    expected = json.loads((HERE / "two.json").read_text())["slices"]
    nb = sum(len(s.encode()) for s in texts)
    oracle = Pairs()
    original = tokenizers.Tokenizer.from_file(str(QWEN))
    jobs = {}
    for name, codec in (("QwenFast", FastQwen()), ("PairCodec", PairCodec())):
        ids = [codec.encode(s) for s in texts]
        for key, (s, x) in enumerate(zip(texts, ids)):
            assert codec.decode(x) == s
            if name == "PairCodec":
                assert oracle.encode(s) == x
                assert len(x) == expected[key]["ids"]
                assert complete_prefix(s, x, codec.decode) == expected[key]["prefix"]
            else:
                assert original.encode(s, add_special_tokens=False).ids == x
        jobs[name] = (codec, ids)
    times = {}
    for mode in ("encode", "decode"):
        for i in range(12):
            for name in list(jobs)[:: 1 if i % 2 else -1]:
                codec, ids = jobs[name]
                fn, args = (
                    (codec.encode, texts) if mode == "encode" else (codec.decode, ids)
                )
                start = time.perf_counter_ns()
                for x in args:
                    fn(x)
                rate = nb * 1000 / (time.perf_counter_ns() - start)
                times.setdefault(name + "_" + mode, []).append(rate)
    med = {name: statistics.median(v) for name, v in times.items()}
    print(med)
    (HERE / "pair_speed.json").write_text(
        json.dumps({"MB_s": med, "passes": times}, indent=2) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main()
