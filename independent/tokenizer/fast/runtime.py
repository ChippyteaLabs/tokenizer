"""CT02 Pairs. A single new table. Encoded integers shared across lists."""

import hashlib
import importlib.util
import sys
import sysconfig
from functools import lru_cache

from ..lab import HERE, ROOT, TABLE_HASH
from ..lab.pair_speed import PairCodec

_IDS = tuple(range(56320))


@lru_cache(maxsize=1)
def _native():
    if sys.byteorder != "little":
        raise RuntimeError("build requires little endian")
    path = ROOT / ("_ctfast" + sysconfig.get_config_var("EXT_SUFFIX"))
    spec = importlib.util.spec_from_file_location("_ctfast", path)
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    raw = (HERE / "static.bin").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TABLE_HASH:
        raise ValueError("table hash")
    return lib, lib.load(raw)


class Tokenizer:
    vocab_size = 56320

    def __init__(self, mode=1, workers=12):
        self.lib, self.table = _native()
        self.mode = mode
        self.workers = workers
        self.decoder = None

    def encode(self, text):
        return self.lib.encode(self.table, (text,), _IDS, self.mode, 1, 0)[0]

    def batch(self, texts, packed=False):
        """With packed=True returns a list of immutable little-endian uint16 byte strings."""
        return self.lib.encode(
            self.table, tuple(texts), _IDS, self.mode, self.workers, int(packed)
        )

    def decode(self, ids):
        if self.decoder is None:
            self.decoder = PairCodec()
        return self.decoder.decode(ids)
