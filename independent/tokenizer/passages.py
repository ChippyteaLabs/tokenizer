"""Optional CPU cache for separately framed retrieval units, never across BPE boundaries."""

import json
from array import array
from collections import OrderedDict
from statistics import median
from time import perf_counter_ns


class Passages:
    """Single-client LRU. Limit covers UTF-8 keys + uint16 values, excluding Python metadata."""

    def __init__(self, tokenizer, limit=16 * 1024**2):
        if tokenizer.vocab_size > 65536 or limit < 0:
            raise ValueError("need uint16 IDs and nonnegative budget")
        self._tokenizer = tokenizer
        self.limit = limit
        self.entries = OrderedDict()
        self.used = self.hits = self.misses = 0

    def encode(self, text):
        key = text.encode("utf-8")
        value = self.entries.get(key)
        if value is not None:
            self.entries.move_to_end(key)
            self.hits += 1
            return value.tolist()
        self.misses += 1
        ids = self._tokenizer.encode(text)
        size = len(key) + 2 * len(ids)
        if 0 < size <= self.limit:
            while self.used + size > self.limit:
                stale, old = self.entries.popitem(last=False)
                self.used -= len(stale) + old.itemsize * len(old)
            self.entries[key] = array("H", ids)
            self.used += size
        return ids


def main():
    from . import Chippytea
    from .corpus import HERE
    from .extend import audit_data

    t = Chippytea()
    items = [x for docs in audit_data().values() for x in docs]
    reference = [t.encode(s) for s in items]
    output = {}
    for workload in ("uncached", "cold", "repeated", "edited"):
        times = []
        edits = [s[:100] + "!" + s[100:] for s in items]
        correct = [t.encode(s) for s in edits] if workload == "edited" else reference
        for _ in range(5):
            store = Passages(t)
            if workload in ("repeated", "edited"):
                for s in items:
                    store.encode(s)
            fn = t.encode if workload == "uncached" else store.encode
            for s, expected in zip(edits if workload == "edited" else items, correct):
                start = perf_counter_ns()
                ids = fn(s)
                times.append((perf_counter_ns() - start) / 1000)
                if ids != expected:
                    raise ValueError("different IDs")
        output[workload] = {
            "n": len(times),
            "median_us": median(times),
            "p95_us": sorted(times)[int(len(times) * 0.95) - 1],
            "hits_per_pass": store.hits,
            "payload_bytes": store.used,
        }
    print(output)
    (HERE / "passages.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
