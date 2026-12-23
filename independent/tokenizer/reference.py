"""Independent, slow byte-pair implementation. Requires only regex and the .ct file."""

import itertools

import regex

from . import CONTROLS, DEFAULT, unpack


class Reference:
    def __init__(self, path=DEFAULT):
        pattern, pieces = unpack(path.read_bytes())
        self.split = regex.compile(pattern)
        self.rank = {p: i for i, p in enumerate(pieces, 3)}
        self.table = [s.encode() for s in CONTROLS] + pieces

    def encode(self, text):
        ids = []
        pos = 0
        for match in self.split.finditer(text):
            if pos != match.start():
                raise ValueError("unmatched character")
            pos = match.end()
            part = match.group().encode()
            if part in self.rank:
                ids.append(self.rank[part])
                continue
            seq = [bytes([i]) for i in part]
            while len(seq) > 1:
                val, j = min(
                    (self.rank.get(a + b, len(self.table)), j)
                    for j, (a, b) in enumerate(itertools.pairwise(seq))
                )
                if val == len(self.table):
                    break
                seq[j : j + 2] = [seq[j] + seq[j + 1]]
            ids.extend(self.rank[x] for x in seq)
        if pos != len(text):
            raise ValueError("unmatched suffix")
        return ids

    def decode(self, ids):
        if any(i < 0 or i >= len(self.table) for i in ids):
            raise ValueError("invalid token")
        return b"".join(self.table[i] for i in ids).decode()


def main():
    from . import Chippytea
    from .confirm import http_data
    from .extend import audit_data
    from .stress import stress_data

    t, ref = Chippytea(), Reference()
    count = tokens = 0
    for data in (audit_data(), stress_data(), http_data()):
        for docs in data.values():
            for s in docs:
                ids = ref.encode(s)
                if ids != t.encode(s) or ref.decode(ids) != s:
                    raise ValueError("reference mismatch")
                count += 1
                tokens += len(ids)
    print("Matched", count, "passages,", tokens, "IDs")


if __name__ == "__main__":
    main()
