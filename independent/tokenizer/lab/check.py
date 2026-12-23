"""Slow independent reader for the CT02 test format."""

from . import HERE


def dictionary():
    data = (HERE / "static.bin").read_bytes()
    assert data[:4] == b"CT02"
    pieces = [b""] * 3
    i = 4
    while i < len(data):
        size = data[i]
        piece = data[i + 1 : i + 1 + size]
        assert len(piece) == size > 0
        pieces.append(piece)
        i += 1 + size
    assert len(pieces) == 55296
    assert len(set(pieces[3:])) == 55293
    return pieces


LENGTHS = (2, 3, 4, 5, 6, 7, 8, 12, 16, 24)


def spans(ids):
    """Yield what each position means, using only information already decoded."""
    history = []
    for token in ids:
        if not 3 <= token < 65536:
            raise ValueError(token)
        if token < 55296:
            result = [token]
            history.append(token)
        else:
            length_index, offset = divmod(token - 55296, 1024)
            if offset >= len(history):
                raise ValueError("missing source")
            result = []
            for _ in range(LENGTHS[length_index]):
                part = history[-offset - 1]
                history.append(part)
                result.append(part)
        yield result


class Reference:
    def __init__(self):
        self.pieces = dictionary()
        self.by_piece = {p: i for i, p in enumerate(self.pieces) if p}

    def static(self, text):
        raw = text.encode()
        i = 0
        ids = []
        while i < len(raw):
            for k in range(min(len(raw) - i, 40), 0, -1):
                token = self.by_piece.get(raw[i : i + k])
                if token is not None:
                    ids.append(token)
                    i += k
                    break
            else:
                raise ValueError("missing byte")
        return ids

    def collapse(self, ids):
        out = []
        slots = {}

        def key(pos):
            return (
                ((ids[pos] * 2654435761) ^ (ids[pos + 1] * 2246822519)) >> 19
            ) & 8191

        pos = 0
        while pos < len(ids):
            count = 1
            token = ids[pos]
            if pos + 1 < len(ids):
                src = slots.get(key(pos))
                if src is not None and pos - src <= 1024:
                    for code in reversed(range(len(LENGTHS))):
                        n = LENGTHS[code]
                        if (
                            pos + n <= len(ids)
                            and ids[src : src + n] == ids[pos : pos + n]
                        ):
                            token = 55296 + code * 1024 + pos - src - 1
                            count = n
                            break
            out.append(token)
            for j in range(pos, min(pos + count, len(ids) - 1)):
                slots[key(j)] = j
            pos += count
        return out

    def decode(self, ids):
        return b"".join(self.pieces[i] for word in spans(ids) for i in word).decode()


def replay():
    import json

    from . import Codec
    from .score import complete_prefix, fresh

    saved = json.loads((HERE / "fresh.json").read_text())["models"]
    plain, copy, ref = Codec(), Codec(True), Reference()
    count = 0
    for j, (_, _, text) in enumerate(fresh()):
        ids = ref.static(text)
        assert plain.encode(text) == ids
        packed = ref.collapse(ids)
        assert copy.encode(text) == packed
        assert ref.decode(packed) == copy.decode(packed) == text
        assert [i for v in spans(packed) for i in v] == ids
        assert len(packed) == saved["Copy"]["slices"][j]["ids"]
        assert (
            complete_prefix(text, packed, ref.decode)
            == saved["Copy"]["slices"][j]["prefix"]
        )
        count += len(packed)
    print("Matched", count, "copy IDs and", j + 1, "prefixes")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    replay()
