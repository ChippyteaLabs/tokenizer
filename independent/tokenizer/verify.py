"""Replay deterministic counts. Check artifact fingerprints, source pins and exact prefixes."""

import json

from . import DEFAULT, Chippytea
from .bench import complete_prefix, encoders, functions
from .confirm import HTTP, http_data
from .corpus import HERE, SOURCES, sha, source
from .extend import audit_data
from .reserve import LINKS
from .stress import LINKS as MDN
from .stress import stress_data


def check():
    SOURCES.update(LINKS | MDN | HTTP)
    pins = json.loads((HERE / "sources.json").read_text())
    assert pins.keys() == SOURCES.keys()
    for name in pins:
        source(name)
    report = json.loads((HERE / "confirmation.json").read_text())
    for name, path, loader in [*list(encoders())[1:], ("Reserve", DEFAULT, Chippytea)]:
        encode, decode, vocab = functions(loader())
        for title, data in (
            ("audit", audit_data()),
            ("stress", stress_data()),
            ("http", http_data()),
        ):
            if title == "http":
                row = report[name]
            elif name == "Reserve":
                row = report[title]["score"]
            else:
                row = json.loads((HERE / (title + ".json")).read_text())["results"][
                    name
                ]
            assert vocab == row["vocab"]
            if "sha256" in row:
                assert sha(path.read_bytes()) == row["sha256"]
            count = 0
            for key, texts in data.items():
                ids = [encode(s) for s in texts]
                assert [decode(x) for x in ids] == texts
                assert [
                    complete_prefix(s, x, decode) for s, x in zip(texts, ids)
                ] == row["domains"][key]["per_slice"]
                assert sum(map(len, ids)) == row["domains"][key]["tokens"]
                count += sum(map(len, ids))
            assert count == row["tokens"]
            print(name, title, count)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("verification requires assertions")
    check()
