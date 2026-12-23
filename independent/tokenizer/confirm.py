"""Independent HTTP guide plus repeat measurements on earlier slices."""

import json

from .bench import encoders, measure
from .corpus import HERE, SOURCES, sha, source
from .extend import V2, audit_data
from .reserve import V3, Chippytea
from .stress import LINKS, stress_data

HTTP = {
    "http-" + k: v.replace("javascript/guide/grammar_and_types", "http/guides/overview")
    for k, v in LINKS.items()
    if k.endswith(".md")
}


def http_data():
    SOURCES.update(HTTP)
    texts = {k: source(k).read_text() for k in HTTP}
    # All content. Divide each file into three contiguous pieces for all measures.
    return {
        k: [s[len(s) * i // 3 : len(s) * (i + 1) // 3] for i in range(3)]
        for k, s in texts.items()
    }


def main():
    output = {}
    for name, path, loader in [
        *list(encoders())[1:],
        ("Expanded", V2, lambda: Chippytea(V2)),
        ("Reserve", V3, lambda: Chippytea(V3)),
    ]:
        row = measure(http_data(), loader)
        row["sha256"] = sha(path.read_bytes())
        output[name] = row
        print(
            name,
            row["tokens"],
            row["mean_prefix_bytes"],
            row["encode_MB_s"],
            [v["tokens"] for v in row["domains"].values()],
        )
    for key, data in (("audit", audit_data()), ("stress", stress_data())):
        before, after = Chippytea(V2), Chippytea(V3)
        changed = {
            k: sum(before.encode(s) != after.encode(s) for s in items)
            for k, items in data.items()
        }
        score = measure(data, lambda after=after: after)
        output[key] = {"changed": changed, "score": score}
        print(key, changed, score["tokens"], score["mean_prefix_bytes"])
    (HERE / "confirmation.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
