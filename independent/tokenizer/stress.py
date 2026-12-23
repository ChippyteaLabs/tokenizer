"""Evaluation only. Never include these files in training."""

from .corpus import SOURCES, source

LINKS = {
    "server.go": "https://raw.githubusercontent.com/golang/go/go1.24.0/src/net/http/server.go",
    "scanner.ts": "https://raw.githubusercontent.com/microsoft/TypeScript/v5.8.3/src/compiler/scanner.ts",
}
for lang in ("en-us", "ja", "ru", "ko", "zh-cn"):
    repo = "content" if lang == "en-us" else "translated-content"
    LINKS[lang + ".md"] = (
        f"https://raw.githubusercontent.com/mdn/{repo}/main/files/{lang}/web/javascript/guide/grammar_and_types/index.md"
    )


def stress_data():
    SOURCES.update(LINKS)
    data = {}
    for name in LINKS:
        s = source(name).read_text()
        # Three disjoint passages per file, equally weighted for prefix lengths.
        data[name] = [s[i : i + 3072] for i in (0, (len(s) - 3072) // 2, len(s) - 3072)]
        assert len(s) >= 9216, name
    return data
