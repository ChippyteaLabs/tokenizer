# Sources and notices

The tokenizer dictionaries contain short byte sequences learned from public texts and generated examples. The repository includes the training scripts and file hashes. To rebuild the dictionaries, the scripts download the original texts separately. The notices below cover those sources. They do not grant a project-wide license to Chippytea code or dictionaries.

## Dictionary training

- [Project Gutenberg](https://www.gutenberg.org/) supplied books in several languages. The [first](../independent/tokenizer/corpus.py) and [second](../independent/tokenizer/extend.py) training scripts list the ebook IDs. The scripts strip the Gutenberg headers and footers. Check the rights for each edition in your jurisdiction before using the texts.
- The [Python Software Foundation and contributors](https://github.com/python/cpython/tree/v3.13.9) supplied CPython 3.13.9 documentation and Python source. The trainer used selected lines to learn byte pairs. [Python license](python.txt)
- [Kubernetes documentation contributors](https://github.com/kubernetes/website) supplied Japanese, Korean and Russian text under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted runs of characters and counted adjacent token pairs to add dictionary entries. The [script](../independent/tokenizer/reserve.py) lists the original pages. [License text](kubernetes.txt)
- Microsoft supplied [VS Code localization packs](https://github.com/microsoft/vscode-loc/tree/08d3d9bcc308ad3acbc578ddbf13a5e0e25567ce) and [TypeScript 5.8.3](https://github.com/microsoft/TypeScript/tree/v5.8.3). The Go Authors supplied [Go 1.24.0](https://github.com/golang/go/tree/go1.24.0). We learned additional dictionary entries from translated strings and source lines. [Build script](../independent/tokenizer/lab/build.py) · [Microsoft MIT license](vscode-loc.txt) · [TypeScript license](typescript.txt) · [Third-party notices](typescript-third-party.txt) · [Go license](go.txt)

See the [original source hashes](../independent/tokenizer/sources.json) and [CT02 training hashes](../independent/tokenizer/lab/training.json).

## Evaluation

The [comparison scripts](../independent/tokenizer/baselines.py) download Qwen3 and SmolLM2 tokenizers separately. The measurements also use OpenAI's cl100k_base via tiktoken. These vocabularies are excluded from dictionary training.

The [first screen](../independent/tokenizer/lab/score.py) and [transfer test](../independent/tokenizer/lab/transfer.py) list the evaluation texts and source URLs. These include documentation by [MDN contributors](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license), Microsoft guides, books and public code. The model pilot uses [generated examples](../independent/tokenizer/pilot/data.py).
