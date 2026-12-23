# Chippytea tokenizer pilot

23 December 2026. [Reserve](reserve.ct) is the research default. It has 43,008 IDs, fits in uint16 and takes 309,072 bytes on disk. Its SHA-256 is fc3f690433117365438327150194edb6115be4bb787971d10eb98d3bcc24455c.

**Keep SmolLM2 on current checkpoints.** Our new ranks have different meanings. Matching three control IDs does not make the remaining embedding rows compatible. No model trained with this tokenizer has been scored. The calculator and Glimmer gaps remain open.

## Results

Each entry gives tokens needed for the same text. Lower is better. The first two sets informed development. The last set was scored after freezing the extra 2,048 entries. It shares a publisher with the second set.

| Material | SmolLM2 | Qwen | OpenAI cl100k | Chippytea |
| --- | ---: | ---: | ---: | ---: |
| Four books, C source and generated records, 594,702 bytes | 302,227 | 207,371 | 227,439 | **185,730** |
| Go, TypeScript and five translations of a JavaScript guide, 88,203 bytes | 39,700 | **22,385** | 25,576 | 30,057 |
| HTTP guide in five languages, 101,489 bytes | 50,626 | **22,724** | 29,446 | 32,559 |

The six-category result is sensitive to the mix. Chinese and generated records account for 98,282 of the 116,497 tokens saved over SmolLM2. Qwen beats us on C, Go and TypeScript. On the new HTTP text we use 35.7% fewer tokens than SmolLM2 and 43.3% more than Qwen. We lose to Qwen in each of the five languages. These are small, selected samples. They do not establish a general lead.

[First run](benchmark.json) · [Six categories](audit.json) · [Developer text](stress.json) · [Final tokenizer and HTTP results](confirmation.json). The first candidate is named Chippytea in the early files. Expanded is the second and Reserve is the final one.

## What fits in 7 MiB

We borrowed the fixed cache budget from [the long-memory study](https://github.com/richiemcilroy/sevenmb). Here we count how many original UTF-8 bytes fit without cutting a character. We do not run retrieval or measure model recall.

We model the grown model with 24 independent BF16 key/value histories, one head and 128 dimensions. Each position costs 12,288 bytes. A 7 MiB limit allows 597 positions in principle. Allocating in blocks of 256 leaves 512, or 6 MiB. Reserve 96 for framing, the question and generation. The other 416 hold source text. This is a projection, with no cross-layer sharing, speculation or quantisation. Actual runtime allocation needs a separate check. Model weights, source text and the CPU cache are outside this limit.

| HTTP guide, 15 slices | Mean complete bytes in 416 tokens | Encode MB/s | Decode MB/s |
| --- | ---: | ---: | ---: |
| SmolLM2 | 963 | 7.0 | 31.8 |
| Qwen | 1,746 | 7.7 | 50.2 |
| cl100k | 1,446 | 22.0 | 181.1 |
| Reserve | 1,335 | 24.2 | 164.5 |

Reserve fits 38.7% more source bytes than SmolLM2 in this test. A tied BF16 embedding table of width 1,024 costs 84 MiB versus 96 MiB for SmolLM2. That saves 6,291,456 parameters. The 302 KiB rank file is separate.

Rates are medians of five warm sequential passes on this Apple silicon Mac, in decimal MB of source text per second. SmolLM2 and Qwen used Hugging Face Tokenizers. Reserve and cl100k used tiktoken. Library overhead affects the timings. These rates say nothing about model generation speed.

The optional [passage cache](passages.py) only reuses a complete input with identical bytes. A repeat took 9.8 microseconds at the median, compared with 123.6 uncached. A miss took 134.5 and an edited input 138.8. The [test](passages.json) used 144 passages five times. Keys and packed IDs used 966,162 bytes for the original text, excluding Python metadata. Leave this off for one-off reads. Use a private cache per client and tokenizer, only for separately encoded spans. Concatenating arbitrary token streams can change how words join at the boundary.

## What we built

* We learned every ordinary rank from bytes. The trainer uses Hugging Face byte-level BPE. We compared individual digits as in SmolLM2 and Qwen with groups of up to three from the left, as in cl100k. We preserved indentation, punctuation, line endings, case and Unicode. We also let common short function words join the next word when the training counts justify it.
* We screened [15 combinations](development.json) on development text. Each domain had equal weight after normalising its token count by the 16,384-entry single-digit baseline. We chose the smallest table within 2% of the lowest mean. The winner grouped numbers and allowed short phrases. This criterion measures compression alone.
* The first fit used 30,832,941 bytes. We added English, French, German, Chinese and numeric formats for a second fit with 40,388,178 bytes at the same 40,960 IDs. German improved. English and C each grew slightly on the six-category set.
* We then [added 2,048 ranks](reserve.py) learned from Cyrillic, Hangul and kana runs in translations of Kubernetes documentation. Existing IDs stayed fixed. We found exactly the same ID sequences for all 144 earlier audit passages. New text can still segment differently. On the HTTP guide, this reduced the second fit's 71,475 tokens to 32,559.
* [The runtime](__init__.py) reads a CT01 header, a zero-terminated UTF-8 split pattern, then one length byte and the raw bytes for each piece in rank order. Text input never interprets chat markers as controls. The prompt builder inserts IDs 1 and 2. ID 0 ends a document. Byte spans use half-open intervals. The prefix function returns an existing ID prefix that ends at a complete code point. It can still end inside a grapheme.
* The [independent Python reader](reference.py) uses regex and the rank file without tiktoken. It matched the Rust-backed fast path on all 248,346 IDs from 180 passages. Its simple pair search is slow for long words. Eight tokenizer tests cover controls, invalid inputs, rank stability, Unicode, offsets, prefix cuts, long inputs and cache behaviour.

## Sources and limits

[Input hashes](sources.json) cover 56 public files, including evaluation inputs. The training functions use explicit lists. [Books and Python](corpus.py), [extra books and numbers](extend.py) and [script training](reserve.py) are separate from [developer tests](stress.py) and [HTTP evaluation](confirm.py). No private Chippytea text, replies, weights, teacher vocabulary or benchmark questions went into training.

* [Project Gutenberg](https://www.gutenberg.org/) supplied historical texts. The number in each filename is the ebook ID. We stripped the Gutenberg header and footer. Review local rights, translations and editions before redistribution.
* [CPython 3.13.9](https://www.python.org/downloads/release/python-3139/) supplied source and documentation under the [Python terms](https://docs.python.org/3/license.html). We split by file path before training and held out C. Files can share boilerplate.
* The [Kubernetes documentation contributors](https://github.com/kubernetes/website) supplied translated prose under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted script runs and learned adjacent byte merges. The exact paths are in reserve.py.
* Evaluation used [MDN contributors](https://developer.mozilla.org/en-US/docs/MDN/Writing_guidelines/Attrib_copyright_license), the Go project and Microsoft TypeScript. We used their files for counts and timing only. The guides cover the same topics in translation, so slices are correlated.
* A new vocabulary does not settle rights in the training data or earlier model lineage. This is a local research artifact. Confirm all rights and notices before external release.

## Run from the repository root

The fast path needs tiktoken 0.14.0. Full rebuilds also need the other [pinned packages](requirements.txt). We tested Python 3.14.3. Set up an isolated Python environment and install the pinned requirements.

    export TOKENIZERS_PARALLELISM=false
    py=python3
    "$py" -B -m independent.tokenizer.baselines
    printf 'Which event came first? £125.80' | "$py" -B -m independent.tokenizer count
    "$py" -B -m unittest -v independent.tokenizer.test_tokenizer
    "$py" -B -m independent.tokenizer.reference
    "$py" -B -m independent.tokenizer.verify

The CLI also accepts encode, decode, spans and prefix --budget 416. Encode and decode exchange JSON arrays of IDs and raw UTF-8. The default file is reserve.ct. The two older files are kept for comparison.

To rebuild and remeasure, run the following in order. The public input cache is under ~/Library/Caches/chippytea-tokenizer. A changed download fails its hash check. The baseline comparison also expects the two local tokenizer JSON files named in bench.py. Repeated builds produced byte-identical rank files. Timing will vary.

    for stage in train choose extend reserve bench; do
        "$py" -B -m "independent.tokenizer.$stage" || break
    done
    "$py" -B -m independent.tokenizer.bench --audit
    "$py" -B -m independent.tokenizer.bench --stress
    "$py" -B -m independent.tokenizer.confirm
    "$py" -B -m independent.tokenizer.passages

## Before any model switch

Retokenise raw text, rebuild document boundaries, packing, masks and replay, and pin the tokenizer hash in every shard and checkpoint. Initialise a new tied embedding table. Do not reuse numeric IDs as a mapping. Compare against SmolLM2 using the same source documents, seeds and model body. Measure held-out bits per byte at equal source bytes and equal compute. Check number copying, arithmetic carries, early and late event selection, code, multilingual text, stop tokens and actual decode latency. Grouping digits can save tokens while making arithmetic harder. Keep the current model on HOLD until a separate experiment is authorised.
