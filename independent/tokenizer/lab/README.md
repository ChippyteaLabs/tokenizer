# Can Chippytea beat Qwen's tokenizer?

23 December 2026. **Use the two-word experiment as a starting point for testing a model that reads references.** Keep the longer copies as a compression target. No current Chippytea checkpoint can use either format. All work ran locally on public or generated material. There was no change to the existing tokenizer or model.

## How it works

A native C++ encoder scans a byte trie for the longest available piece. We kept Reserve's 43,008 IDs and learned 12,288 extra pieces for software and languages that had split badly. Greedy matching changes segmentation. Even Static requires retokenisation. The new table has no Qwen pieces imported from the baseline.

* Static has 55,296 IDs, including three reserved controls. Every ordinary ID always has the same meaning.
* Copy adds 10,240 possible references. One ID tells the reader how far back to look and how many earlier pieces to repeat. A reference looks back at most 1,024 expanded IDs in this passage and copies up to 24. Overlap works by decoding one piece at a time. A hash collision can miss a repeat. The encoder checks the original IDs before emitting a reference.
* Pairs uses 1,024 reference IDs, so 56,320 IDs suffice. Each reference represents exactly two earlier IDs in order. Longer matches become pairs with a final literal if needed.

Every passage starts empty. No original document, index or separate dictionary of phrases travels with the encoded stream. Keep the whole prefix needed to resolve references. Reset at document and trust boundaries. The implementation handles raw UTF-8, with a 64 MiB input and output limit per call. It does not support a model generating arbitrary reference IDs, truncating the start, or reusing another user's context.

## What transferred

[New projects](transfer.json) included four new codebases, a machine learning guide in five languages, and English, French and Chinese prose. We took four disjoint 3,072-character passages per file, except for two from the shorter Chinese work. The first sampling attempt stopped before scoring because that text was too short for four. We used the same 46 starts for each length, with no generated numbers. Shorter samples are nested. NFC changed none of these passages.

| Length in characters | Qwen IDs | Static IDs | Pairs IDs | Copy IDs | Copy savings | Copy speed relative to Qwen |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 3,682 | 4,008 | 3,647 | 3,458 | 6.1% | 3.1× |
| 1,024 | 14,387 | 15,422 | 12,480 | 10,605 | 26.3% | 4.1× |
| 3,072 | 42,298 | 45,872 | 35,765 | 29,605 | 30.0% | 4.3× |

At 3,072 characters both reference versions beat Qwen on 45 of 46 passages. The loss was one English README slice. Pairs saved 15.4% overall at this length. Static used 8.4% more than Qwen. Repetitive code and Markdown help the references. This small collection cannot establish a general lead.

On the longest passages the mean source bytes recovered in 416 positions were 1,715 for Qwen, 1,561 for Static, 1,979 for Pairs and 2,405 for Copy. We counted only complete UTF-8 prefixes. The [7 MiB calculation](../README.md) assumes the same hypothetical Chippytea cache for every tokenizer. This measures text capacity. Model memory, recall and latency remain unmeasured.

## First screen

We [froze](frozen.sha256) the Static and Copy implementations and [decision rule](PLAN.md) before scoring 70 passages from 14 sources. The later Pairs design used those results for development. [Raw results](fresh.json) include all slices and timings.

| Method | IDs | Mean source bytes in 416 positions | Encode MB/s | Decode MB/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 via Hugging Face | 84,528 | 1,568 | 5.94 | 41.81 |
| Same Qwen IDs via tiktoken | 84,528 | 1,568 | 24.06 | 171.24 |
| Earlier Reserve | 94,265 | 1,333 | 23.79 | 154.98 |
| Static | 79,102 | 1,575 | 116.16 | 180.14 |
| Copy | 60,147 | 2,007 | 109.90 | 190.11 |

Copy saved 28.8% and beat Qwen on all 70. Savings were 32.9% on code, 27.3% on guides, 16.1% on books and 50.6% on generated identifiers and numbers. Excluding numbers, Copy saved 24.3% and Static used 1.1% more. Copy passed both screening thresholds. An independent [Python implementation](check.py) matched all 60,147 encoded IDs, decoded text and prefix byte counts.

Pairs used 66,250 IDs and won 69 of 70. In a [separate timing](pair_speed.json) Pairs encoded at 87.65 MB/s against 21.86 for accelerated Qwen. Decoding was close at 184.70 versus 181.50. [Earlier Python validation](validation_python.json) slowed decoding. Moving that validation to C++ preserved output.

We measured warm serial calls from Python strings to lists of integers and back on an Apple M4 Max. Rates are median source MB/s in decimal units. We rotated the order over ten passes in the first screen and twelve in subsequent checks. The faster Qwen path uses its own vocabulary, split rule and NFC. It matched the local Qwen3 tokenizer exactly on every measured passage. This only tests ordinary text with the pinned Qwen file, not every Qwen release or runtime.

Initial construction in the first screen took 32 ms for Copy and 161 ms for accelerated Qwen, one observation each. The static file is 446,580 bytes. The native lookup table occupies about 4.08 MB excluding allocator overhead. The encoder also uses a 32 KiB match table and two 16-bit buffers sized to the input byte count. Decoding keeps 2 KiB of reference history. Python lists, output text and any model-side representation cost extra. Count these separately from the KV cache.

## Can a model read the compressed text?

Three small CPU classifier experiments used synthetic words. Each saw a completed prefix. None predicted a reference or ran a Chippytea checkpoint. [Methods](PROBE.md)

1. [Choose a colour](probe.json). Averaging the referenced embeddings solved 976 of 1,024 longer prompts in every seed. The other readers struggled. Training only used shorter prompts, so unseen positions confound that comparison.
2. [Read both words in either order](order.json). An average and a raw reference ID each solved zero complete reversal pairs. Rotating the second embedding solved 505, 911 and 768 of 1,024, below the required 95%. This is why we would not feed long copy IDs directly to the model.
3. [Two separate slots](two.json). The literal and compressed readers each got all 1,024 reversal pairs right in each of three seeds. Both got a two-word window and a separate prediction per slot. This deliberately makes reading the last two words simple. It establishes that the two-slot design can preserve order here. It does not show improved reasoning, generation or general language quality.

The next model test should compare literal and paired inputs on identical documents and seeds. Start with prompt compression only and ordinary answer tokens. Include the cost of resolving and embedding each pair. Measure prefill time, peak memory, exact copying, event selection, code and answer quality at equal source bytes and equal compute. Reject gains that rely on shorter prompts while losing answers.

## Rebuild

Run from the repository root using the [pilot environment](../README.md). The native module uses Apple Clang 17 and C++17. The toy readers used PyTorch 2.16.0. The runtime and tests make no model service calls.

    export TOKENIZERS_PARALLELISM=false
    py=python3
    make -C independent/tokenizer/lab
    "$py" -B -m unittest -v independent.tokenizer.lab.test_codec
    "$py" -B -m independent.tokenizer.lab.check

Use Codec(copy=True) from independent.tokenizer.lab or PairCodec from independent.tokenizer.lab.pair_speed. Encode and decode each passage separately. The CPU tests check malformed references, overlapping copies, Unicode, long repeats and state reset.

For full reproduction run build, score, probe, order, two, pair_speed and transfer as modules under independent.tokenizer.lab. These write result files locally. The new vocabulary rebuilt byte for byte. The [training manifest](training.json) covers nine public files. [First test pins](test_inputs.json) and [transfer pins](transfer_inputs.json) are separate. File paths and download locations are in [build.py](build.py), [score.py](score.py) and [transfer.py](transfer.py). Changed source hashes stop the run.

The extra ranks use translated strings from [Microsoft VS Code localization packs](https://github.com/microsoft/vscode-loc/blob/08d3d9bcc308ad3acbc578ddbf13a5e0e25567ce/LICENSE.md) under MIT, [TypeScript](https://github.com/microsoft/TypeScript/blob/v5.8.3/LICENSE.txt) under Apache 2.0 and [Go](https://github.com/golang/go/blob/go1.24.0/LICENSE) under BSD terms. The previous [source review](../README.md) still applies. This is an internal experiment. Review source permissions and notices before release.
