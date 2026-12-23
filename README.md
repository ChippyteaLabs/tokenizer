<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.png">
  <img src="assets/header-light.png" width="100%" alt="Chippytea Tokenizer — Liverpool’s waterfront reflected in the Mersey as a shoal of chips">
</picture>

<p align="center">
  <a href="#try-it">Try it</a> &nbsp; · &nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp; · &nbsp;
  <a href="#training-pilot">Training pilot</a> &nbsp; · &nbsp;
  <a href="#reproduce-the-results">Reproduce the results</a> &nbsp; · &nbsp;
  <a href="https://chippytea.com">Chippytea Labs</a>
</p>

**A tokenizer that remembers repeated text within a passage.** When it sees the same two tokens again, it can store one reference to the earlier pair. Decoding restores the original bytes, including spaces, punctuation and line breaks.

On 46 passages of 3,072 characters each, Chippytea Pairs used **15.4% fewer positions** than Qwen3. The encoder is fast, but our first small models struggled to answer questions about the text. This is a research prototype.

## Try it

We tested on Apple silicon with Python 3.14.3 and Apple Clang 17. Run these commands from the repository root. The tokenizer uses a bundled dictionary and runs locally.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r independent/tokenizer/requirements.txt
make -C independent/tokenizer/fast PYTHON="$(command -v python)"
```

```python
from independent.tokenizer.fast.runtime import Tokenizer
from independent.tokenizer.lab import Codec

text = "Fish & chips. Fish & chips."
plain = Codec()
pairs = Tokenizer()
ids = pairs.encode(text)

print(len(plain.encode(text)), len(ids))  # 10 8
assert pairs.decode(ids) == text
```

The first **Fish & chips** takes four tokens. The second takes two references. Each points five tokens back in the expanded text. The punctuation takes the remaining two positions.

<details>
<summary>See the exact tokens and references</summary>

| Text | Literal IDs | Pairs IDs |
| --- | --- | --- |
| First `Fish & chips` | `30679 4778 577 3299` | `30679 4778 577 3299` |
| Full stop and space | `43028` | `43028` |
| Second `Fish & chips` | `30679 4778 577 3299` | `55300 55300` |
| Final full stop | `16` | `16` |

The first `55300` restores `Fish` and ` &`. The second restores ` ch` and `ips`. The reference is relative, so its source moves forward as the decoder writes each pair.

CT02 has 55,296 literal and control IDs plus 1,024 reference IDs. A reference can reach back up to 1,024 expanded tokens. The encoder learns its dictionary from [public material](notices/README.md). It checks each match against the actual earlier IDs.

</details>

<details>
<summary>Encode a batch as packed 16-bit IDs</summary>

```python
from independent.tokenizer.fast.runtime import Tokenizer

codec = Tokenizer(mode=1, workers=32)
texts = ["Keep the order. Keep the order.", "£25.10 🐟"]
rows = codec.batch(texts, packed=True)
assert [codec.decode(memoryview(row).cast("H")) for row in rows] == texts
```

Each passage starts with empty history. Keep its prefix intact so later references can resolve. Encode separate documents and users independently. Existing Chippytea checkpoints use a different vocabulary.

</details>

## Benchmarks

### How much fits?

We used the same 46 starts in code, guides and prose at three lengths. The shorter excerpts are prefixes of the longer ones. Repeated text gives Pairs more opportunities to save space.

| Characters per passage | Qwen3 IDs | Pairs IDs | Fewer positions |
| ---: | ---: | ---: | ---: |
| 256 | 3,682 | 3,647 | 1.0% |
| 1,024 | 14,387 | 12,480 | 13.3% |
| 3,072 | 42,298 | 35,765 | **15.4%** |

Without references, our static dictionary used 8.4% more positions than Qwen3 on the longest passages. A separate format called Copy saved 30.0% by referring to as many as 24 pieces at once. Only Pairs went into the training pilot.

[How the formats work](independent/tokenizer/lab/README.md) · [Passage results](independent/tokenizer/lab/transfer.json) · [Earlier 7 MiB cache study](independent/tokenizer/README.md)

### How fast is encoding?

Median MB of input per second on an M4 Max, over 12 warm rounds. Each serial call took a Python string and returned a list of IDs. We rotated the order and checked the accelerated Qwen3 implementation against the Qwen3-4B tokenizer on every passage.

| Sample | Qwen3 via tiktoken | Previous Pairs | Pairs mode 1 | Speedup over Qwen3 |
| --- | ---: | ---: | ---: | ---: |
| Short excerpts | 23.96 | 71.15 | 103.94 | **4.34×** |
| Long passages | 27.14 | 105.37 | 141.64 | **5.22×** |
| Mixed set | 20.91 | 80.72 | 116.39 | **5.57×** |

**Packed batches** reached a median 1,944 MB/s over 30 rounds on 696 warm strings. Mode 1 combines two passes. We chose it for batches with 32 work items. Settings from 16 to 32 were within 2% of each other. Mode 3 was slightly faster on long and mixed serial calls.

Packed throughput measures a different operation. It uses parallel workers and returns 16-bit buffers. It excludes disk reads, resolving references and running a model. These timings tell us how fast we can prepare text. We have yet to establish a speedup in model inference.

[Timing method](independent/tokenizer/fast/GATE.md) · [Raw samples](independent/tokenizer/fast/bench.json) · [Worker sweep](independent/tokenizer/fast/sweep.json)

## Training pilot

We trained three pairs of small models from scratch. Each pair started with identical weights and saw the same generated examples in the same order. We asked two questions about each story. A model had to answer both correctly and stop.

**Both approaches missed the 75% target.** On new wording, the compressed models solved 3 of 1,728 story trials and the literal controls solved 5. Both usually repeated the same answer when the question changed. The encoded questions were distinct in every case.

We kept the original Chippytea tokenizer. The pilot provides too little evidence to tell whether compression preserves answer quality.

[Plan](independent/tokenizer/pilot/PLAN.md) · [Full report](independent/tokenizer/pilot/REPORT.md) · [Aggregate results](independent/tokenizer/pilot/aggregate.json)

## Reproduce the results

The repository includes tokenizer dictionaries, code and aggregate measurements. It contains no model weights or source corpora.

<details>
<summary>Run all 20 tests and check the saved pilot results</summary>

After the [local build](#try-it), install the model test dependencies. The verifier rebuilds the generated inputs and checks the counts without training.

```sh
export TOKENIZERS_PARALLELISM=false
python -m pip install numpy==2.5.5 torch==2.16.0
python -B -m unittest -v independent.tokenizer.test_tokenizer \
  independent.tokenizer.lab.test_codec independent.tokenizer.fast.test_fast \
  independent.tokenizer.pilot.test_pilot
python -B -m independent.tokenizer.pilot.verify
```

</details>

<details>
<summary>Check public baselines, rerun timings or repeat the pilot</summary>

These scripts download public inputs to `~/Library/Caches/chippytea-tokenizer` and reject changed hashes.

```sh
python -B -m independent.tokenizer.baselines
python -B -m independent.tokenizer.reference
python -B -m independent.tokenizer.verify
python -B -m independent.tokenizer.lab.check
```

For new timings, run `python -B -m independent.tokenizer.fast.bench` and `python -B -m independent.tokenizer.fast.sweep` in a disposable copy. They replace the timing files.

To repeat training there, move the copy of `independent/tokenizer/pilot/aggregate.json` aside and run `python -B -m independent.tokenizer.pilot.train`. The trainer checks the frozen files, refuses to overwrite results and keeps weights in memory. Hardware and numerical differences can change results.

</details>

---

Built in Liverpool by [Chippytea Labs](https://chippytea.com) · [Sources and notices](notices/README.md)
