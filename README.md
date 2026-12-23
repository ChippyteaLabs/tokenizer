# Chippytea tokenizer

How much more text can a language model read if it can refer back to words it has already seen?

Chippytea learns a dictionary of byte sequences from public material. Its CT02 Pairs encoder replaces two repeated tokens with a single reference to their earlier occurrence in the same passage. A small decoder reads the two tokens in order and writes ordinary tokens.

**Research prototype.** Pairs used 15.4% fewer positions than Qwen3 on 46 long passages. The [first training pilot](independent/tokenizer/pilot/REPORT.md) failed its accuracy target. Models with and without compression usually gave the same answer to two different questions. Existing Chippytea checkpoints still use their original tokenizer.

## What got faster

Warm serial encoding on an M4 Max, in decimal MB of source text per second. Each call takes a Python string and returns a list of IDs. Rates are medians of 12 rotated rounds. We checked the accelerated Qwen3 path against the Qwen3-4B tokenizer on every passage.

| Sample | Qwen3 via tiktoken | Previous Pairs | Pairs mode 1 | Mode 1 / Qwen3 |
| --- | ---: | ---: | ---: | ---: |
| Short excerpts | 23.96 | 71.15 | 103.94 | 4.34× |
| Long passages | 27.14 | 105.37 | 141.64 | 5.22× |
| Mixed set | 20.91 | 80.72 | 116.39 | 5.57× |

Mode 1 combines two passes and reuses Python integer objects. Mode 3 was slightly faster on long and mixed serial calls. We chose mode 1 for packed batches. With 32 work items it reached a median **1,944 MB/s** over 30 rounds on 696 warm strings, 2,690,508 bytes in all. Settings from 16 to 32 were within 2% of each other. This is a practical plateau on this machine. The packed path returns 16-bit buffers, skips disk reads and excludes reference resolution and model execution. Its speed cannot be compared directly with the serial table.

On the same 46 passages, a separate format called Copy saved 30.0% by referring to as many as 24 pieces at once. Only Pairs was used for the causal model pilot. These selected passages favour repeated text. We have no evidence of a general model speed or intelligence gain.

## Research record

- [Original BPE vocabulary and 7 MiB cache projection](independent/tokenizer/README.md)
- [CT02 formats, source notes, new projects and order tests](independent/tokenizer/lab/README.md)
- [Speed decision](independent/tokenizer/fast/GATE.md), [serial and batch samples](independent/tokenizer/fast/bench.json) and [worker sweep](independent/tokenizer/fast/sweep.json)
- [Frozen pilot plan](independent/tokenizer/pilot/PLAN.md), [results](independent/tokenizer/pilot/aggregate.json) and [decision](independent/tokenizer/pilot/REPORT.md)

The `.ct` and `.bin` files contain tokenizer dictionaries. The repository includes code, tests and aggregate measurements. It contains no model weights or source corpora. See [sources and notices](notices/README.md) for attribution and terms.

## Run locally

Tested with Apple Clang 17 and Python 3.14.3 on Apple silicon. From the repository root in a fresh virtual environment, run

```sh
export TOKENIZERS_PARALLELISM=false
python3 -m pip install -r independent/tokenizer/requirements.txt numpy==2.5.5 torch==2.16.0
make -C independent/tokenizer/fast PYTHON="$(command -v python3)"
python3 -B -m unittest -v independent.tokenizer.test_tokenizer independent.tokenizer.lab.test_codec independent.tokenizer.fast.test_fast independent.tokenizer.pilot.test_pilot
python3 -B -m independent.tokenizer.pilot.verify
```

The verifier rebuilds the synthetic inputs and checks the saved counts without training. To try the encoder after building, use

```python
from independent.tokenizer.fast.runtime import Tokenizer

codec = Tokenizer(mode=1, workers=32)
texts = ["Keep the order. Keep the order.", "£25.10 🐟"]
rows = codec.batch(texts, packed=True)
assert [codec.decode(memoryview(row).cast("H")) for row in rows] == texts
```

Keep each passage intact. A reference needs its earlier text. Reset at every document or trust boundary. Existing model embeddings cannot read these IDs.

For the public comparisons, fetch the two pinned baseline tokenizers and check the original counts. The scripts cache public files under ~/Library/Caches/chippytea-tokenizer and reject changed hashes.

```sh
python3 -B -m independent.tokenizer.baselines
python3 -B -m independent.tokenizer.reference
python3 -B -m independent.tokenizer.verify
python3 -B -m independent.tokenizer.lab.check
```

For a new timing run, use the modules `independent.tokenizer.fast.bench` and `independent.tokenizer.fast.sweep` in a disposable copy. They write new timing files. To repeat training there, move the copy of `independent/tokenizer/pilot/aggregate.json` aside and run `python3 -B -m independent.tokenizer.pilot.train`. The trainer checks the frozen files, refuses to overwrite results and keeps model weights in memory only. Hardware and numerical differences can change results.
