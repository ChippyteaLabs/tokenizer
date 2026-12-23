# CT02 Pairs training result

**Hold.** Across three seeds the compressed models answered both questions correctly on 3 of 1,728 reworded story trials (0.17%). The literal controls solved 5 (0.29%). The [plan](PLAN.md) required at least 75% for Pairs on each test. Both approaches scored too close to zero to judge whether compression preserves useful model quality.

## What happened

Each story has two questions with different correct answers. Every answer must include the right sign, digit and stop. Both questions must pass. The three seeds reused the same 576 stories per test. The table counts story trials across seeds, so there are 576 distinct stories per row.

| Test | Prompt positions saved | Literal | Pairs | Pairs minus literal, points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| New wording and facts, primary | 6.24% | 5/1,728 | 3/1,728 | −0.12 | −0.46 to +0.17 |
| New facts, familiar wording | 8.74% | 4/1,728 | 8/1,728 | +0.23 | −0.12 to +0.58 |

Intervals resample stories within each family, keeping seeds together. They condition on these seeds and templates. Both tests passed the savings and relative loss rules. Both failed the absolute accuracy rule. The two tests use different facts, so a difference between them cannot be attributed to wording alone.

**The question changed and the answer usually stayed the same.** On familiar wording, Pairs repeated its reply on 1,711 of 1,728 trials. The control did so on 1,708. Pairs got 1,643 of 3,456 individual answers right and made no stop errors, yet solved only eight complete trials. A model that always copies one of the two values can get half the answers right and never solve a pair.

A [post-run check](verify.py) rebuilt all 11,904 prompts. Every pair still had two distinct model inputs after resolving references in both formats. No two prompts collapsed to the same input across the study. This rules out a lost distinction at encoding on these examples. It leaves open why the models ignored the query. The next useful control is a literal model that reliably selects different values when only the query changes. Establish that on development data before spending more on compression. Use fresh stories for confirmation.

## Every run

Each test has 192 record, 192 change and 192 order stories. The three counts follow that order. Same counts identical generated triples per 576 stories. Stop errors and correct singles count answers per 1,152 prompts.

| Test | Seed | Input | Record / change / order | Complete | Correct singles | Same | Stop errors |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Wording | 3401 | Literal | 2 / 0 / 3 | 5 | 330 | 470 | 134 |
| Wording | 3401 | Pairs | 0 / 1 / 0 | 1 | 122 | 486 | 156 |
| Wording | 3402 | Literal | 0 / 0 / 0 | 0 | 0 | 528 | 792 |
| Wording | 3402 | Pairs | 0 / 0 / 0 | 0 | 5 | 465 | 79 |
| Wording | 3403 | Literal | 0 / 0 / 0 | 0 | 30 | 450 | 182 |
| Wording | 3403 | Pairs | 1 / 0 / 1 | 2 | 392 | 519 | 111 |
| Facts | 3401 | Literal | 2 / 1 / 0 | 3 | 435 | 559 | 0 |
| Facts | 3401 | Pairs | 0 / 0 / 1 | 1 | 506 | 567 | 0 |
| Facts | 3402 | Literal | 1 / 0 / 0 | 1 | 564 | 573 | 0 |
| Facts | 3402 | Pairs | 3 / 2 / 2 | 7 | 571 | 568 | 0 |
| Facts | 3403 | Literal | 0 / 0 / 0 | 0 | 566 | 576 | 0 |
| Facts | 3403 | Pairs | 0 / 0 / 0 | 0 | 566 | 576 | 0 |

For seeds 3401, 3402 and 3403, Pairs alone won 1, 0 and 2 reworded stories and lost 5, 0 and 0. On familiar wording it won 1, 7 and 0 and lost 3, 1 and 0.

## Training and cost

Each 2,943,696-parameter decoder started from random weights. Both inputs used the same ordered two-slot window. We matched initial weights and example order within each seed. Each run saw 9,600 generated prompts three times over 600 updates. All models passed finite checks and reloaded in memory with identical weight hashes. No weights were retained.

| Split | Prompts with references | Literal positions | Pairs positions | Packed encoding | Resolve, literal and checks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 9,600/9,600 | 234,088 | 213,242 | 2.29 ms | 179.27 ms |
| Facts | 1,152/1,152 | 26,558 | 24,238 | 0.28 ms | 17.39 ms |
| Wording | 1,095/1,152 | 32,236 | 30,226 | 0.24 ms | 19.69 ms |

Prompt counts exclude boundary positions. Padded training used 1,036,800 positions per literal run and 979,200 per Pairs run, a 5.56% reduction. All evaluation lengths occurred in training for each arm. Every prompt was scored, including 57 with no references.

| Seed | Input | Tensor setup, s | Training, s | Both evaluations, s |
| ---: | --- | ---: | ---: | ---: |
| 3401 | Literal | 1.300 | 4.337 | 0.111 |
| 3401 | Pairs | 0.118 | 3.464 | 0.111 |
| 3402 | Pairs | 0.118 | 3.152 | 0.088 |
| 3402 | Literal | 0.121 | 3.344 | 0.083 |
| 3403 | Literal | 0.123 | 3.566 | 0.169 |
| 3403 | Pairs | 0.119 | 3.635 | 0.109 |

The local MPS run took 25.27 seconds including 0.316 seconds of shared preparation. The first run includes startup overhead. Three short runs per arm cannot establish a model speedup. No cloud worker was used. The pilot did not evaluate production Chippytea, Glimmer or calculator performance.

[Aggregate metrics and hashes](aggregate.json) · [Frozen inputs](frozen.sha256) · [Training code](train.py)
