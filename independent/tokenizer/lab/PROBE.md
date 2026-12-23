# Can a small reader resolve a reference?

A separate toy CPU test after the compression screen. The tokenizer ranks stay frozen. No existing model or private inputs. A list has four rows, each with a different colour and noun. A final line repeats one colour and noun. Read its colour from the final hidden state. The label is always one of eight colours. Every choice occurs earlier in the same order and wording as its repeat. This is deliberately easy when given the words.

Use matched synthetic prompts, order, initial parameters and 240 updates for each of three seeds. Compare literal IDs, opaque copy IDs, and the same compressed positions with an embedding equal to the mean of the referenced literal embeddings. None has access to the target label at inference. Count all examples, including any where the repeated words fail to compress. On held-out rows pair each target colour only with nouns it never appeared with in training. Balance target colours. Also test six rows instead of four. Report all seeds and how often the last token is a reference. The reader is a small causal classifier. It gets to read a completed prefix. It does not generate references or arbitrary text. Require at least 95% in every seed at both lengths to call the read mechanism reliable on this task.

## Order control

The first reader got 976 of 1,024 at the longer length with mean embeddings. It only saw four-row positions during training. That makes the literal and opaque losses hard to interpret. Also, a mean loses order.

Use a separate experiment. Train and test on both four and six rows. Each prompt lists a colour pair and its reverse at random positions plus distractors. End with one of the two phrases. For each prefix score both orders. Predict both words from the final hidden state. A pair counts only if all four predictions are right. Withhold cyclic neighbours among the eight colours as target pairs in training. Compare literal, opaque, mean, and a mean with the second word's embedding shifted by half a vector before pooling. Match seeds and batches. Score all generated samples, including any literal fallbacks. Report how many cases actually compress. The goal is to preserve word order with at least 95% complete pairs in every seed, including six rows. This only tests reading two-token copies, without language generation.

## Two slots

The rotation test missed the 95% target. Try a narrower reading mechanism. Split longer copies into exact two-ID copies with one literal left over for odd lengths. Give each copied ID its own half of a 32-dimensional vector. A shared readout predicts the two words separately. Compare with a literal control that sees the last two IDs through the same two slots, and an average with the same readout. These controls provide the same immediate context. This is a deliberately specialised two-word read test. It does not test masking a copy, generating one or compressing attention over general prose.

Use a new set of held-out unordered pairs (opposite colours on a ring instead of neighbours), new data and model seeds, and score both directions of each reversal. Withhold test combinations as targets. Keep both list lengths, 240 updates of 48, all cases, and the same 95% threshold on 512 pairs per length per seed. Count the compression cost on the existing 70 passages, now development data. Recheck every decoding.
