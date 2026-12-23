# A faster tokenizer than Qwen

23 December 2026. Research only. Reserve and all existing models stay unchanged. This plan follows development on the earlier audit, JavaScript grammar and HTTP sets. No results on the new sources have been opened.

Freeze the 55,296 static IDs and longest-match rule. In a second arm allow 10,240 contextual IDs. Each copies 2–8, 12, 16 or 24 expanded IDs at a distance of 1–1,024 in the same passage. All dictionary and history costs count. The decoder gets only the encoded ID stream. No side file, source index or cross-passage history.

Measure four groups separately. Take five evenly spaced nonoverlapping 3,072-character slices per file. Include all five languages of MDN Functions, four new code files, four historical books and a generated numeric and identifier stream. Report the totals and all group results, including losses. The first two groups share publishers or languages with previous work. Require lossless decoding across the full sample. Check Qwen's accelerated encoding against the pinned original ID by ID. Reserve 96 of 512 positions for the question, framing and answer under the prior projected KV budget. Compare complete prefix bytes. Measure speed on the same Mac, input to Python ID lists and lists back to text, serial warm passes with rotated order. Report first construction separately.

Call an encoding speed gain substantial at 2x the faster verified Qwen path. Call compression substantial at 20% fewer total IDs than Qwen, reporting any group loss. Neither result measures model speed or reasoning. The copy stream needs a model that can read references. No training on evaluation inputs. Check both paths against a second implementation and preserve the failed cases.
