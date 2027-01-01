# QA Evaluation And Cost Summary

> **Historical study at `e7664ad`.** Selection used the full bandwidth allowance for text.
> Transfer time also charged fixed overhead. The [current default](../README.md) reserves
> that overhead before selection and excludes empty chunk bodies from prompt evidence.
> See [experiment commands](experiment_commands.md) for the original selection settings.

This note summarizes the post-hoc QA evaluation pass on the existing full-generation artifacts. The
main systems result remains the policy/evidence analysis; this QA pass is a diagnostic layer for
understanding answer formatting, quality retention, bytes, and latency.

## What Was Audited

The analysis uses these existing runs:

- `artifacts/batch20_offline_flan`
- `artifacts/batch20_offline_longt5`
- `artifacts/batch20_offline_t5gemma`
- `artifacts/batch20_offline_t5gemma_strict`
- `artifacts/batch20_offline_t5gemma_very_strict`
- `artifacts/batch20_offline_t5gemma_very_strict_topk20`

Generated analysis outputs:

- `artifacts/qa_eval/full_generation_existing/qa_quality_cost_summary.csv`
- `artifacts/qa_eval/full_generation_existing/qa_quality_cost_summary.md`
- `artifacts/qa_eval/full_generation_existing/qa_error_buckets.csv`
- `artifacts/qa_eval/full_generation_existing/qa_error_examples.md`

## Normalization Rules

The new QA path keeps raw metrics and normalized metrics side by side. Existing `exact_match` and
`f1` are treated as raw metrics for backward compatibility.

The normalized path is conservative:

- It applies the existing lowercase, punctuation, article, and whitespace normalization used for
  Hotpot-style scoring.
- It extracts from explicit `Answer: ...` spans and stops before repeated `Answer:` markers,
  newlines, or obvious context/question continuations.
- For yes/no gold answers, it maps only explicit leading `yes` or `no` answers to `yes` / `no`.
- It strips safe leading phrases such as `the answer is`, `answer is`, `it is`, `he is`, `she is`,
  and `they are` only at the beginning of an extracted answer span.
- It does not search for arbitrary gold substrings inside the prediction, because that would use
  oracle knowledge and inflate scores.

The normalized score should be read as format-adjusted QA, not proof of semantic correctness.

## Run-Level Summary

These averages are across the four policies in each run.

| run label | avg bytes | avg prompt tokens | avg total latency | avg generation latency | raw EM | raw F1 | normalized EM | normalized F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `flan_moderate` | 5805.062 | 511.638 | 1.355 | 1.337 | 0.362 | 0.517 | 0.362 | 0.517 |
| `longt5_moderate` | 5805.062 | 1391.225 | 2.438 | 2.381 | 0.000 | 0.023 | 0.000 | 0.023 |
| `t5gemma_moderate` | 5805.062 | 1389.325 | 27.710 | 27.619 | 0.000 | 0.081 | 0.125 | 0.288 |
| `t5gemma_strict` | 4227.312 | 1085.838 | 237.708 | 237.542 | 0.000 | 0.089 | 0.150 | 0.312 |
| `t5gemma_very_strict` | 3013.913 | 774.000 | 36.133 | 35.296 | 0.000 | 0.085 | 0.125 | 0.291 |
| `t5gemma_very_strict_top20` | 4761.988 | 1004.662 | 36.230 | 35.525 | 0.000 | 0.096 | 0.138 | 0.283 |

The important pattern is that normalization barely changes FLAN or LongT5, but it substantially
changes T5Gemma. This supports the interpretation that T5Gemma often produced answer-like text in a
format that raw exact-match scoring penalized.

## Stress-Regime T5Gemma Tradeoff

Under Stress (`very_strict`), the constrained policies sharply reduce bytes and prompt tokens. The
local prototype also shows lower end-to-end latency, mainly because shorter prompts reduce
generation time.

| policy | avg bytes | avg prompt tokens | avg total latency | avg generation latency | raw F1 | normalized F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_transfer` | 6078.800 | 1414.100 | 45.178 | 44.243 | 0.078 | 0.273 |
| `fixed_budget` | 4983.850 | 1315.000 | 44.081 | 43.181 | 0.076 | 0.274 |
| `adaptive_score_per_byte` | 482.150 | 181.350 | 27.523 | 26.768 | 0.085 | 0.232 |
| `oracle_evidence_aware` | 510.850 | 185.550 | 27.750 | 26.994 | 0.100 | 0.386 |

The oracle result is useful as an upper bound: it transfers roughly the same number of bytes as the
adaptive policy but retains higher normalized F1 on this small sample. Adaptive gets large byte and
latency savings, but it loses QA quality relative to oracle under the tightest regime.

## Failure Patterns

The compact error buckets support the following interpretation:

- FLAN is the best raw short-answer baseline. Many outputs are already short, so extraction does not
  change its metrics.
- LongT5 mostly fails by copying context or producing context-like continuations, so normalization
  does not help much.
- T5Gemma often produces useful answer text inside explanations or repeated `Answer:` spans. These
  rows frequently move from near-zero raw F1 to higher normalized F1.
- Some T5Gemma rows still remain clearly wrong or unsupported after extraction, especially when the
  constrained policy did not transfer enough evidence.

Representative examples are saved in
`artifacts/qa_eval/full_generation_existing/qa_error_examples.md`.

## Timing Interpretation

The constrained policies do reduce observed local end-to-end time in several T5Gemma settings. The
latency breakdown shows that this reduction mostly comes from lower generation latency caused by
shorter prompts, not from simulated transfer latency alone.

This is still relevant to the project framing. The original problem is a distributed RAG tradeoff
over traffic cost, evidence retention, and end-to-end latency. In this local prototype, traffic
savings and prompt-size savings are coupled: transferring fewer chunks produces shorter prompts,
which reduces local generation time. The result should be presented honestly as local prototype
latency, not as a direct measurement of network-only deployment latency.

## Reproduction Command

```bash
python -m distributed_rag.cli summarize-qa-cost \
  --run flan_moderate=artifacts/batch20_offline_flan \
  --run longt5_moderate=artifacts/batch20_offline_longt5 \
  --run t5gemma_moderate=artifacts/batch20_offline_t5gemma \
  --run t5gemma_strict=artifacts/batch20_offline_t5gemma_strict \
  --run t5gemma_very_strict=artifacts/batch20_offline_t5gemma_very_strict \
  --run t5gemma_very_strict_top20=artifacts/batch20_offline_t5gemma_very_strict_topk20 \
  --output-dir artifacts/qa_eval/full_generation_existing
```
