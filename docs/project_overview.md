# Project Overview

This is a short technical orientation for teammates. The final result narrative lives in
`docs/results_summary.md` and `docs/report_results_section.md`.

## Core Question

This project studies distributed retrieval-augmented generation as a networked systems problem.
The retriever and generator are treated as separate components, and retrieved context is modeled as
a payload with bandwidth and latency cost.

The central question is:

> Under network constraints, which retrieved context should be transferred from retriever to
> generator?

## Pipeline

1. Convert HotpotQA examples into paragraph-level chunks.
2. Embed chunks with a sentence-transformer model.
3. Build a FAISS index for retrieval.
4. Retrieve a top-k candidate pool for each question.
5. Apply a context-transfer policy.
6. Build a budgeted generator prompt.
7. Record systems, evidence, prompt-quality, and optional QA metrics.

Policy-only evaluation skips generator decoding and is the primary systems-analysis path. Full
generation is used as a secondary QA/cost diagnostic.

## Transfer Policies

- `full_transfer`: sends all retrieved chunks and serves as an unconstrained transfer reference.
- `fixed_budget`: sends chunks in retrieval order under a fixed byte budget.
- `adaptive_score_per_byte`: selects chunks by retrieval score per byte under a network-derived
  budget.
- `oracle_evidence_aware`: uses gold supporting-evidence labels as an offline upper bound.

## Main Metrics

Evidence is measured at three stages:

- `candidate_pool_evidence_recall`: evidence available in retriever top-k
- `selected_set_evidence_recall`: evidence preserved by the transfer policy
- `final_prompt_evidence_recall`: evidence that reaches the generator prompt

The analysis also tracks:

- transferred bytes
- selected-set Jaccard overlap across policies
- selected and final prompt chunk counts
- dropped and truncated chunks
- distractor ratio in the final prompt
- gold evidence token share in the final prompt
- raw and normalized EM/F1 as supporting QA metrics

## Original 20-question study

These findings use the historical text-only allowance at `e7664ad`. The
[comparison CLI](../README.md) reserves overhead first and gives retrieval order
the same budget as score per byte. The original study used a separate fixed cap.

- Loose (`moderate`) is too loose for paragraph-level HotpotQA chunks; policies select nearly
  identical context.
- Constrained (`strict`) provides intermediate separation.
- Stress (`very_strict`) forces policies to diverge and exposes transfer-selection bottlenecks.
- `top_k=20` improves candidate-pool recall compared with `top_k=10`, which helps separate
  retrieval-depth effects from transfer-policy effects.
- QA scores should be interpreted carefully. The repo now includes conservative answer extraction
  and raw-vs-normalized QA summaries, but QA remains secondary to the systems evidence.

See the [study tables](results_summary.md) for the original results and interpretation.
