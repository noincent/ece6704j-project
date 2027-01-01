# Experiment Protocol

> **Historical study at `e7664ad`.** Selection used the full bandwidth allowance for text.
> Transfer time also charged fixed overhead. The [current default](../README.md) reserves
> that overhead before selection and excludes empty chunk bodies from prompt evidence.
> See [experiment commands](experiment_commands.md) for the original selection settings.

The team used policy-only runs for the main systems experiments and full generation
for secondary QA and cost diagnostics.

## Primary Policy-Only Run

For each query, a policy-only run:

1. Retrieves a top-k candidate pool.
2. Measures candidate-pool evidence recall.
3. Applies each transfer policy.
4. Measures selected-set evidence recall and transferred bytes.
5. Builds the budgeted T5Gemma-tokenized prompt without decoding.
6. Measures final-prompt evidence recall, distractor ratio, gold evidence token share, prompt chunk
   counts, dropped chunks, and truncated chunks.
7. Leaves EM/F1 unavailable because generation is skipped.

Use `--skip-generation` for this path:

```bash
python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/policy_only/t5gemma_strict_top10 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profiles-path configs/network_profiles_historical.yaml \
  --network-profile strict \
  --top-k 10 \
  --max-queries 20 \
  --skip-generation
```

## Recommended Regime Progression

Use the same command shape for:

- Loose (`moderate`), `top_k=10`
- Constrained (`strict`), `top_k=10`
- Stress (`very_strict`), `top_k=10`
- Stress (`very_strict`), `top_k=20`

This progression supports the main result:

- Loose budgets collapse policies.
- Constrained budgets show intermediate separation.
- Stress budgets expose transfer-policy behavior.
- Larger top-k improves available evidence but does not remove transfer-selection loss.

## Retrieval-Depth Sweep

Run Stress (`very_strict`) with:

- `top_k=5`
- `top_k=10`
- `top_k=20`
- `top_k=30`

Summarize the sweep with:

```bash
python -m distributed_rag.cli summarize-run-set \
  --run topk5=artifacts/policy_only/topk_sweep_very_strict/topk5 \
  --run topk10=artifacts/policy_only/topk_sweep_very_strict/topk10 \
  --run topk20=artifacts/policy_only/topk_sweep_very_strict/topk20 \
  --run topk30=artifacts/policy_only/topk_sweep_very_strict/topk30 \
  --output-dir artifacts/policy_only/summary_topk_sweep_very_strict
```

## Secondary QA/Cost Analysis

Full-generation T5Gemma runs are useful for QA and latency diagnostics, but they are not the main
systems signal. Existing full-generation artifacts can be summarized without rerunning large models:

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

Read QA results cautiously:

- Raw EM/F1 are exact-match style scores and can undercount verbose correct-looking answers.
- Normalized EM/F1 use conservative answer extraction and are diagnostic, not human semantic
  judgments.
- Local end-to-end latency savings mostly come from shorter prompts reducing generation time, not
  simulated transfer latency alone.

## What To Inspect

Retrieval:

- Is candidate-pool evidence recall below 1.0?
- Are the first and second gold chunks ranked highly?
- Does increasing top-k improve candidate-pool recall?

Policy selection:

- Does selected-set evidence recall drop relative to candidate-pool recall?
- Does oracle retain more evidence than adaptive under the same budget?
- Does selected-set Jaccard decrease from Loose to Constrained to Stress regimes?
- Are constrained policies selecting meaningfully different chunks?

Prompt construction:

- Does final-prompt evidence recall drop relative to selected-set recall?
- How many selected chunks are dropped or truncated?
- Is gold evidence diluted by distractor chunks?
- Does gold evidence token share improve under stricter policies?

QA:

- Are preserved-evidence cases still failing due to generator formatting?
- Does normalization improve T5Gemma more than FLAN/LongT5?
- Is QA quality retained when bytes and prompt tokens drop?

## Recommended Tables And Figures

- Budget progression by policy: bytes, Jaccard, evidence recall, prompt tokens, distractor ratio,
  gold token share.
- Retrieval-depth sweep: candidate-pool vs selected-set vs final-prompt recall.
- Figure set from `plot-policy-figures`.
- QA/cost summary with raw and normalized EM/F1.

The most informative current systems setting is Stress (`very_strict`) with `top_k=20`, while the
clearest narrative uses the full progression from Loose to Constrained to Stress.
