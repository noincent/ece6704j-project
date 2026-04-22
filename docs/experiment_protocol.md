# Experiment Protocol

## Minimum Viable Run

For each query:

1. Retrieve a top-k candidate pool.
2. Measure candidate-pool evidence recall.
3. Apply each transfer policy.
4. Measure selected-set evidence recall and bytes transferred.
5. Build the budgeted generator prompt.
6. Measure final-prompt evidence recall, distractor ratio, and gold evidence token share.
7. Generate an answer and compute EM/F1.

## Recommended Baselines

Use `T5Gemma` for the main context-capacity diagnostic:

```bash
python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/runs/t5gemma_moderate_top10 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profile moderate \
  --top-k 10 \
  --max-queries 20
```

The key stress-test regime is `very_strict`:

```bash
python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/runs/t5gemma_very_strict_top20 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profile very_strict \
  --top-k 20 \
  --max-queries 20
```

## What To Inspect

### Retrieval

- Is candidate-pool evidence recall below 1.0?
- Are the first and second gold chunks ranked highly?
- Does increasing top-k improve candidate-pool recall?

### Policy Selection

- Does selected-set evidence recall drop relative to candidate-pool recall?
- Does oracle retain more evidence than adaptive under the same budget?
- Does selected-set Jaccard decrease under stricter network profiles?
- Are adaptive and fixed-budget actually selecting different chunks?

### Prompt Construction

- Does final-prompt evidence recall drop relative to selected-set recall?
- How many selected chunks are dropped or truncated?
- Is gold evidence diluted by distractor chunks?
- Does gold evidence token share improve under stricter policies?

### QA

- Do preserved-evidence cases still fail due to generator formatting?
- Are EM/F1 changes consistent with evidence retention, or mostly model-specific?
- Are generated answers too verbose for exact-match scoring?

## Recommended Tables

1. Policy vs transferred bytes.
2. Policy vs candidate / selected / final-prompt evidence recall.
3. Policy vs selected-set Jaccard.
4. Policy vs selected/final prompt chunk counts.
5. Policy vs distractor ratio and gold evidence token share.
6. Policy vs EM/F1 as secondary QA metrics.

## Current Best Analysis Regime

The most informative current setting is:

- generator: `google/t5gemma-2b-2b-ul2-it`
- network profile: `very_strict`
- retrieval depth: `top_k=20`
- query count: at least 20 for smoke analysis, larger for final plots

This setting makes policy differences visible while still separating retrieval-depth limitations from
transfer-selection limitations.
