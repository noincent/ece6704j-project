# Running the HotpotQA study

These commands retain the original **payload-only** policy budgets for comparison.
The [current code](../README.md) skips empty chunk bodies when it scores prompt evidence.
For the original behavior throughout, use the original submission at `e7664ad` and its README.
To run the corrected **wire** budgets, omit each `--network-profiles-path` argument and use
different output directories. Keep each mode in a separate run set.

When comparing the two output formats, use the following mapping.

| Quantity | Study result | Comparison CLI (`--json`) |
| --- | --- | --- |
| Passage body bytes | `total_bytes` | `text_bytes` |
| Modeled bytes including one envelope | `total_bytes` + configured overhead | `total_bytes` |
| Modeled serialization time | `transfer_latency_s` in seconds | `transfer_ms` in milliseconds |

The study uses an independent 6,000-byte fixed baseline by default. The CLI gives
both policies the same budget. Historical mode also preserves the original floating-point
ordering for score per byte.

Run commands from the repository root in a fresh Python 3.11 environment.

```bash
python -m venv .venv-study
source .venv-study/bin/activate
python -m pip install -e ".[dev]"
python -m distributed_rag.cli --help
```

This path downloads HotpotQA, a sentence-transformer and a generator tokenizer.
The tokenizer may require model access. The 20-query limit applies after building the
corpus and index. Plan for substantial compute and storage even with `--skip-generation`.
The full study uses version ranges and upstream datasets, so model revisions and
environments can change results. The generated files in `artifacts/` are local.

## Policy evaluation

Build data and index:

```bash
python -m distributed_rag.cli build-corpus \
  --split validation \
  --output-dir artifacts/data

python -m distributed_rag.cli build-index \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index
```

Run the budget progression:

```bash
python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/policy_only/t5gemma_moderate_top10 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profiles-path configs/network_profiles_historical.yaml \
  --network-profile moderate \
  --top-k 10 \
  --max-queries 20 \
  --skip-generation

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

python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/policy_only/t5gemma_very_strict_top10 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profiles-path configs/network_profiles_historical.yaml \
  --network-profile very_strict \
  --top-k 10 \
  --max-queries 20 \
  --skip-generation

python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/policy_only/t5gemma_very_strict_top20 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profiles-path configs/network_profiles_historical.yaml \
  --network-profile very_strict \
  --top-k 20 \
  --max-queries 20 \
  --skip-generation
```

Create the combined budget table:

```bash
python -m distributed_rag.cli summarize-run-set \
  --run moderate_top10=artifacts/policy_only/t5gemma_moderate_top10 \
  --run strict_top10=artifacts/policy_only/t5gemma_strict_top10 \
  --run very_strict_top10=artifacts/policy_only/t5gemma_very_strict_top10 \
  --run very_strict_top20=artifacts/policy_only/t5gemma_very_strict_top20 \
  --output-dir artifacts/policy_only/summary_budget_progression
```

## Retrieval-depth sweep

Run the same `run-offline --skip-generation` command under `very_strict` with `--top-k 5`, `10`,
`20`, and `30`, writing to:

```text
artifacts/policy_only/topk_sweep_very_strict/topk5
artifacts/policy_only/topk_sweep_very_strict/topk10
artifacts/policy_only/topk_sweep_very_strict/topk20
artifacts/policy_only/topk_sweep_very_strict/topk30
```

Summarize:

```bash
python -m distributed_rag.cli summarize-run-set \
  --run topk5=artifacts/policy_only/topk_sweep_very_strict/topk5 \
  --run topk10=artifacts/policy_only/topk_sweep_very_strict/topk10 \
  --run topk20=artifacts/policy_only/topk_sweep_very_strict/topk20 \
  --run topk30=artifacts/policy_only/topk_sweep_very_strict/topk30 \
  --output-dir artifacts/policy_only/summary_topk_sweep_very_strict
```

## Figures

```bash
python -m distributed_rag.cli plot-policy-figures \
  --budget-summary-path artifacts/policy_only/summary_budget_progression/run_set_summary.csv \
  --topk-summary-path artifacts/policy_only/summary_topk_sweep_very_strict/run_set_summary.csv \
  --output-dir artifacts/policy_only/figures
```

Generated figures include policy overlap, evidence recall, candidate recall by top-k, selected recall
under stress constraints, and bytes-vs-evidence tradeoff.

## QA and cost summary

This uses existing full-generation artifacts and does not rerun large models:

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

Outputs:

- `qa_quality_cost_summary.csv`
- `qa_quality_cost_summary.md`
- `qa_error_buckets.csv`
- `qa_error_examples.md`

## Generated files

- Budget progression table: `artifacts/policy_only/summary_budget_progression/run_set_summary.md`
- Top-k sweep table: `artifacts/policy_only/summary_topk_sweep_very_strict/run_set_summary.md`
- Policy figures: `artifacts/policy_only/figures/`
- QA/cost table: `artifacts/qa_eval/full_generation_existing/qa_quality_cost_summary.md`
- QA examples: `artifacts/qa_eval/full_generation_existing/qa_error_examples.md`
