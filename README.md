# ece6704j-project

Distributed RAG context-transfer study for ECE6704J / Advanced Computer Networks.

## Motivation

Retrieval-augmented generation is usually framed as a model-quality problem: retrieve documents,
place them in a prompt, and measure answer quality. In a distributed deployment, the retrieved
context is also a network payload. The retriever and generator may run on different machines or
services, so every transferred chunk has bandwidth, latency, and prompt-computation cost.

This project studies that transfer step directly:

> Under network constraints, which retrieved context should be transferred from retriever to
> generator?

The goal is not to claim one universally best policy. The goal is to show when transfer policies
matter and to separate retrieval-depth limits from transfer-selection limits.

## Project Focus

The final repo is organized around two evaluation layers:

- **Primary systems layer:** policy-only evaluation of retrieval, transfer selection, prompt
  budgeting, evidence recall, distractor ratio, gold evidence token share, bytes, and policy
  divergence. This is the main project result.
- **Secondary QA layer:** full-generation T5Gemma diagnostics with raw-vs-normalized QA scoring and
  latency/byte summaries. This helps explain answer formatting and cost tradeoffs, but raw EM/F1 are
  not the headline metric.

FLAN-T5 and LongT5 are kept as earlier generator baselines/diagnostics. T5Gemma is the main
full-generation model used for the current QA/cost layer.

## Recommended Starting Points

If you only read three things:

- [docs/results_summary.md](docs/results_summary.md): compact factual systems results and tables.
- [docs/report_results_section.md](docs/report_results_section.md): report-style narrative and
  figure captions.
- [docs/qa_evaluation_summary.md](docs/qa_evaluation_summary.md): normalized QA and latency/cost
  interpretation.

Useful code/config entrypoints:

- Main CLI: `python -m distributed_rag.cli`
- Offline runner: `src/distributed_rag/evaluation/offline_runner.py`
- Transfer policies: `src/distributed_rag/policies/`
- Analysis utilities: `src/distributed_rag/analysis/`
- QA normalization: `src/distributed_rag/evaluation/qa_normalization.py`
- Network profiles: `configs/network_profiles.yaml`
- Main generator config: `configs/generator_t5gemma.yaml`

## Problem Setup

For each HotpotQA question:

1. Retrieve a top-k pool of paragraph chunks.
2. Apply a context-transfer policy under a simulated network profile.
3. Build a budgeted generator prompt.
4. Measure systems cost, evidence preservation, prompt quality, and optionally QA quality.

Evidence is measured at three stages:

- `candidate_pool_evidence_recall`: gold evidence present in retriever top-k.
- `selected_set_evidence_recall`: gold evidence preserved after policy selection.
- `final_prompt_evidence_recall`: gold evidence that reaches the final generator input.

## Architecture

```text
HotpotQA questions
        |
        v
sentence-transformer retriever + FAISS index
        |
        v
top-k paragraph candidate pool
        |
        v
context-transfer policy
        |
        v
budgeted generator prompt
        |
        v
systems/evidence metrics and optional answer generation
```

The repo supports:

- Offline experiments in one process, which are the main path for controlled policy analysis.
- A distributed prototype with FastAPI retriever/generator services, kept to validate the original
  architecture.

## Policies

- `full_transfer`: sends all retrieved chunks. This is an unconstrained reference and intentionally
  does not obey the network budget.
- `fixed_budget`: sends chunks in retrieval order up to a fixed byte budget.
- `adaptive_score_per_byte`: selects chunks by retrieval score per byte under the network-derived
  byte budget.
- `oracle_evidence_aware`: uses HotpotQA supporting-evidence labels as an offline upper bound.

## Dataset, Models, And Regimes

- Dataset: HotpotQA validation subset
- Transfer unit: paragraph chunk
- Retriever: `sentence-transformers/all-MiniLM-L6-v2`
- Index: FAISS
- Main prompt/full-generation diagnostic: `google/t5gemma-2b-2b-ul2-it`
- Background generator baselines: `google/flan-t5-base`, `google/long-t5-tglobal-base`

Network regimes:

- Loose (`moderate`): too loose for paragraph-level HotpotQA; policies mostly collapse.
- Constrained (`strict`): intermediate separation.
- Stress (`very_strict`): transfer-policy behavior becomes clearly visible.

## Main Result Story

The current 20-query results support this systems story:

- Loose (`moderate`) budgets are too permissive. Policies select nearly the same chunks, selected-set
  Jaccard is about `0.96-0.99`, and evidence recall stays at `0.90`.
- Constrained (`strict`) budgets create intermediate separation. Adaptive transfers about `2852`
  bytes and selected/final evidence recall drops to `0.85`, while oracle keeps `0.90`.
- Stress (`very_strict`) budgets reveal the transfer-policy bottleneck. Adaptive and oracle transfer
  about `500` bytes and select about two chunks, but oracle preserves more evidence and cleaner
  prompts.
- Increasing `top_k` from `10` to `20` raises candidate-pool evidence recall from `0.90` to `0.95`,
  but tight transfer policies still lose evidence downstream. Retrieval depth and transfer
  selection are separate bottlenecks.

QA should be treated as secondary. T5Gemma full-generation outputs often contain useful answer text
inside verbose or repeated completions; conservative answer extraction improves normalized QA scores,
but this is a diagnostic rather than proof of semantic correctness.

## Repository Layout

```text
configs/                    generator and network configs
docs/                       handoff, result summaries, and report notes
scripts/                    local convenience scripts
src/distributed_rag/        source package
  data/                     HotpotQA processing
  retrieval/                embedding and FAISS indexing
  policies/                 context-transfer policies
  llm/                      generator abstraction and prompt budgeting
  evaluation/               offline runner, metrics, QA normalization
  analysis/                 summaries, run-set tables, figures, QA/cost analysis
  services/                 FastAPI services and distributed client
tests/                      unit tests
```

Generated outputs live under `artifacts/` and are ignored by Git. The docs include the
submission-ready numbers so the main findings remain visible without committing local artifacts.

## Setup

```bash
conda create -y -p .conda-env-fresh python=3.11
conda activate /absolute/path/to/ece6704j-project/.conda-env-fresh
pip install -e ".[dev]"
```

If Hugging Face access is unstable:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

If models are already cached:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Reproduce The Main Policy-Only Results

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

## Reproduce The Retrieval-Depth Sweep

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

## Generate Figures

```bash
python -m distributed_rag.cli plot-policy-figures \
  --budget-summary-path artifacts/policy_only/summary_budget_progression/run_set_summary.csv \
  --topk-summary-path artifacts/policy_only/summary_topk_sweep_very_strict/run_set_summary.csv \
  --output-dir artifacts/policy_only/figures
```

Generated figures include policy overlap, evidence recall, candidate recall by top-k, selected recall
under stress constraints, and bytes-vs-evidence tradeoff.

## Reproduce The QA/Cost Summary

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

## Main Artifact Locations

- Budget progression table: `artifacts/policy_only/summary_budget_progression/run_set_summary.md`
- Top-k sweep table: `artifacts/policy_only/summary_topk_sweep_very_strict/run_set_summary.md`
- Policy figures: `artifacts/policy_only/figures/`
- QA/cost table: `artifacts/qa_eval/full_generation_existing/qa_quality_cost_summary.md`
- QA examples: `artifacts/qa_eval/full_generation_existing/qa_error_examples.md`

## Tests

```bash
pytest -q
```

## Notes

- `oracle_evidence_aware` is an offline upper bound, not a deployable policy.
- `full_transfer` is an unconstrained reference, not a budget-compliant policy.
- Stress (`very_strict`) is a diagnostic regime for this dataset/chunking setup, not a universal
  deployment claim.
- Raw EM/F1 are useful but noisy; the main systems evidence is policy divergence, evidence recall,
  prompt quality, and transferred bytes.
