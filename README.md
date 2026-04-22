# ece6704j-project

Distributed RAG context-transfer study for ECE6704J / Advanced Computer Networks.

## Motivation

Retrieval-augmented generation is often evaluated as a model-quality problem: retrieve documents,
put them in a prompt, and measure answer quality. In a distributed setting, however, the retriever
and generator may run on different machines or services. The retrieved context itself becomes a
network payload with latency and bandwidth cost.

This project studies that transfer step directly. Instead of asking only whether retrieval helps
generation, we ask:

> Under network constraints, which retrieved context should be transferred from retriever to
> generator?

## Problem Statement

For each HotpotQA question, the system retrieves a candidate pool of paragraph chunks. A transfer
policy then decides which retrieved chunks are sent to the generator under a simulated network
regime. The experiment measures both systems cost and evidence preservation:

- How many bytes are transferred?
- How much gold supporting evidence is present before and after policy selection?
- How much evidence actually reaches the final generator prompt?
- How much distractor context is included?
- How sensitive are final QA scores to the generator and prompt format?

The goal is not to declare a single best policy. The goal is to understand when policy differences
become visible and which stage limits performance: retrieval depth, transfer selection, prompt
construction, or generation.

## System Overview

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
generator answer + metrics
```

The pipeline can run in two modes:

- Offline mode: simulates retriever, policy, transfer, prompt construction, and generation in one
  process.
- Distributed mode: runs retriever and generator as separate FastAPI services with a client
  orchestrating the policy step.

Offline mode is the main path for controlled policy experiments.

## Policies Compared

- `full_transfer`: sends all retrieved candidate chunks. This is an unconstrained upper-transfer
  baseline and intentionally ignores the network budget.
- `fixed_budget`: sends candidates in retrieval order until a fixed byte budget is reached.
- `adaptive_score_per_byte`: ranks candidates by retrieval score per byte and selects under the
  network-derived byte budget.
- `oracle_evidence_aware`: uses HotpotQA supporting evidence labels to prioritize gold chunks under
  the same network-derived byte budget. This is an offline upper bound, not a deployable policy.

## Dataset And Stack

- Dataset: HotpotQA validation questions
- Transfer unit: paragraph chunk
- Retriever: `sentence-transformers/all-MiniLM-L6-v2`
- Index: FAISS
- Main context-capacity generator diagnostic: `google/t5gemma-2b-2b-ul2-it`
- Comparison generators: `google/flan-t5-base`, `google/long-t5-tglobal-base`
- Experiment runner: Python CLI under `distributed_rag.cli`
- Services: FastAPI retriever and generator endpoints

## Key Findings So Far

The current 20-query experiments show that the network regime strongly determines whether transfer
policy effects are visible.

- Under the `moderate` profile, policies are too similar. Selected-set Jaccard overlap is around
  `0.96-0.99`, and all policies preserve roughly the same evidence. This regime is too loose for
  paragraph-sized HotpotQA chunks.
- Under `very_strict`, policy differences become visible. Adaptive and oracle policies transfer
  around `500` bytes instead of roughly `5-6 KB`, select only about two chunks, and diverge strongly
  from the unconstrained baselines.
- The oracle policy retains more gold evidence than adaptive under `very_strict`, especially with a
  larger candidate pool. This indicates that score-per-byte selection can miss useful evidence when
  the transfer budget is tight.
- Increasing the candidate pool from `top_k=10` to `top_k=20` improves candidate-pool evidence
  recall from about `0.90` to `0.95`, showing that retrieval depth is a separate bottleneck from
  transfer selection.
- T5Gemma and LongT5 reduce prompt-trimming effects compared with FLAN-T5, but QA metrics remain
  sensitive to generator behavior, prompt formatting, and answer normalization. EM/F1 are useful
  supporting metrics, but the cleaner systems signal is in evidence recall, distractor ratio, gold
  evidence token share, transferred bytes, and policy divergence.

For more detail, see [docs/results_summary.md](docs/results_summary.md).

## Repository Layout

```text
configs/                    experiment, generator, and network configs
docs/                       project notes, protocol, and results summary
scripts/                    local convenience scripts
src/distributed_rag/        source package
  data/                     HotpotQA processing
  retrieval/                embedding and FAISS indexing
  policies/                 transfer policies
  llm/                      generator abstraction and prompt budgeting
  evaluation/               offline runner and metrics
  analysis/                 result summaries, comparisons, error analysis
  services/                 FastAPI services and distributed client
tests/                      unit tests
```

Generated experiment outputs are written under `artifacts/` and are ignored by Git by default.

## Setup

Using Conda:

```bash
conda create -y -p .conda-env-fresh python=3.11
conda activate /absolute/path/to/ece6704j-project/.conda-env-fresh
pip install -e ".[dev]"
```

If Hugging Face access is unstable, set the mirror endpoint before model downloads:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

If all required models are already cached locally, offline mode avoids network checks:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

## Running Experiments

Build a HotpotQA paragraph corpus:

```bash
python -m distributed_rag.cli build-corpus \
  --split validation \
  --output-dir artifacts/data
```

Build the FAISS index:

```bash
python -m distributed_rag.cli build-index \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index
```

Run the main 20-query T5Gemma baseline under the moderate profile:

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

Run the stricter transfer regimes:

```bash
python -m distributed_rag.cli run-offline \
  --queries-path artifacts/data/hotpot_validation_queries.jsonl \
  --corpus-path artifacts/data/hotpot_validation_paragraphs.jsonl \
  --index-dir artifacts/index \
  --output-dir artifacts/runs/t5gemma_very_strict_top10 \
  --generator-config-path configs/generator_t5gemma.yaml \
  --network-profile very_strict \
  --top-k 10 \
  --max-queries 20
```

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

Summarize a run:

```bash
python -m distributed_rag.cli summarize-results \
  --results-path artifacts/runs/t5gemma_very_strict_top20
```

Run targeted error analysis:

```bash
python -m distributed_rag.cli error-analysis \
  --results-path artifacts/runs/t5gemma_very_strict_top20
```

Compare two runs:

```bash
python -m distributed_rag.cli compare-results \
  --left-results-path artifacts/runs/t5gemma_moderate_top10 \
  --right-results-path artifacts/runs/t5gemma_very_strict_top20 \
  --left-label moderate_top10 \
  --right-label very_strict_top20
```

## Artifact Layout

Typical run output:

```text
artifacts/<run_name>/
  offline_results.jsonl       per-query, per-policy records
  analysis/
    policy_summary.csv        aggregated policy table
    policy_summary.json
    error_analysis.md         targeted query buckets and sanity checks
```

Important fields in `offline_results.jsonl`:

- `candidate_pool_evidence_recall`: gold evidence recall in retriever top-k before policy selection
- `selected_set_evidence_recall`: gold evidence recall after policy selection
- `final_prompt_evidence_recall`: gold evidence recall after prompt budgeting
- `total_bytes`: bytes transferred by the policy
- `selected_chunk_count`: number of chunks selected for transfer
- `final_prompt_chunk_count`: number of chunks included in the final prompt
- `distractor_ratio_final_prompt`: fraction of final prompt chunks that are not gold evidence
- `gold_evidence_token_share_final_prompt`: share of final prompt chunk tokens from gold evidence
- `metadata.selected_set_jaccard_vs_policy`: selected-set overlap with the other policies

## Tests

```bash
pytest -q
```

## Notes

- The `oracle_evidence_aware` policy is for offline analysis only.
- `full_transfer` is an unconstrained reference point, not a network-budget-compliant policy.
- The current strongest policy-analysis setting is `very_strict` with `top_k=20`.
- QA scores should be interpreted alongside evidence and prompt-quality metrics rather than as the
  sole headline result.
