# Implementation Notes

This document records the main implementation components and the intended extension points.

## Data

- Build paragraph-level HotpotQA corpora.
- Preserve supporting-evidence annotations as stable chunk IDs.
- Write query and paragraph artifacts as JSONL files.

Key module:

- `src/distributed_rag/data/hotpotqa.py`

## Retrieval

- Encode paragraph chunks with a sentence-transformer model.
- Store embeddings in a FAISS index.
- Return top-k chunks with retrieval scores.

Key modules:

- `src/distributed_rag/retrieval/embedder.py`
- `src/distributed_rag/retrieval/index.py`
- `src/distributed_rag/retrieval/pipeline.py`

## Transfer Policies

The policy layer receives the same candidate pool and network profile for each query. Policies
return selected chunks, total bytes, estimated transfer time, and policy metadata.

Implemented policies:

- `full_transfer`
- `fixed_budget`
- `adaptive_score_per_byte`
- `oracle_evidence_aware`

Key modules:

- `src/distributed_rag/policies/`

## Generation

The generator layer supports configurable Hugging Face backends and explicit prompt budgeting.
The prompt builder records which chunks are included, dropped, or truncated before generation.

Key modules:

- `src/distributed_rag/llm/generator.py`
- `src/distributed_rag/prompts.py`

## Evaluation

Offline evaluation is the main experimental path. It records systems cost, evidence recall at
multiple stages, prompt-quality metrics, and QA scores.

Key modules:

- `src/distributed_rag/evaluation/offline_runner.py`
- `src/distributed_rag/evaluation/metrics.py`
- `src/distributed_rag/analysis/`

## Services

The distributed path keeps the retriever and generator as separate FastAPI services. This is useful
for validating the architecture, but offline mode remains the preferred path for controlled policy
experiments.

Key modules:

- `src/distributed_rag/services/retriever_service.py`
- `src/distributed_rag/services/generator_service.py`
- `src/distributed_rag/services/client.py`

## Extension Points

- Add reranking between retrieval and policy selection.
- Add profile-tied fixed-budget policies for stricter apples-to-apples network comparisons.
- Add answer extraction / normalization for verbose generators.
- Run larger query batches once the strict-regime setup is stable.
