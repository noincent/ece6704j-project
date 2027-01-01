from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from distributed_rag.evaluation.metrics import (
    both_gold_chunks_in_top_k,
    chunk_ranks,
    distractor_ratio,
    evidence_recall,
    gold_evidence_token_share,
    pairwise_policy_jaccard,
    qa_score_details,
)
from distributed_rag.llm.generator import Generator, PromptBudgeter
from distributed_rag.policies.base import payload_budget_bytes
from distributed_rag.policies.factory import build_default_policies, study_decisions
from distributed_rag.retrieval.embedder import Embedder
from distributed_rag.retrieval.index import FaissRetriever
from distributed_rag.schemas import Chunk, NetworkConfig, QueryExample, QueryRunResult
from distributed_rag.utils.io import ensure_dir, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)


def _final_prompt_chunk_ids(gen_meta: dict[str, Any]) -> list[str]:
    return list(gen_meta.get("final_prompt_chunk_ids", gen_meta.get("input_chunk_ids", [])))


def _policy_result_metadata(
    *,
    query: QueryExample,
    candidates: list[Chunk],
    transfer_decision_metadata: dict[str, Any],
    gen_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "supporting_chunk_ids": query.supporting_chunk_ids,
        "candidate_chunk_ids": [chunk.chunk_id for chunk in candidates],
        "candidate_retrieval_scores": {
            chunk.chunk_id: float(chunk.retrieval_score or 0.0) for chunk in candidates
        },
        **transfer_decision_metadata,
        **gen_meta,
    }


def run_offline_experiment(
    queries_path: str | Path,
    corpus_path: str | Path,
    index_dir: str | Path,
    output_dir: str | Path,
    embedding_model: str,
    generator_model: str,
    generator_backend: str | None = None,
    generator_max_input_tokens: int | None = None,
    generator_max_new_tokens: int = 64,
    skip_generation: bool = False,
    top_k: int = 10,
    fixed_budget_bytes: int = 6000,
    network: NetworkConfig | None = None,
    max_queries: int | None = None,
) -> Path:
    network = network or NetworkConfig(bandwidth_mbps=20, rtt_ms=50, transfer_time_allowance_s=0.5)
    payload_budget_bytes(network)  # Reject impossible links before loading models.
    output_dir = ensure_dir(output_dir)

    embedder = Embedder(embedding_model)
    retriever = FaissRetriever.from_paths(index_dir=index_dir, corpus_path=corpus_path)
    generator: Generator | None = None
    prompt_budgeter: PromptBudgeter | None = None
    if skip_generation:
        prompt_budgeter = PromptBudgeter(
            generator_model,
            backend_name=generator_backend,
            max_input_tokens=generator_max_input_tokens,
        )
    else:
        generator = Generator(
            generator_model,
            backend_name=generator_backend,
            max_input_tokens=generator_max_input_tokens,
            max_new_tokens=generator_max_new_tokens,
        )
    policies = build_default_policies(fixed_budget_bytes=fixed_budget_bytes)

    rows = list(read_jsonl(queries_path))
    results: list[dict[str, Any]] = []
    out_path = Path(output_dir) / "offline_results.jsonl"

    for i, row in enumerate(rows):
        if max_queries is not None and i >= max_queries:
            break

        query = QueryExample.model_validate(row)
        retrieval_start = time.perf_counter()
        q_emb = embedder.encode([query.question])[0]
        candidates = retriever.search(q_emb, top_k=top_k)
        retrieval_latency = time.perf_counter() - retrieval_start

        support_ids = set(query.supporting_chunk_ids)
        candidate_chunk_ids = [chunk.chunk_id for chunk in candidates]
        candidate_pool_recall = evidence_recall(set(candidate_chunk_ids), support_ids)
        first_gold_rank, second_gold_rank = chunk_ranks(candidate_chunk_ids, support_ids)
        both_gold_present = both_gold_chunks_in_top_k(candidate_chunk_ids, support_ids)
        query_results: list[dict[str, Any]] = []

        for transfer_decision in study_decisions(policies, candidates, network, support_ids):
            if skip_generation:
                if prompt_budgeter is None:
                    raise RuntimeError("Prompt budgeter was not initialized")
                predicted = ""
                gen_meta = prompt_budgeter.build_metadata(
                    question=query.question,
                    chunks=transfer_decision.selected_chunks,
                )
                generation_latency = 0.0
            else:
                if generator is None:
                    raise RuntimeError("Generator was not initialized")
                generation_start = time.perf_counter()
                predicted, gen_meta = generator.generate(
                    question=query.question,
                    chunks=transfer_decision.selected_chunks,
                )
                generation_latency = time.perf_counter() - generation_start

            selected_chunk_ids = [c.chunk_id for c in transfer_decision.selected_chunks]
            selected_set_recall = evidence_recall(
                selected_chunk_ids={c.chunk_id for c in transfer_decision.selected_chunks},
                supporting_chunk_ids=support_ids,
            )
            final_prompt_chunk_ids = _final_prompt_chunk_ids(gen_meta)
            final_prompt_recall = evidence_recall(set(final_prompt_chunk_ids), support_ids)
            qa_details = None if skip_generation else qa_score_details(predicted, query.answer)
            em = None if qa_details is None else qa_details.raw_exact_match
            f1 = None if qa_details is None else qa_details.raw_f1
            final_prompt_token_counts = dict(gen_meta.get("final_prompt_chunk_token_counts", {}))
            dropped_chunk_ids = list(gen_meta.get("dropped_chunk_ids", []))
            truncated_chunk_ids = list(gen_meta.get("truncated_chunk_ids", []))

            result = QueryRunResult(
                query_id=query.query_id,
                question=query.question,
                gold_answer=query.answer,
                predicted_answer=predicted,
                policy_name=transfer_decision.policy_name,
                total_bytes=transfer_decision.total_bytes,
                evidence_recall=selected_set_recall,
                candidate_pool_evidence_recall=candidate_pool_recall,
                selected_set_evidence_recall=selected_set_recall,
                final_prompt_evidence_recall=final_prompt_recall,
                first_gold_chunk_rank=first_gold_rank,
                second_gold_chunk_rank=second_gold_rank,
                both_gold_chunks_in_top_k=both_gold_present,
                distractor_ratio_final_prompt=distractor_ratio(final_prompt_chunk_ids, support_ids),
                gold_evidence_token_share_final_prompt=gold_evidence_token_share(
                    final_prompt_token_counts,
                    support_ids,
                ),
                selected_chunk_count=len(selected_chunk_ids),
                final_prompt_chunk_count=len(final_prompt_chunk_ids),
                dropped_chunk_count=len(dropped_chunk_ids),
                truncated_chunk_count=len(truncated_chunk_ids),
                exact_match=em,
                f1=f1,
                raw_exact_match=None if qa_details is None else qa_details.raw_exact_match,
                raw_f1=None if qa_details is None else qa_details.raw_f1,
                normalized_predicted_answer=(
                    None if qa_details is None else qa_details.normalized_predicted_answer
                ),
                normalized_exact_match=(
                    None if qa_details is None else qa_details.normalized_exact_match
                ),
                normalized_f1=None if qa_details is None else qa_details.normalized_f1,
                answer_extraction_method=(
                    None if qa_details is None else qa_details.answer_extraction_method
                ),
                qa_error_bucket=None if qa_details is None else qa_details.qa_error_bucket,
                latency_s=(
                    retrieval_latency
                    + transfer_decision.estimated_transfer_time_s
                    + generation_latency
                ),
                transfer_latency_s=transfer_decision.estimated_transfer_time_s,
                retrieval_latency_s=retrieval_latency,
                generation_latency_s=generation_latency,
                metadata=_policy_result_metadata(
                    query=query,
                    candidates=candidates,
                    transfer_decision_metadata={
                        "selected_chunk_ids": selected_chunk_ids,
                        "network": network.model_dump(),
                        **transfer_decision.metadata,
                    },
                    gen_meta=gen_meta,
                ),
            )
            query_results.append(result.model_dump())

        selected_sets = {
            row["policy_name"]: set(row["metadata"].get("selected_chunk_ids", []))
            for row in query_results
        }
        jaccards = pairwise_policy_jaccard(selected_sets)
        for row in query_results:
            row["metadata"]["selected_set_jaccard_vs_policy"] = jaccards.get(row["policy_name"], {})
            results.append(row)
        # Checkpoint after each query so long local model runs survive sleep/interruption.
        write_jsonl(out_path, results)

    write_jsonl(out_path, results)
    logger.info("Wrote %s", out_path)
    return out_path
