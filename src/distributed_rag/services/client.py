from __future__ import annotations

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
from distributed_rag.policies.base import payload_budget_bytes
from distributed_rag.policies.factory import build_default_policies, study_decisions
from distributed_rag.schemas import (
    Chunk,
    GenerationRequest,
    NetworkConfig,
    QueryExample,
    QueryRunResult,
    RetrieverResponse,
)
from distributed_rag.utils.io import ensure_dir, read_jsonl, write_jsonl


def _final_prompt_chunk_ids(gen_meta: dict[str, Any]) -> list[str]:
    return list(gen_meta.get("final_prompt_chunk_ids", gen_meta.get("input_chunk_ids", [])))


def _result_metadata(
    *,
    query: QueryExample,
    candidates: list[Chunk],
    decision_metadata: dict[str, Any],
    gen_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "supporting_chunk_ids": query.supporting_chunk_ids,
        "candidate_chunk_ids": [chunk.chunk_id for chunk in candidates],
        "candidate_retrieval_scores": {
            chunk.chunk_id: float(chunk.retrieval_score or 0.0) for chunk in candidates
        },
        **decision_metadata,
        **gen_meta,
    }


def run_distributed_experiment(
    queries_path: str | Path,
    retriever_url: str,
    generator_url: str,
    output_dir: str | Path,
    network: NetworkConfig,
    fixed_budget_bytes: int = 6000,
    top_k: int = 10,
    max_queries: int | None = None,
) -> Path:
    payload_budget_bytes(network)  # Reject impossible links before making any requests.
    import httpx

    output_dir = ensure_dir(output_dir)
    queries = [QueryExample.model_validate(row) for row in read_jsonl(queries_path)]
    policies = build_default_policies(fixed_budget_bytes=fixed_budget_bytes)
    results: list[dict] = []

    with httpx.Client(timeout=120.0) as client:
        for i, query in enumerate(queries):
            if max_queries is not None and i >= max_queries:
                break

            retrieval_start = time.perf_counter()
            retr_resp = client.post(
                f"{retriever_url.rstrip('/')}/retrieve",
                json={"query_id": query.query_id, "question": query.question, "top_k": top_k},
            )
            retr_resp.raise_for_status()
            retrieved = RetrieverResponse.model_validate(retr_resp.json())
            retrieval_latency = time.perf_counter() - retrieval_start

            support_ids = set(query.supporting_chunk_ids)
            candidate_chunk_ids = [chunk.chunk_id for chunk in retrieved.candidates]
            candidate_pool_recall = evidence_recall(set(candidate_chunk_ids), support_ids)
            first_gold_rank, second_gold_rank = chunk_ranks(candidate_chunk_ids, support_ids)
            both_gold_present = both_gold_chunks_in_top_k(candidate_chunk_ids, support_ids)
            query_results: list[dict[str, Any]] = []

            for decision in study_decisions(policies, retrieved.candidates, network, support_ids):
                generation_start = time.perf_counter()
                gen_resp = client.post(
                    f"{generator_url.rstrip('/')}/generate",
                    json=GenerationRequest(
                        query_id=query.query_id,
                        question=query.question,
                        selected_chunks=decision.selected_chunks,
                    ).model_dump(mode="json"),
                )
                gen_resp.raise_for_status()
                gen_data = gen_resp.json()
                gen_meta = gen_data.get("metadata", {})
                generation_latency = time.perf_counter() - generation_start

                predicted = gen_data["answer"]
                qa_details = qa_score_details(predicted, query.answer)
                selected_chunk_ids = [c.chunk_id for c in decision.selected_chunks]
                selected_set_recall = evidence_recall(set(selected_chunk_ids), support_ids)
                final_prompt_chunk_ids = _final_prompt_chunk_ids(gen_meta)
                final_prompt_recall = evidence_recall(set(final_prompt_chunk_ids), support_ids)
                final_prompt_token_counts = dict(
                    gen_meta.get("final_prompt_chunk_token_counts", {})
                )
                dropped_chunk_ids = list(gen_meta.get("dropped_chunk_ids", []))
                truncated_chunk_ids = list(gen_meta.get("truncated_chunk_ids", []))

                query_results.append(
                    QueryRunResult(
                        query_id=query.query_id,
                        question=query.question,
                        gold_answer=query.answer,
                        predicted_answer=predicted,
                        policy_name=decision.policy_name,
                        total_bytes=decision.total_bytes,
                        evidence_recall=selected_set_recall,
                        candidate_pool_evidence_recall=candidate_pool_recall,
                        selected_set_evidence_recall=selected_set_recall,
                        final_prompt_evidence_recall=final_prompt_recall,
                        first_gold_chunk_rank=first_gold_rank,
                        second_gold_chunk_rank=second_gold_rank,
                        both_gold_chunks_in_top_k=both_gold_present,
                        distractor_ratio_final_prompt=distractor_ratio(
                            final_prompt_chunk_ids,
                            support_ids,
                        ),
                        gold_evidence_token_share_final_prompt=gold_evidence_token_share(
                            final_prompt_token_counts,
                            support_ids,
                        ),
                        selected_chunk_count=len(selected_chunk_ids),
                        final_prompt_chunk_count=len(final_prompt_chunk_ids),
                        dropped_chunk_count=len(dropped_chunk_ids),
                        truncated_chunk_count=len(truncated_chunk_ids),
                        exact_match=qa_details.raw_exact_match,
                        f1=qa_details.raw_f1,
                        raw_exact_match=qa_details.raw_exact_match,
                        raw_f1=qa_details.raw_f1,
                        normalized_predicted_answer=qa_details.normalized_predicted_answer,
                        normalized_exact_match=qa_details.normalized_exact_match,
                        normalized_f1=qa_details.normalized_f1,
                        answer_extraction_method=qa_details.answer_extraction_method,
                        qa_error_bucket=qa_details.qa_error_bucket,
                        latency_s=(
                            retrieval_latency
                            + decision.estimated_transfer_time_s
                            + generation_latency
                        ),
                        transfer_latency_s=decision.estimated_transfer_time_s,
                        retrieval_latency_s=retrieval_latency,
                        generation_latency_s=generation_latency,
                        metadata=_result_metadata(
                            query=query,
                            candidates=retrieved.candidates,
                            decision_metadata={
                                "selected_chunk_ids": selected_chunk_ids,
                                "network": network.model_dump(),
                                **decision.metadata,
                            },
                            gen_meta=gen_meta,
                        ),
                    ).model_dump()
                )

            selected_sets = {
                row["policy_name"]: set(row["metadata"].get("selected_chunk_ids", []))
                for row in query_results
            }
            jaccards = pairwise_policy_jaccard(selected_sets)
            for row in query_results:
                row["metadata"]["selected_set_jaccard_vs_policy"] = jaccards.get(
                    row["policy_name"],
                    {},
                )
                results.append(row)

    out_path = Path(output_dir) / "distributed_results.jsonl"
    write_jsonl(out_path, results)
    return out_path
