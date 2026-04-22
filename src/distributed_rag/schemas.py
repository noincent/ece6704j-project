from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    chunk_id: str
    title: str | None = None
    paragraph_index: int | None = None
    text: str
    byte_size: int
    token_count: int
    retrieval_score: float | None = None
    is_gold_support: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryExample(BaseModel):
    query_id: str
    question: str
    answer: str
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    supporting_facts: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class NetworkConfig(BaseModel):
    bandwidth_mbps: float
    rtt_ms: float = 0.0
    transfer_time_allowance_s: float = 0.5
    payload_overhead_bytes: int = 300


class RetrieverResponse(BaseModel):
    query_id: str
    question: str
    candidates: list[Chunk]


class TransferDecision(BaseModel):
    policy_name: str
    selected_chunks: list[Chunk]
    total_bytes: int
    estimated_transfer_time_s: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class GenerationRequest(BaseModel):
    query_id: str
    question: str
    selected_chunks: list[Chunk]
    prompt: str | None = None


class GenerationResponse(BaseModel):
    query_id: str
    answer: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRunResult(BaseModel):
    query_id: str
    question: str
    gold_answer: str
    predicted_answer: str
    policy_name: str
    total_bytes: int
    evidence_recall: float
    candidate_pool_evidence_recall: float | None = None
    selected_set_evidence_recall: float | None = None
    final_prompt_evidence_recall: float | None = None
    first_gold_chunk_rank: int | None = None
    second_gold_chunk_rank: int | None = None
    both_gold_chunks_in_top_k: bool | None = None
    distractor_ratio_final_prompt: float | None = None
    gold_evidence_token_share_final_prompt: float | None = None
    selected_chunk_count: int | None = None
    final_prompt_chunk_count: int | None = None
    dropped_chunk_count: int | None = None
    truncated_chunk_count: int | None = None
    exact_match: float | None
    f1: float | None
    raw_exact_match: float | None = None
    raw_f1: float | None = None
    normalized_predicted_answer: str | None = None
    normalized_exact_match: float | None = None
    normalized_f1: float | None = None
    answer_extraction_method: str | None = None
    qa_error_bucket: str | None = None
    latency_s: float
    transfer_latency_s: float
    retrieval_latency_s: float
    generation_latency_s: float
    metadata: dict[str, Any] = Field(default_factory=dict)
