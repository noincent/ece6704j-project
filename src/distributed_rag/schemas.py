from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from distributed_rag.utils.text import byte_size_utf8


class Chunk(BaseModel):
    chunk_id: str
    title: str | None = None
    paragraph_index: int | None = None
    text: str
    token_count: int
    retrieval_score: float | None = None
    is_gold_support: bool | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @computed_field
    @property
    def byte_size(self) -> int:
        """Derive the serialized size from the current body, ignoring cached input sizes."""
        return byte_size_utf8(self.text)


class QueryExample(BaseModel):
    query_id: str
    question: str
    answer: str
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    supporting_facts: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class NetworkConfig(BaseModel):
    bandwidth_mbps: float = Field(gt=0, allow_inf_nan=False)
    rtt_ms: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    transfer_time_allowance_s: float = Field(default=0.5, ge=0, allow_inf_nan=False)
    payload_overhead_bytes: int = Field(default=300, ge=0)
    # The original study capped text alone but charged overhead in the latency estimate.
    budget_scope: Literal["wire", "payload"] = "wire"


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
