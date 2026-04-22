from distributed_rag.policies.adaptive import AdaptiveScorePerBytePolicy
from distributed_rag.policies.fixed_budget import FixedBudgetPolicy
from distributed_rag.policies.full import FullTransferPolicy
from distributed_rag.policies.oracle import OracleEvidenceAwarePolicy
from distributed_rag.schemas import Chunk, NetworkConfig


def make_chunk(chunk_id: str, size: int, score: float) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=f"text-{chunk_id}",
        byte_size=size,
        token_count=max(1, size // 4),
        retrieval_score=score,
    )


def test_full_transfer_sends_all():
    chunks = [make_chunk("a", 100, 1.0), make_chunk("b", 200, 0.5)]
    policy = FullTransferPolicy()
    decision = policy.select(chunks, NetworkConfig(bandwidth_mbps=10))
    assert len(decision.selected_chunks) == 2
    assert decision.total_bytes == 300


def test_fixed_budget_respects_budget():
    chunks = [make_chunk("a", 100, 1.0), make_chunk("b", 200, 0.5)]
    policy = FixedBudgetPolicy(budget_bytes=150)
    decision = policy.select(chunks, NetworkConfig(bandwidth_mbps=10))
    assert [c.chunk_id for c in decision.selected_chunks] == ["a"]
    assert decision.total_bytes == 100


def test_adaptive_prefers_higher_score_per_byte():
    chunks = [make_chunk("a", 1000, 10.0), make_chunk("b", 100, 5.0)]
    policy = AdaptiveScorePerBytePolicy()
    decision = policy.select(
        chunks,
        NetworkConfig(bandwidth_mbps=0.01, transfer_time_allowance_s=0.1),
    )
    assert decision.selected_chunks
    assert decision.selected_chunks[0].chunk_id == "b"


def test_oracle_prioritizes_gold_support():
    chunks = [make_chunk("a", 100, 0.1), make_chunk("b", 100, 0.9)]
    policy = OracleEvidenceAwarePolicy()
    decision = policy.select(
        chunks,
        NetworkConfig(bandwidth_mbps=0.01, transfer_time_allowance_s=0.2),
        query_supporting_chunk_ids={"a"},
    )
    assert decision.selected_chunks[0].chunk_id == "a"
