from distributed_rag.policies.adaptive import AdaptiveScorePerBytePolicy
from distributed_rag.policies.factory import study_decisions
from distributed_rag.policies.fixed_budget import FixedBudgetPolicy
from distributed_rag.policies.full import FullTransferPolicy
from distributed_rag.policies.oracle import OracleEvidenceAwarePolicy
from distributed_rag.schemas import Chunk, NetworkConfig


def make_chunk(chunk_id: str, size: int, score: float) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text="x" * size,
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
        NetworkConfig(bandwidth_mbps=0.01, payload_overhead_bytes=0, transfer_time_allowance_s=0.1),
    )
    assert decision.selected_chunks
    assert decision.selected_chunks[0].chunk_id == "b"


def test_score_per_byte_uses_actual_utf8_size_even_if_metadata_is_stale():
    # Older corpus rows may carry a cached size. The bytes in the body decide both
    # priority and fit, and the serialized result should reflect those same bytes.
    chunks = [
        Chunk(chunk_id="a", text="猫", byte_size=1, token_count=1, retrieval_score=1),
        Chunk(chunk_id="b", text="é", byte_size=99, token_count=1, retrieval_score=1),
    ]
    network = NetworkConfig(
        bandwidth_mbps=0.008, transfer_time_allowance_s=0.003, payload_overhead_bytes=0
    )
    decision = AdaptiveScorePerBytePolicy().select(chunks, network)
    assert [c.chunk_id for c in decision.selected_chunks] == ["b"]
    assert decision.total_bytes == 2
    assert decision.model_dump()["selected_chunks"][0]["byte_size"] == 2
    assert FullTransferPolicy().select(chunks, network).total_bytes == 5


def test_score_per_byte_ties_follow_retrieval_order_and_skip_oversize_items():
    chunks = [
        make_chunk("oversize", 8, 8),
        make_chunk("z", 4, 2),
        make_chunk("a", 6, 3),
        make_chunk("b", 2, 1),
    ]
    network = NetworkConfig(
        bandwidth_mbps=0.008, transfer_time_allowance_s=0.006, payload_overhead_bytes=0
    )
    decision = AdaptiveScorePerBytePolicy().select(chunks, network)
    assert [c.chunk_id for c in decision.selected_chunks] == ["z", "b"]
    assert decision.total_bytes == 6


def test_oracle_prioritizes_gold_support():
    chunks = [make_chunk("a", 100, 0.1), make_chunk("b", 100, 0.9)]
    policy = OracleEvidenceAwarePolicy()
    decision = policy.select(
        chunks,
        NetworkConfig(bandwidth_mbps=0.01, payload_overhead_bytes=0, transfer_time_allowance_s=0.2),
        query_supporting_chunk_ids={"a"},
    )
    assert decision.selected_chunks[0].chunk_id == "a"


def test_study_only_passes_query_labels_to_oracle():
    class BlindPolicy(FixedBudgetPolicy):
        def select(self, candidates, network, query_supporting_chunk_ids=None):
            assert query_supporting_chunk_ids is None
            assert all(c.is_gold_support is None for c in candidates)
            return super().select(candidates, network)

    candidates = [make_chunk("a", 5, 1), make_chunk("b", 5, 0.5)]
    candidates[1].is_gold_support = True
    policies = [BlindPolicy(5), OracleEvidenceAwarePolicy()]
    network = NetworkConfig(
        bandwidth_mbps=0.008, transfer_time_allowance_s=0.005, payload_overhead_bytes=0
    )
    blind, oracle = study_decisions(policies, candidates, network, {"b"})
    assert blind.selected_chunks[0].chunk_id == "a"
    assert oracle.selected_chunks[0].chunk_id == "b"
    assert candidates[1].is_gold_support is True
