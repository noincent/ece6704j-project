from distributed_rag.evaluation.metrics import (
    both_gold_chunks_in_top_k,
    chunk_ranks,
    evidence_recall,
    gold_evidence_token_share,
    jaccard_overlap,
    qa_scores,
)


def test_evidence_recall():
    recall = evidence_recall({"a", "b"}, {"a", "c"})
    assert recall == 0.5


def test_qa_scores_exact():
    em, f1 = qa_scores("Paris", "Paris")
    assert em == 1.0
    assert f1 == 1.0


def test_qa_scores_partial():
    em, f1 = qa_scores("the capital of france is paris", "Paris")
    assert em == 0.0
    assert 0.0 < f1 <= 1.0


def test_chunk_ranks():
    first, second = chunk_ranks(["x", "a", "y", "b"], {"a", "b"})
    assert first == 2
    assert second == 4


def test_both_gold_chunks_in_top_k():
    assert both_gold_chunks_in_top_k(["a", "b", "c"], {"a", "b"}) is True
    assert both_gold_chunks_in_top_k(["a", "c"], {"a", "b"}) is False


def test_gold_evidence_token_share():
    share = gold_evidence_token_share({"a": 30, "b": 70}, {"a"})
    assert share == 0.3


def test_jaccard_overlap():
    assert jaccard_overlap({"a", "b"}, {"b", "c"}) == 1 / 3
