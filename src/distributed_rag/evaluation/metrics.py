from __future__ import annotations

from itertools import combinations

from distributed_rag.evaluation.qa_normalization import QAScoreDetails, score_prediction
from distributed_rag.utils.text import exact_match_score, f1_score


def evidence_recall(selected_chunk_ids: set[str], supporting_chunk_ids: set[str]) -> float:
    if not supporting_chunk_ids:
        return 1.0
    return len(selected_chunk_ids & supporting_chunk_ids) / len(supporting_chunk_ids)


def chunk_ranks(
    candidate_chunk_ids: list[str], supporting_chunk_ids: set[str]
) -> tuple[int | None, int | None]:
    ranks = sorted(
        idx + 1
        for idx, chunk_id in enumerate(candidate_chunk_ids)
        if chunk_id in supporting_chunk_ids
    )
    first = ranks[0] if len(ranks) >= 1 else None
    second = ranks[1] if len(ranks) >= 2 else None
    return first, second


def both_gold_chunks_in_top_k(
    candidate_chunk_ids: list[str], supporting_chunk_ids: set[str]
) -> bool:
    target = min(2, len(supporting_chunk_ids))
    if target == 0:
        return True
    return len(set(candidate_chunk_ids) & supporting_chunk_ids) >= target


def distractor_ratio(chunk_ids: list[str], supporting_chunk_ids: set[str]) -> float:
    if not chunk_ids:
        return 0.0
    distractors = sum(1 for chunk_id in chunk_ids if chunk_id not in supporting_chunk_ids)
    return distractors / len(chunk_ids)


def gold_evidence_token_share(
    chunk_token_counts: dict[str, int],
    supporting_chunk_ids: set[str],
) -> float:
    total_tokens = sum(chunk_token_counts.values())
    if total_tokens <= 0:
        return 0.0
    gold_tokens = sum(
        count for chunk_id, count in chunk_token_counts.items() if chunk_id in supporting_chunk_ids
    )
    return gold_tokens / total_tokens


def jaccard_overlap(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def pairwise_policy_jaccard(
    selected_sets_by_policy: dict[str, set[str]],
) -> dict[str, dict[str, float]]:
    out = {policy: {} for policy in selected_sets_by_policy}
    for left_policy, right_policy in combinations(selected_sets_by_policy, 2):
        score = jaccard_overlap(
            selected_sets_by_policy[left_policy],
            selected_sets_by_policy[right_policy],
        )
        out[left_policy][right_policy] = score
        out[right_policy][left_policy] = score
    return out


def qa_scores(prediction: str, ground_truth: str) -> tuple[float, float]:
    return exact_match_score(prediction, ground_truth), f1_score(prediction, ground_truth)


def qa_score_details(prediction: str, ground_truth: str) -> QAScoreDetails:
    return score_prediction(prediction, ground_truth)
