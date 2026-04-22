import json

import pandas as pd

from distributed_rag.analysis.common import load_results_frame
from distributed_rag.analysis.qa_cost import summarize_qa_cost


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _row(
    *,
    query_id: str,
    prediction: str,
    gold: str,
    exact_match: float | None,
    f1: float | None,
    generation_skipped: bool = False,
):
    return {
        "query_id": query_id,
        "question": "question?",
        "gold_answer": gold,
        "predicted_answer": prediction,
        "policy_name": "full_transfer",
        "total_bytes": 100,
        "evidence_recall": 1.0,
        "exact_match": exact_match,
        "f1": f1,
        "latency_s": 1.0,
        "transfer_latency_s": 0.1,
        "retrieval_latency_s": 0.2,
        "generation_latency_s": 0.7,
        "metadata": {
            "generation_skipped": generation_skipped,
            "prompt_token_count": 32,
            "selected_chunk_ids": ["c1"],
        },
    }


def test_load_results_adds_posthoc_normalized_qa_without_replacing_raw(tmp_path):
    results_path = tmp_path / "offline_results.jsonl"
    _write_jsonl(
        results_path,
        [
            _row(
                query_id="q1",
                prediction="Answer: Yes, the context supports it.",
                gold="yes",
                exact_match=0.0,
                f1=0.25,
            )
        ],
    )

    frame = load_results_frame(results_path)

    assert frame.loc[0, "exact_match"] == 0.0
    assert frame.loc[0, "f1"] == 0.25
    assert frame.loc[0, "raw_exact_match"] == 0.0
    assert frame.loc[0, "normalized_predicted_answer"] == "yes"
    assert frame.loc[0, "normalized_exact_match"] == 1.0
    assert frame.loc[0, "normalized_f1"] == 1.0


def test_policy_only_rows_keep_qa_unavailable(tmp_path):
    results_path = tmp_path / "offline_results.jsonl"
    _write_jsonl(
        results_path,
        [
            _row(
                query_id="q1",
                prediction="",
                gold="yes",
                exact_match=None,
                f1=None,
                generation_skipped=True,
            )
        ],
    )

    frame = load_results_frame(results_path)

    assert pd.isna(frame.loc[0, "raw_exact_match"])
    assert pd.isna(frame.loc[0, "raw_f1"])
    assert pd.isna(frame.loc[0, "normalized_exact_match"])
    assert pd.isna(frame.loc[0, "normalized_f1"])


def test_qa_cost_summary_writes_tables_for_multiple_runs(tmp_path):
    left = tmp_path / "left"
    right = tmp_path / "right"
    left.mkdir()
    right.mkdir()
    _write_jsonl(
        left / "offline_results.jsonl",
        [
            _row(
                query_id="q1",
                prediction="Answer: Yes, both are American.",
                gold="yes",
                exact_match=0.0,
                f1=0.2,
            )
        ],
    )
    _write_jsonl(
        right / "offline_results.jsonl",
        [
            _row(
                query_id="q2",
                prediction="no",
                gold="yes",
                exact_match=0.0,
                f1=0.0,
            )
        ],
    )

    output_dir = tmp_path / "summary"
    summary = summarize_qa_cost(
        [f"left={left}", f"right={right}"],
        output_dir=output_dir,
        print_table=False,
    )

    assert len(summary) == 2
    assert (output_dir / "qa_quality_cost_summary.csv").exists()
    assert (output_dir / "qa_quality_cost_summary.md").exists()
    assert (output_dir / "qa_error_buckets.csv").exists()
    assert (output_dir / "qa_error_examples.md").exists()
    assert summary.loc[summary["run_label"] == "left", "normalized_f1"].iloc[0] == 1.0
