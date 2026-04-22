from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from distributed_rag.evaluation.qa_normalization import score_prediction
from distributed_rag.utils.io import ensure_dir

QA_NUMERIC_COLUMNS = [
    "raw_exact_match",
    "raw_f1",
    "normalized_exact_match",
    "normalized_f1",
]


def resolve_results_path(path: str | Path, *, default_name: str = "offline_results.jsonl") -> Path:
    path = Path(path)
    if path.is_dir():
        return path / default_name
    return path


def _is_generation_skipped(row: pd.Series) -> bool:
    value = row.get("metadata.generation_skipped", False)
    return bool(value) if not pd.isna(value) else False


def _add_posthoc_qa_columns(frame: pd.DataFrame) -> None:
    for column in [
        "raw_exact_match",
        "raw_f1",
        "normalized_predicted_answer",
        "normalized_exact_match",
        "normalized_f1",
        "answer_extraction_method",
        "qa_error_bucket",
    ]:
        if column not in frame:
            frame[column] = pd.NA

    if "predicted_answer" not in frame or "gold_answer" not in frame:
        return

    for idx, row in frame.iterrows():
        if _is_generation_skipped(row):
            continue
        prediction = row.get("predicted_answer")
        gold_answer = row.get("gold_answer")
        if pd.isna(prediction) or pd.isna(gold_answer):
            continue

        details = score_prediction(str(prediction), str(gold_answer))
        if pd.isna(row.get("raw_exact_match")):
            frame.at[idx, "raw_exact_match"] = details.raw_exact_match
        if pd.isna(row.get("raw_f1")):
            frame.at[idx, "raw_f1"] = details.raw_f1
        if pd.isna(row.get("normalized_predicted_answer")):
            frame.at[idx, "normalized_predicted_answer"] = details.normalized_predicted_answer
        if pd.isna(row.get("normalized_exact_match")):
            frame.at[idx, "normalized_exact_match"] = details.normalized_exact_match
        if pd.isna(row.get("normalized_f1")):
            frame.at[idx, "normalized_f1"] = details.normalized_f1
        if pd.isna(row.get("answer_extraction_method")):
            frame.at[idx, "answer_extraction_method"] = details.answer_extraction_method
        if pd.isna(row.get("qa_error_bucket")):
            frame.at[idx, "qa_error_bucket"] = details.qa_error_bucket


def load_results_frame(
    path: str | Path,
    *,
    default_name: str = "offline_results.jsonl",
) -> pd.DataFrame:
    resolved = resolve_results_path(path, default_name=default_name)
    rows = [json.loads(line) for line in resolved.read_text().splitlines() if line.strip()]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    raw_metadata = frame["metadata"].apply(lambda value: value if isinstance(value, dict) else {})
    metadata = pd.json_normalize(raw_metadata)
    metadata.columns = [f"metadata.{col}" for col in metadata.columns]
    frame = frame.drop(columns=["metadata"]).join(metadata)
    frame["metadata.selected_set_jaccard_vs_policy"] = raw_metadata.apply(
        lambda value: (
            value.get("selected_set_jaccard_vs_policy", {}) if isinstance(value, dict) else {}
        )
    )
    _add_posthoc_qa_columns(frame)

    if "selected_set_evidence_recall" not in frame and "evidence_recall" in frame:
        frame["selected_set_evidence_recall"] = frame["evidence_recall"]
    if "candidate_pool_evidence_recall" not in frame:
        frame["candidate_pool_evidence_recall"] = frame.get("selected_set_evidence_recall", 0.0)
    if "final_prompt_evidence_recall" not in frame:
        frame["final_prompt_evidence_recall"] = frame.get("selected_set_evidence_recall", 0.0)
    if "selected_chunk_count" not in frame and "metadata.selected_chunk_ids" in frame:
        frame["selected_chunk_count"] = frame["metadata.selected_chunk_ids"].apply(
            lambda ids: len(ids) if isinstance(ids, list) else 0
        )
    if "final_prompt_chunk_count" not in frame:
        prompt_ids_col = (
            "metadata.final_prompt_chunk_ids"
            if "metadata.final_prompt_chunk_ids" in frame
            else "metadata.input_chunk_ids"
        )
        if prompt_ids_col in frame:
            frame["final_prompt_chunk_count"] = frame[prompt_ids_col].apply(
                lambda ids: len(ids) if isinstance(ids, list) else 0
            )
    if "dropped_chunk_count" not in frame and "metadata.dropped_chunk_ids" in frame:
        frame["dropped_chunk_count"] = frame["metadata.dropped_chunk_ids"].apply(
            lambda ids: len(ids) if isinstance(ids, list) else 0
        )
    if "truncated_chunk_count" not in frame and "metadata.truncated_chunk_ids" in frame:
        frame["truncated_chunk_count"] = frame["metadata.truncated_chunk_ids"].apply(
            lambda ids: len(ids) if isinstance(ids, list) else 0
        )
    for column, default in [
        ("both_gold_chunks_in_top_k", False),
        ("distractor_ratio_final_prompt", 0.0),
        ("gold_evidence_token_share_final_prompt", 0.0),
        ("first_gold_chunk_rank", pd.NA),
        ("second_gold_chunk_rank", pd.NA),
        ("dropped_chunk_count", 0),
        ("truncated_chunk_count", 0),
        ("selected_chunk_count", 0),
        ("final_prompt_chunk_count", 0),
    ]:
        if column not in frame:
            frame[column] = default
    if "metadata.prompt_token_count" not in frame:
        frame["metadata.prompt_token_count"] = 0
    if "metadata.selected_set_jaccard_vs_policy" not in frame:
        frame["metadata.selected_set_jaccard_vs_policy"] = [{} for _ in range(len(frame))]
    for column in [
        "total_bytes",
        "candidate_pool_evidence_recall",
        "selected_set_evidence_recall",
        "final_prompt_evidence_recall",
        "exact_match",
        "f1",
        *QA_NUMERIC_COLUMNS,
        "latency_s",
        "transfer_latency_s",
        "retrieval_latency_s",
        "generation_latency_s",
        "first_gold_chunk_rank",
        "second_gold_chunk_rank",
        "selected_chunk_count",
        "final_prompt_chunk_count",
        "dropped_chunk_count",
        "truncated_chunk_count",
        "distractor_ratio_final_prompt",
        "gold_evidence_token_share_final_prompt",
        "metadata.prompt_token_count",
    ]:
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def analysis_output_dir(path: str | Path, explicit_output_dir: str | Path | None = None) -> Path:
    if explicit_output_dir is not None:
        return ensure_dir(explicit_output_dir)
    base = Path(path)
    if base.is_file():
        base = base.parent
    return ensure_dir(base / "analysis")


def save_frame(frame: pd.DataFrame, output_dir: str | Path, stem: str) -> tuple[Path, Path]:
    output_dir = ensure_dir(output_dir)
    csv_path = output_dir / f"{stem}.csv"
    json_path = output_dir / f"{stem}.json"
    frame.to_csv(csv_path, index=False)
    frame.to_json(json_path, orient="records", indent=2)
    return csv_path, json_path
