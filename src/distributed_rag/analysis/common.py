from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from distributed_rag.utils.io import ensure_dir


def resolve_results_path(path: str | Path, *, default_name: str = "offline_results.jsonl") -> Path:
    path = Path(path)
    if path.is_dir():
        return path / default_name
    return path


def load_results_frame(path: str | Path, *, default_name: str = "offline_results.jsonl") -> pd.DataFrame:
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
        lambda value: value.get("selected_set_jaccard_vs_policy", {}) if isinstance(value, dict) else {}
    )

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
