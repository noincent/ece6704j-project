import json
from pathlib import Path

import pandas as pd

from distributed_rag.analysis.summary import summarize_results
from distributed_rag.evaluation import offline_runner
from distributed_rag.schemas import Chunk


class FakeEmbedder:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class FakeRetriever:
    @classmethod
    def from_paths(cls, index_dir: Path, corpus_path: Path) -> "FakeRetriever":
        return cls()

    def search(self, query_embedding: list[float], top_k: int) -> list[Chunk]:
        return [
            Chunk(
                chunk_id="gold",
                title="Gold",
                text="gold evidence",
                token_count=2,
                retrieval_score=0.9,
            ),
            Chunk(
                chunk_id="distractor",
                title="Distractor",
                text="distractor context",
                token_count=2,
                retrieval_score=0.8,
            ),
        ][:top_k]


class FakePromptBudgeter:
    def __init__(
        self,
        model_name: str,
        backend_name: str | None = None,
        max_input_tokens: int | None = None,
    ) -> None:
        self.model_name = model_name
        self.backend_name = backend_name or "hf_seq2seq"
        self.max_input_tokens = max_input_tokens or 128

    def build_metadata(self, question: str, chunks: list[Chunk]) -> dict:
        ids = [chunk.chunk_id for chunk in chunks]
        return {
            "backend_name": self.backend_name,
            "dropped_chunk_ids": [],
            "final_prompt": "prompt",
            "final_prompt_chunk_ids": ids,
            "final_prompt_chunk_token_counts": {
                chunk.chunk_id: chunk.token_count for chunk in chunks
            },
            "generation_skipped": True,
            "input_chunk_ids": ids,
            "max_input_tokens": self.max_input_tokens,
            "model_name": self.model_name,
            "prompt_question": question,
            "prompt_token_count": 10,
            "truncated_chunk_ids": [],
        }


def test_skip_generation_writes_policy_rows_with_prompt_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(offline_runner, "Embedder", FakeEmbedder)
    monkeypatch.setattr(offline_runner, "FaissRetriever", FakeRetriever)
    monkeypatch.setattr(offline_runner, "PromptBudgeter", FakePromptBudgeter)

    queries_path = tmp_path / "queries.jsonl"
    queries_path.write_text(
        json.dumps(
            {
                "query_id": "q1",
                "question": "question?",
                "answer": "answer",
                "supporting_chunk_ids": ["gold"],
            }
        )
        + "\n"
    )

    output_path = offline_runner.run_offline_experiment(
        queries_path=queries_path,
        corpus_path=tmp_path / "corpus.jsonl",
        index_dir=tmp_path / "index",
        output_dir=tmp_path / "out",
        embedding_model="fake-embedder",
        generator_model="fake-generator",
        skip_generation=True,
        max_queries=1,
    )

    rows = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert len(rows) == 4
    assert {row["policy_name"] for row in rows} == {
        "full_transfer",
        "fixed_budget",
        "adaptive_score_per_byte",
        "oracle_evidence_aware",
    }
    for row in rows:
        assert row["predicted_answer"] == ""
        assert row["exact_match"] is None
        assert row["f1"] is None
        assert row["generation_latency_s"] == 0.0
        assert row["metadata"]["generation_skipped"] is True
        assert row["metadata"]["network"]["budget_scope"] == "wire"
        assert row["metadata"]["network"]["payload_overhead_bytes"] == 300
        assert row["metadata"]["prompt_token_count"] == 10
        assert row["final_prompt_chunk_count"] >= 1

    summary = summarize_results(tmp_path / "out", print_table=False)
    assert summary["avg_exact_match"].isna().all()
    assert summary["avg_f1"].isna().all()
    assert summary["avg_prompt_token_count"].notna().all()
    assert pd.to_numeric(summary["avg_final_prompt_evidence_recall"]).notna().all()
