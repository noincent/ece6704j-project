from __future__ import annotations

import logging
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from distributed_rag.schemas import QueryExample
from distributed_rag.utils.io import write_jsonl
from distributed_rag.utils.text import approx_token_count, byte_size_utf8

logger = logging.getLogger(__name__)


def _make_chunk_id(example_id: str, title: str, paragraph_index: int) -> str:
    safe_title = title.replace(" ", "_")
    return f"{example_id}::{safe_title}::{paragraph_index}"


def build_hotpotqa_paragraph_corpus(
    split: str,
    output_dir: str | Path,
    max_examples: int | None = None,
) -> tuple[Path, Path]:
    """
    Build paragraph-level artifacts from HotpotQA.

    Notes:
    - Uses the Hugging Face `hotpot_qa` dataset.
    - Produces two JSONL files:
      1) paragraphs corpus
      2) query set with gold support chunk IDs
    """
    ds = load_dataset("hotpot_qa", "distractor", split=split)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paragraphs_out = output_dir / f"hotpot_{split}_paragraphs.jsonl"
    queries_out = output_dir / f"hotpot_{split}_queries.jsonl"

    paragraph_rows: list[dict] = []
    query_rows: list[dict] = []

    total = len(ds) if max_examples is None else min(max_examples, len(ds))
    for idx, item in enumerate(tqdm(ds, total=total, desc=f"Building {split}")):
        if max_examples is not None and idx >= max_examples:
            break

        example_id = str(item["id"])
        question = item["question"]
        answer = item["answer"]

        context_titles = item["context"]["title"]
        context_sentences = item["context"]["sentences"]

        supporting_titles = set(item["supporting_facts"]["title"])
        supporting_facts = [
            {"title": title, "sentence_index": sent_idx}
            for title, sent_idx in zip(
                item["supporting_facts"]["title"],
                item["supporting_facts"]["sent_id"],
                strict=False,
            )
        ]

        supporting_chunk_ids: list[str] = []

        for paragraph_index, (title, sentences) in enumerate(
            zip(context_titles, context_sentences, strict=False)
        ):
            text = " ".join(sentences).strip()
            if not text:
                continue

            chunk_id = _make_chunk_id(example_id, title, paragraph_index)
            is_gold_support = title in supporting_titles
            if is_gold_support:
                supporting_chunk_ids.append(chunk_id)

            paragraph_rows.append(
                {
                    "chunk_id": chunk_id,
                    "example_id": example_id,
                    "title": title,
                    "paragraph_index": paragraph_index,
                    "text": text,
                    "byte_size": byte_size_utf8(text),
                    "token_count": approx_token_count(text),
                    "is_gold_support": is_gold_support,
                    "metadata": {"dataset": "hotpot_qa", "split": split},
                }
            )

        query_rows.append(
            QueryExample(
                query_id=example_id,
                question=question,
                answer=answer,
                supporting_chunk_ids=sorted(set(supporting_chunk_ids)),
                supporting_facts=supporting_facts,
                metadata={"dataset": "hotpot_qa", "split": split},
            ).model_dump()
        )

    write_jsonl(paragraphs_out, paragraph_rows)
    write_jsonl(queries_out, query_rows)

    logger.info("Wrote %s and %s", paragraphs_out, queries_out)
    return paragraphs_out, queries_out
