from __future__ import annotations

from pathlib import Path

from distributed_rag.retrieval.embedder import Embedder
from distributed_rag.retrieval.index import build_faiss_index
from distributed_rag.utils.io import read_jsonl, write_jsonl


def build_index_from_corpus(
    corpus_path: str | Path,
    index_dir: str | Path,
    model_name: str,
) -> Path:
    rows = list(read_jsonl(corpus_path))
    texts = [row["text"] for row in rows]
    embedder = Embedder(model_name=model_name, normalize=True)
    embeddings = embedder.encode(texts)
    return build_faiss_index(embeddings, index_dir=index_dir)
