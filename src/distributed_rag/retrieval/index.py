from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from distributed_rag.schemas import Chunk
from distributed_rag.utils.io import read_jsonl

if TYPE_CHECKING:
    import faiss


class FaissRetriever:
    def __init__(self, index: faiss.Index, corpus: list[Chunk]) -> None:
        self.index = index
        self.corpus = corpus

    @classmethod
    def from_paths(cls, index_dir: str | Path, corpus_path: str | Path) -> FaissRetriever:
        import faiss

        index_dir = Path(index_dir)
        index = faiss.read_index(str(index_dir / "faiss.index"))
        corpus = [Chunk.model_validate(row) for row in read_jsonl(corpus_path)]
        return cls(index=index, corpus=corpus)

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[Chunk]:
        if query_embedding.ndim == 1:
            query_embedding = query_embedding[None, :]
        scores, indices = self.index.search(query_embedding.astype("float32"), top_k)
        out: list[Chunk] = []
        for score, idx in zip(scores[0], indices[0], strict=False):
            if idx < 0:
                continue
            chunk = self.corpus[int(idx)].model_copy(deep=True)
            chunk.retrieval_score = float(score)
            out.append(chunk)
        return out


def build_faiss_index(
    embeddings: np.ndarray,
    index_dir: str | Path,
) -> Path:
    import faiss

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    path = index_dir / "faiss.index"
    faiss.write_index(index, str(path))
    return path
