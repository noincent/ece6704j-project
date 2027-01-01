from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from distributed_rag.retrieval.embedder import Embedder
from distributed_rag.retrieval.index import FaissRetriever
from distributed_rag.schemas import RetrieverResponse


class RetrieveRequest(BaseModel):
    query_id: str
    question: str
    top_k: int = 10


def build_app(
    corpus_path: str | Path,
    index_dir: str | Path,
    embedding_model: str,
) -> FastAPI:
    app = FastAPI(title="Distributed RAG Retriever Service")
    embedder = Embedder(embedding_model)
    retriever = FaissRetriever.from_paths(index_dir=index_dir, corpus_path=corpus_path)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/retrieve", response_model=RetrieverResponse)
    def retrieve(req: RetrieveRequest) -> RetrieverResponse:
        emb = embedder.encode([req.question])[0]
        candidates = retriever.search(emb, top_k=req.top_k)
        return RetrieverResponse(
            query_id=req.query_id, question=req.question, candidates=candidates
        )

    return app
