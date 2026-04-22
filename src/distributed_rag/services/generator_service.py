from __future__ import annotations

from fastapi import FastAPI

from distributed_rag.llm.generator import Generator
from distributed_rag.schemas import GenerationRequest, GenerationResponse


def build_app(
    generator_model: str,
    generator_backend: str | None = None,
    max_input_tokens: int | None = None,
    max_new_tokens: int = 64,
) -> FastAPI:
    app = FastAPI(title="Distributed RAG Generator Service")
    generator = Generator(
        generator_model,
        max_new_tokens=max_new_tokens,
        backend_name=generator_backend,
        max_input_tokens=max_input_tokens,
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.post("/generate", response_model=GenerationResponse)
    def generate(req: GenerationRequest) -> GenerationResponse:
        answer, metadata = generator.generate(req.question, req.selected_chunks)
        return GenerationResponse(query_id=req.query_id, answer=answer, metadata=metadata)

    return app
