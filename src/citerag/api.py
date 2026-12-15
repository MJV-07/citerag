"""FastAPI service.

Run with:  uvicorn citerag.api:create_app --factory --port 8000

This module needs the optional `api` dependencies (fastapi, uvicorn). All business
logic lives in the pipeline; the handlers only translate errors to HTTP statuses.
"""

import logging

from fastapi import FastAPI, HTTPException

from citerag import __version__
from citerag.bootstrap import build_pipeline
from citerag.config import Settings
from citerag.errors import ConfigError, LLMError
from citerag.pipeline import RagPipeline
from citerag.schemas import AskRequest, AskResponse, to_response

logger = logging.getLogger("citerag.api")


def create_app(pipeline: RagPipeline | None = None) -> FastAPI:
    app = FastAPI(title="citerag", version=__version__)
    state: dict[str, RagPipeline | None] = {"pipeline": pipeline}

    def get_pipeline() -> RagPipeline:
        if state["pipeline"] is None:
            try:
                state["pipeline"] = build_pipeline(Settings.from_env())
            except (ConfigError, FileNotFoundError, ValueError) as exc:
                logger.error("pipeline initialisation failed: %s", exc)
                raise HTTPException(status_code=503, detail=f"service not configured: {exc}") from exc
        return state["pipeline"]  # type: ignore[return-value]

    @app.get("/health")
    def health() -> dict[str, object]:
        pipe = get_pipeline()
        return {"status": "ok", "chunks": len(pipe.index), "llm": pipe.llm.name}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        pipe = get_pipeline()
        try:
            answer = pipe.ask(request.question)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LLMError as exc:
            logger.warning("LLM provider error: %s", exc)
            raise HTTPException(status_code=502, detail="LLM provider error") from exc
        return to_response(answer)

    return app
