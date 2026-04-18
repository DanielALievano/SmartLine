"""FastAPI route definitions."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from backend.pipelines.variants import (
    BaselinePipeline,
    BetterChunkingPipeline,
    BetterRetrievalPipeline,
    FullPipeline,
)
from backend.evaluation.ragas_evaluator import RagasEvaluator

router = APIRouter()

# ---------------------------------------------------------------------------
# In-memory results store (replace with DB in production)
# ---------------------------------------------------------------------------
_latest_results: dict = {}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

QDRANT_URL = "http://localhost:6333"

_PIPELINES = [
    BaselinePipeline(qdrant_url=QDRANT_URL),
    BetterChunkingPipeline(qdrant_url=QDRANT_URL),
    BetterRetrievalPipeline(qdrant_url=QDRANT_URL),
    FullPipeline(qdrant_url=QDRANT_URL),
]


def _extract_text(file: UploadFile) -> str:
    content = file.file.read()
    if file.filename and file.filename.endswith(".pdf"):
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(content))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return content.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class Question(BaseModel):
    question: str
    ground_truth: str = ""


class EvaluateRequest(BaseModel):
    questions: List[Question]


class PipelineScore(BaseModel):
    pipeline: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    answer_correctness: float


class EvaluateResponse(BaseModel):
    results: List[PipelineScore]
    per_sample: dict  # pipeline_name -> list of per-sample dicts


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@router.post("/ingest", summary="Upload and index documents")
async def ingest(files: List[UploadFile] = File(...)):
    """Ingest one or more PDF/text documents into all 4 pipeline collections."""
    texts = []
    for file in files:
        text = _extract_text(file)
        if not text.strip():
            raise HTTPException(status_code=400, detail=f"Could not extract text from {file.filename}")
        texts.append((file.filename or "doc", text))

    for pipeline in _PIPELINES:
        for doc_id, text in texts:
            pipeline.ingest(text, doc_id=doc_id)

    return {"status": "ok", "documents_ingested": len(texts)}


@router.post("/evaluate", response_model=EvaluateResponse, summary="Run all 4 pipelines and return RAGAS scores")
async def evaluate(request: EvaluateRequest):
    """Run each pipeline variant on the provided questions and evaluate with RAGAS."""
    if not request.questions:
        raise HTTPException(status_code=400, detail="Provide at least one question.")

    evaluator = RagasEvaluator()
    results = []
    per_sample: dict = {}

    for pipeline in _PIPELINES:
        samples = [pipeline.run(q.question, q.ground_truth) for q in request.questions]
        eval_result = evaluator.evaluate(pipeline.name, samples)
        results.append(
            PipelineScore(
                pipeline=pipeline.name,
                faithfulness=eval_result.faithfulness,
                answer_relevancy=eval_result.answer_relevancy,
                context_precision=eval_result.context_precision,
                context_recall=eval_result.context_recall,
                answer_correctness=eval_result.answer_correctness,
            )
        )
        per_sample[pipeline.name] = eval_result.per_sample

    global _latest_results
    _latest_results = {
        "results": [r.model_dump() for r in results],
        "per_sample": per_sample,
    }

    return EvaluateResponse(results=results, per_sample=per_sample)


@router.get("/results", summary="Return the latest evaluation results")
async def get_results():
    """Return the most recent /evaluate response cached in memory."""
    if not _latest_results:
        raise HTTPException(status_code=404, detail="No results yet. Run /evaluate first.")
    return _latest_results
