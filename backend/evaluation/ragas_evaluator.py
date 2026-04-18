"""RAGAS-based evaluation for RAG pipeline outputs."""

from __future__ import annotations

from typing import List, Dict, Any
from dataclasses import dataclass

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    answer_correctness,
)
from langchain_openai import ChatOpenAI, OpenAIEmbeddings


@dataclass
class EvalSample:
    """A single evaluation sample."""
    question: str
    answer: str
    contexts: List[str]
    ground_truth: str = ""


@dataclass
class EvalResult:
    """Aggregated RAGAS scores for one pipeline run."""
    pipeline_name: str
    faithfulness: float
    answer_relevancy: float
    context_precision: float
    context_recall: float
    answer_correctness: float
    per_sample: List[Dict[str, Any]]


class RagasEvaluator:
    """Wraps the RAGAS library to evaluate a set of EvalSamples.

    Args:
        llm_model: OpenAI LLM model for RAGAS internals.
        embedding_model: OpenAI embedding model for answer relevancy.
    """

    def __init__(
        self,
        llm_model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
    ):
        self.llm = ChatOpenAI(model=llm_model, temperature=0)
        self.embeddings = OpenAIEmbeddings(model=embedding_model)

    def evaluate(self, pipeline_name: str, samples: List[EvalSample]) -> EvalResult:
        """Run RAGAS evaluation on *samples* and return aggregated scores."""
        data = {
            "question": [s.question for s in samples],
            "answer": [s.answer for s in samples],
            "contexts": [s.contexts for s in samples],
            "ground_truth": [s.ground_truth for s in samples],
        }
        dataset = Dataset.from_dict(data)

        result = evaluate(
            dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
                answer_correctness,
            ],
            llm=self.llm,
            embeddings=self.embeddings,
            raise_exceptions=False,
        )

        df = result.to_pandas()
        per_sample = df.to_dict(orient="records")

        return EvalResult(
            pipeline_name=pipeline_name,
            faithfulness=float(df["faithfulness"].mean()),
            answer_relevancy=float(df["answer_relevancy"].mean()),
            context_precision=float(df["context_precision"].mean()),
            context_recall=float(df["context_recall"].mean()),
            answer_correctness=float(df["answer_correctness"].mean()),
            per_sample=per_sample,
        )
