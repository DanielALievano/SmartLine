"""Tests for the RAGAS evaluator wrapper."""

from unittest.mock import MagicMock, patch
import pytest

from backend.evaluation.ragas_evaluator import RagasEvaluator, EvalSample, EvalResult


def make_samples(n: int = 2) -> list:
    return [
        EvalSample(
            question=f"What is item {i}?",
            answer=f"Item {i} is a thing.",
            contexts=[f"Context about item {i}."],
            ground_truth=f"Item {i} is a thing.",
        )
        for i in range(n)
    ]


class TestRagasEvaluator:
    @patch("backend.evaluation.ragas_evaluator.evaluate")
    @patch("backend.evaluation.ragas_evaluator.ChatOpenAI")
    @patch("backend.evaluation.ragas_evaluator.OpenAIEmbeddings")
    def test_evaluate_returns_eval_result(self, mock_emb_cls, mock_llm_cls, mock_ragas_eval):
        import pandas as pd

        mock_df = pd.DataFrame({
            "faithfulness": [0.8, 0.9],
            "answer_relevancy": [0.7, 0.85],
            "context_precision": [0.6, 0.75],
        })

        mock_result = MagicMock()
        mock_result.to_pandas.return_value = mock_df
        mock_ragas_eval.return_value = mock_result

        evaluator = RagasEvaluator()
        samples = make_samples(2)
        result = evaluator.evaluate("test_pipeline", samples)

        assert isinstance(result, EvalResult)
        assert result.pipeline_name == "test_pipeline"
        assert abs(result.faithfulness - 0.85) < 1e-6
        assert abs(result.answer_relevancy - 0.775) < 1e-6
        assert abs(result.context_precision - 0.675) < 1e-6

    @patch("backend.evaluation.ragas_evaluator.evaluate")
    @patch("backend.evaluation.ragas_evaluator.ChatOpenAI")
    @patch("backend.evaluation.ragas_evaluator.OpenAIEmbeddings")
    def test_evaluate_passes_correct_dataset_shape(self, mock_emb_cls, mock_llm_cls, mock_ragas_eval):
        import pandas as pd

        mock_df = pd.DataFrame({
            "faithfulness": [1.0],
            "answer_relevancy": [1.0],
            "context_precision": [1.0],
        })
        mock_result = MagicMock()
        mock_result.to_pandas.return_value = mock_df
        mock_ragas_eval.return_value = mock_result

        evaluator = RagasEvaluator()
        samples = make_samples(1)
        evaluator.evaluate("pipeline", samples)

        call_kwargs = mock_ragas_eval.call_args
        dataset = call_kwargs[0][0]  # first positional arg
        assert len(dataset) == 1
        assert "question" in dataset.column_names
        assert "answer" in dataset.column_names
        assert "contexts" in dataset.column_names
