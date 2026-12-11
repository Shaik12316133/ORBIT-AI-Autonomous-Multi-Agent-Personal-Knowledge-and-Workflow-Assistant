"""Retrieval evaluation test comparing chunk sizes and overlaps on symptoms.pdf."""

from pathlib import Path

from backend.core.config import get_settings
from backend.rag.evaluator import RetrievalBenchmarkCase, RetrievalEvaluator
from backend.rag.ingestion import DocumentIngestor

SYMPTOMS_PDF = (
    Path(__file__).resolve().parents[1] / "legacy_course_code" / "symptoms.pdf"
)


def test_retrieval_evaluator_compares_chunking_configs() -> None:
    ingestor = DocumentIngestor()
    docs, _, _, _, _ = ingestor.load_from_file(SYMPTOMS_PDF, user_id="eval_runner")

    cases = [
        RetrievalBenchmarkCase(
            query="increased thirst frequent urination unexplained weight loss",
            expected_substring="Type 2 Diabetes",
            expected_page=1,
        ),
        RetrievalBenchmarkCase(
            query="osteophytes joint deformity swelling tenderness",
            expected_substring="joint",
            expected_page=2,
        ),
        RetrievalBenchmarkCase(
            query="early symptoms memory lapse Alzheimer",
            expected_substring="Alzheimer",
            expected_page=2,
        ),
    ]

    evaluator = RetrievalEvaluator(settings=get_settings())
    report = evaluator.evaluate_chunking_configs(
        docs=docs[:5],
        cases=cases,
        configs=[(80, 10), (160, 30), (300, 50)],
        top_k=3,
    )

    assert len(report.results) == 3
    assert report.best_config.hit_rate_at_k > 0.6
    assert report.best_config.mrr > 0.5
    # Smaller chunks produce more total chunks than larger chunks
    assert report.results[0].chunk_count > report.results[2].chunk_count
