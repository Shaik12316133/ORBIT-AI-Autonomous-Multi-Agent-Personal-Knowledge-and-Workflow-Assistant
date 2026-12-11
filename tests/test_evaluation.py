"""Phase 12 Evaluation Framework test verifying all 10 ORBIT metrics across 35 cases."""

from backend.evaluation import EvaluationReport, OrbitEvaluationHarness, build_evaluation_dataset


def test_orbit_35_case_evaluation_suite() -> None:
    dataset = build_evaluation_dataset()
    assert 30 <= len(dataset) <= 50

    harness = OrbitEvaluationHarness()
    report = harness.run_suite(dataset, live_rag_qa_limit=2)
    print("\nEVAL_SCORECARD:", report.model_dump(exclude={"outcomes"}))

    assert isinstance(report, EvaluationReport)
    assert report.total_cases == len(dataset)
    assert report.intent_classification_accuracy >= 0.70
    assert report.retrieval_relevance >= 0.80
    assert report.answer_faithfulness >= 0.50
    assert report.agent_routing_accuracy >= 0.70
    assert report.workflow_completion_rate == 1.0
    assert report.tool_success_rate == 1.0
    assert report.error_rate == 0.0
    assert report.avg_latency_ms > 0.0
    assert report.total_tokens > 0
    assert report.total_estimated_cost_usd > 0.0
