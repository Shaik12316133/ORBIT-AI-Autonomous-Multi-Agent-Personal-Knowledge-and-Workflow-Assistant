"""Unit tests for model-aware tokenization, context limits, and cost calculation."""

from langchain_core.messages import HumanMessage, SystemMessage

from backend.core.token_tracker import ModelProfile, SessionUsageSummary, TokenEngine


def test_model_aware_tokenizer_selection() -> None:
    engine = TokenEngine()
    assert engine.select_encoding_name("openai/gpt-oss-20b") == "o200k_harmony"
    assert engine.select_encoding_name("gpt-4o-mini") == "o200k_base"
    assert engine.select_encoding_name("llama-3.3-70b-versatile") == "cl100k_base"
    assert engine.select_encoding_name("qwen/qwen3-32b") == "cl100k_base"


def test_token_counting_and_context_window_check() -> None:
    engine = TokenEngine()
    msgs = [
        SystemMessage(content="You are ORBIT."),
        HumanMessage(content="Explain Retrieval Augmented Generation concisely."),
    ]
    count = engine.count_messages_tokens(msgs, "openai/gpt-oss-20b")
    assert count > 10

    fits, prompt_tokens, available = engine.check_context_window(
        msgs,
        model_name="openai/gpt-oss-20b",
        reserved_output_tokens=200,
        configured_window=512,
    )
    assert fits is True
    assert prompt_tokens == count
    assert available == 312

    does_not_fit, _, _ = engine.check_context_window(
        msgs,
        model_name="openai/gpt-oss-20b",
        reserved_output_tokens=500,
        configured_window=512,
    )
    assert does_not_fit is False


def test_cost_estimation_and_session_usage_ledger() -> None:
    engine = TokenEngine()
    engine.register_model_profile(
        ModelProfile(
            model_id="custom/test-model",
            encoding_name="cl100k_base",
            context_window=8192,
            input_cost_per_1m_usd=1.0,
            output_cost_per_1m_usd=2.0,
        )
    )
    cost = engine.estimate_cost("custom/test-model", input_tokens=500_000, output_tokens=250_000)
    assert cost == 1.0  # 0.5 + 0.5

    summary = SessionUsageSummary()
    summary.record_usage(100, 50, 0.001, increment_turn=True)
    summary.record_usage(200, 100, 0.002, increment_turn=False, increment_summary=True)
    assert summary.input_tokens == 300
    assert summary.output_tokens == 150
    assert summary.total_tokens == 450
    assert summary.turn_count == 1
    assert summary.summarization_count == 1
    assert summary.estimated_cost_usd == 0.003
