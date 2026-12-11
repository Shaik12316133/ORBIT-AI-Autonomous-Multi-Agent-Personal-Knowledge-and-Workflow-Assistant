"""Tests for structured logging and secret redaction."""

import logging

from backend.core.logging import SecretRedactingFilter


def test_secret_redacting_filter_masks_literals_and_urls() -> None:
    filt = SecretRedactingFilter(secrets=["gsk_test_secret_token_999"])
    record = logging.LogRecord(
        name="orbit.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg=(
            "Connecting with key gsk_test_secret_token_999 and "
            "dsn postgresql://postgres:myPass123@localhost:5432/orbit_ai "
            "header Bearer abcdef123456"
        ),
        args=(),
        exc_info=None,
    )

    assert filt.filter(record) is True
    assert "gsk_test_secret_token_999" not in record.msg
    assert "myPass123" not in record.msg
    assert "abcdef123456" not in record.msg
    assert "***REDACTED***" in record.msg
