"""Token budget enforcement middleware for requests and user sessions."""

from threading import RLock

from backend.core.exceptions import TokenBudgetExceededError
from backend.core.token_tracker import TokenEngine
from backend.schemas.middleware import MiddlewareConfig


class TokenBudgetMiddleware:
    """Enforces per-request input+output token ceilings and tracks per-user usage."""

    def __init__(
        self,
        config: MiddlewareConfig,
        *,
        token_engine: TokenEngine | None = None,
    ) -> None:
        self._config = config
        self._token_engine = token_engine or TokenEngine()
        self._lock = RLock()
        self._user_totals: dict[str, int] = {}

    def check_request_budget(
        self,
        *,
        text: str,
        model_name: str,
    ) -> int:
        """Estimate input tokens and raise TokenBudgetExceededError if above budget."""
        estimated = self._token_engine.count_text_tokens(text, model_name)
        if estimated > self._config.request_token_budget:
            raise TokenBudgetExceededError(
                f"Request input ({estimated} tokens) exceeds per-request token budget "
                f"({self._config.request_token_budget})."
            )
        return estimated

    def record_tokens(self, user_id: str, tokens: int) -> int:
        """Accumulate observed/estimated tokens consumed by user_id."""
        with self._lock:
            total = self._user_totals.get(user_id, 0) + max(0, tokens)
            self._user_totals[user_id] = total
            return total

    def get_user_total(self, user_id: str) -> int:
        with self._lock:
            return self._user_totals.get(user_id, 0)
