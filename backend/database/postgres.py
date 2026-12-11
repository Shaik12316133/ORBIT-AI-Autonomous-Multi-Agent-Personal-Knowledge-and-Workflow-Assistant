"""PostgreSQL ConnectionPool lifecycle and ORBIT application tables."""

from threading import RLock

from psycopg_pool import ConnectionPool

from backend.core.config import Settings, get_settings
from backend.core.logging import get_logger

logger = get_logger("database_postgres")

_SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS orbit_threads (
        thread_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        session_id TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT 'New Conversation',
        is_active BOOLEAN NOT NULL DEFAULT FALSE,
        summary TEXT,
        message_count INTEGER NOT NULL DEFAULT 0,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_orbit_threads_user_updated
        ON orbit_threads (user_id, updated_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS orbit_long_term_memories (
        memory_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        category TEXT NOT NULL,
        content TEXT NOT NULL,
        importance REAL NOT NULL DEFAULT 0.7,
        source_thread_id TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_orbit_ltm_user_cat
        ON orbit_long_term_memories (user_id, category, updated_at DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS orbit_execution_metrics (
        execution_id TEXT PRIMARY KEY,
        agent_name TEXT NOT NULL,
        user_id TEXT NOT NULL,
        status TEXT NOT NULL,
        model_used TEXT NOT NULL DEFAULT '',
        fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
        duration_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        tool_calls INTEGER NOT NULL DEFAULT 0,
        failed_tool_calls INTEGER NOT NULL DEFAULT 0,
        estimated_tokens INTEGER NOT NULL DEFAULT 0,
        estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
        requires_approval BOOLEAN NOT NULL DEFAULT FALSE,
        error TEXT,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_orbit_metrics_user_ts
        ON orbit_execution_metrics (user_id, timestamp DESC)
    """,
    """
    CREATE TABLE IF NOT EXISTS orbit_connectors (
        user_id TEXT NOT NULL,
        connector_id TEXT NOT NULL,
        enabled BOOLEAN NOT NULL DEFAULT FALSE,
        config_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        credentials_json JSONB NOT NULL DEFAULT '{}'::jsonb,
        updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        PRIMARY KEY (user_id, connector_id)
    )
    """,
)


class PostgresDatabaseManager:
    """Manages a PostgreSQL ConnectionPool and initializes ORBIT tables."""

    def __init__(
        self,
        *,
        dsn: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        resolved_dsn = dsn or (
            self._settings.database_url.get_secret_value()
            if self._settings.database_url
            else ""
        )
        if not resolved_dsn.strip():
            raise ValueError("DATABASE_URL is required for PostgresDatabaseManager.")

        self._dsn = resolved_dsn.strip()
        self._lock = RLock()
        self._pool: ConnectionPool | None = None
        self._initialized = False

    def get_pool(self) -> ConnectionPool:
        """Lazily open and return the PostgreSQL ConnectionPool."""
        with self._lock:
            if self._pool is None:
                self._pool = ConnectionPool(
                    conninfo=self._dsn,
                    min_size=self._settings.orbit_pg_pool_min_size,
                    max_size=self._settings.orbit_pg_pool_max_size,
                    open=True,
                    kwargs={"autocommit": True, "prepare_threshold": 0},
                )
            return self._pool

    def ensure_schema(self) -> None:
        """Create ORBIT application tables if they do not exist."""
        with self._lock:
            if self._initialized:
                return
            pool = self.get_pool()
            with pool.connection() as conn:
                for stmt in _SCHEMA_STATEMENTS:
                    conn.execute(stmt)
            self._initialized = True
            logger.info("Verified ORBIT PostgreSQL application tables.")

    def health_check(self) -> bool:
        """Verify live PostgreSQL connectivity."""
        try:
            pool = self.get_pool()
            with pool.connection() as conn:
                row = conn.execute("SELECT 1").fetchone()
                return row is not None and row[0] == 1
        except Exception as exc:
            logger.warning("PostgreSQL health check failed: %s", exc)
            return False

    def close(self) -> None:
        """Close the ConnectionPool cleanly (used on shutdown or restart tests)."""
        with self._lock:
            if self._pool is not None:
                self._pool.close()
                self._pool = None
                self._initialized = False
