"""PostgreSQL-backed per-user Connector credential & toggle store."""

import json
import os
from datetime import UTC, datetime
from threading import RLock
from typing import TYPE_CHECKING, Any

from backend.core.logging import get_logger

if TYPE_CHECKING:
    from backend.database.postgres import PostgresDatabaseManager

logger = get_logger("connectors.store")


def mask_secret_value(val: str) -> str:
    """Mask a secret token/password safely for display while preserving only tail hints."""
    cleaned = val.strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "••••" + cleaned[-2:] if len(cleaned) >= 3 else "••••"
    return f"{cleaned[:4]}••••{cleaned[-4:]}"


class ConnectorStore:
    """Persists per-user connector toggles, config, and credentials in PostgreSQL or memory."""

    def __init__(self, *, db_manager: "PostgresDatabaseManager | None" = None) -> None:
        self._lock = RLock()
        self._db = db_manager
        self._entries: dict[tuple[str, str], dict[str, Any]] = {}
        if self._db is not None:
            self._db.ensure_schema()

    def upsert(
        self,
        *,
        user_id: str,
        connector_id: str,
        enabled: bool,
        config: dict[str, Any] | None = None,
        credentials: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert or update a user's connector state, preserving unchanged secrets when blank."""
        existing = self.get(user_id=user_id, connector_id=connector_id)
        merged_cfg = {**(existing.get("config") if existing else {})}
        for k, v in (config or {}).items():
            if v is not None and str(v).strip() != "":
                merged_cfg[k] = str(v).strip()

        merged_creds = {**(existing.get("credentials") if existing else {})}
        for k, v in (credentials or {}).items():
            if v is not None and str(v).strip() != "":
                merged_creds[k] = str(v).strip()

        now = datetime.now(UTC)
        record = {
            "user_id": user_id,
            "connector_id": connector_id,
            "enabled": bool(enabled),
            "config": merged_cfg,
            "credentials": merged_creds,
            "updated_at": now,
        }

        if self._db is not None:
            try:
                with self._db.get_pool().connection() as conn:
                    conn.execute(
                        """
                        INSERT INTO orbit_connectors (
                            user_id, connector_id, enabled, config_json, credentials_json, updated_at
                        ) VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s)
                        ON CONFLICT (user_id, connector_id) DO UPDATE SET
                            enabled = EXCLUDED.enabled,
                            config_json = EXCLUDED.config_json,
                            credentials_json = EXCLUDED.credentials_json,
                            updated_at = EXCLUDED.updated_at
                        """,
                        (
                            user_id,
                            connector_id,
                            bool(enabled),
                            json.dumps(merged_cfg),
                            json.dumps(merged_creds),
                            now,
                        ),
                    )
                return record
            except Exception as exc:
                logger.warning("Failed to persist connector '%s' to PostgreSQL: %s", connector_id, exc)

        with self._lock:
            self._entries[(user_id, connector_id)] = record
        return dict(record)

    def set_enabled(
        self, *, user_id: str, connector_id: str, enabled: bool
    ) -> dict[str, Any]:
        """Toggle an existing connector on or off cleanly."""
        existing = self.get(user_id=user_id, connector_id=connector_id) or {}
        return self.upsert(
            user_id=user_id,
            connector_id=connector_id,
            enabled=enabled,
            config=existing.get("config", {}),
            credentials=existing.get("credentials", {}),
        )

    def disconnect(self, *, user_id: str, connector_id: str) -> bool:
        """Delete stored credentials and disable a user's connector."""
        if self._db is not None:
            try:
                with self._db.get_pool().connection() as conn:
                    cur = conn.execute(
                        "DELETE FROM orbit_connectors WHERE user_id = %s AND connector_id = %s",
                        (user_id, connector_id),
                    )
                    return (cur.rowcount or 0) > 0
            except Exception as exc:
                logger.warning("Failed to delete connector '%s' from PostgreSQL: %s", connector_id, exc)

        with self._lock:
            return self._entries.pop((user_id, connector_id), None) is not None

    def get(self, *, user_id: str, connector_id: str) -> dict[str, Any] | None:
        """Retrieve a user's stored connector entry, falling back cleanly to optional .env defaults."""
        if self._db is not None:
            try:
                with self._db.get_pool().connection() as conn:
                    row = conn.execute(
                        """
                        SELECT user_id, connector_id, enabled, config_json, credentials_json, updated_at
                        FROM orbit_connectors
                        WHERE user_id = %s AND connector_id = %s
                        """,
                        (user_id, connector_id),
                    ).fetchone()
                if row is not None:
                    return {
                        "user_id": row[0],
                        "connector_id": row[1],
                        "enabled": bool(row[2]),
                        "config": dict(row[3] or {}),
                        "credentials": dict(row[4] or {}),
                        "updated_at": row[5],
                    }
            except Exception as exc:
                logger.warning("Failed to read connector '%s' from PostgreSQL: %s", connector_id, exc)

        with self._lock:
            rec = self._entries.get((user_id, connector_id))
            if rec is not None:
                return dict(rec)

        return self._env_fallback(user_id=user_id, connector_id=connector_id)

    def list_for_user(self, user_id: str) -> dict[str, dict[str, Any]]:
        """Return a mapping of connector_id -> stored entry for the given user_id."""
        out: dict[str, dict[str, Any]] = {}
        if self._db is not None:
            try:
                with self._db.get_pool().connection() as conn:
                    rows = conn.execute(
                        """
                        SELECT user_id, connector_id, enabled, config_json, credentials_json, updated_at
                        FROM orbit_connectors
                        WHERE user_id = %s
                        """,
                        (user_id,),
                    ).fetchall()
                for row in rows:
                    out[str(row[1])] = {
                        "user_id": row[0],
                        "connector_id": row[1],
                        "enabled": bool(row[2]),
                        "config": dict(row[3] or {}),
                        "credentials": dict(row[4] or {}),
                        "updated_at": row[5],
                    }
                return out
            except Exception as exc:
                logger.warning("Failed to list connectors from PostgreSQL: %s", exc)

        with self._lock:
            for (uid, cid), rec in self._entries.items():
                if uid == user_id:
                    out[cid] = dict(rec)
        return out

    @staticmethod
    def _env_fallback(*, user_id: str, connector_id: str) -> dict[str, Any] | None:
        """Optional .env fallback if user hasn't configured via UI yet."""
        env_map: dict[str, tuple[dict[str, str], dict[str, str]]] = {
            "github": (
                {"default_repo": os.environ.get("GITHUB_DEFAULT_REPO", "").strip()},
                {"token": os.environ.get("GITHUB_TOKEN", "").strip()},
            ),
            "notion": (
                {},
                {"api_key": os.environ.get("NOTION_TOKEN", "").strip()},
            ),
            "gmail": (
                {"email_address": os.environ.get("GMAIL_ADDRESS", "").strip()},
                {
                    "app_password": os.environ.get("GMAIL_APP_PASSWORD", "").strip(),
                    "access_token": os.environ.get("GOOGLE_ACCESS_TOKEN", "").strip(),
                },
            ),
            "google_calendar": (
                {"calendar_id": os.environ.get("GOOGLE_CALENDAR_ID", "primary").strip() or "primary"},
                {"access_token": os.environ.get("GOOGLE_ACCESS_TOKEN", "").strip()},
            ),
            "google_drive": (
                {},
                {"access_token": os.environ.get("GOOGLE_ACCESS_TOKEN", "").strip()},
            ),
        }
        cfg, creds = env_map.get(connector_id, ({}, {}))
        clean_cfg = {k: v for k, v in cfg.items() if v}
        clean_creds = {k: v for k, v in creds.items() if v}
        if not clean_creds:
            return None
        return {
            "user_id": user_id,
            "connector_id": connector_id,
            "enabled": True,
            "config": clean_cfg,
            "credentials": clean_creds,
            "updated_at": None,
        }
