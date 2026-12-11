"""Unified Streamlit + Embedded FastAPI deployment entrypoint for ORBIT AI.

Deploy directly on Streamlit Community Cloud using:
    Main file path: app.py

Or run locally with a single command:
    streamlit run app.py
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import streamlit as st

_ROOT_DIR = str(Path(__file__).resolve().parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)


def _load_streamlit_secrets_into_env() -> None:
    """Populate os.environ from Streamlit Cloud secrets without overwriting explicit env vars."""
    try:
        secrets = st.secrets
        for key, value in secrets.items():
            if isinstance(value, (str, int, float, bool)):
                env_key = str(key).strip()
                if env_key and not os.environ.get(env_key):
                    os.environ[env_key] = str(value)
    except Exception:
        # No secrets.toml configured (normal in local dev using .env)
        pass


def _can_reach_host_port(host: str, port: int, timeout: float = 0.8) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _configure_cloud_safe_persistence() -> None:
    """Fall back to in-memory persistence if PostgreSQL is unconfigured or unreachable."""
    explicit_backend = os.environ.get("ORBIT_PERSISTENCE_BACKEND", "").strip().lower()
    if explicit_backend == "memory":
        return

    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        from backend.core.config import get_settings

        settings = get_settings()
        dsn = (
            settings.database_url.get_secret_value().strip()
            if settings.database_url is not None
            else ""
        )

    if not dsn:
        os.environ["ORBIT_PERSISTENCE_BACKEND"] = "memory"
        os.environ["ORBIT_USE_POSTGRES_CHECKPOINTER"] = "false"
        return

    parsed = urlparse(dsn)
    host = parsed.hostname
    port = parsed.port or 5432
    if host and not _can_reach_host_port(host, port):
        os.environ["ORBIT_PERSISTENCE_BACKEND"] = "memory"
        os.environ["ORBIT_USE_POSTGRES_CHECKPOINTER"] = "false"


def _pick_free_port(preferred: int = 8000) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_backend_healthy(base_url: str) -> bool:
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/health", timeout=1.5)
        return resp.status_code == 200
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def _ensure_embedded_backend() -> str:
    """Start the FastAPI backend once in a daemon thread unless a remote backend is configured."""
    _load_streamlit_secrets_into_env()

    configured_url = os.environ.get("ORBIT_API_BASE_URL", "").strip()
    if configured_url:
        parsed = urlparse(configured_url)
        is_local = parsed.hostname in {"127.0.0.1", "localhost", None}
        if not is_local or _is_backend_healthy(configured_url):
            return configured_url.rstrip("/")
    elif _is_backend_healthy("http://127.0.0.1:8000"):
        return "http://127.0.0.1:8000"

    _configure_cloud_safe_persistence()

    from backend.core.config import get_settings

    get_settings.cache_clear()

    import uvicorn

    port = _pick_free_port(8000)
    base_url = f"http://127.0.0.1:{port}"
    os.environ["ORBIT_API_BASE_URL"] = base_url

    config = uvicorn.Config(
        "backend.main:app",
        host="127.0.0.1",
        port=port,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # Thread-safe in Streamlit worker threads

    thread = threading.Thread(
        target=server.run,
        name="orbit-embedded-fastapi",
        daemon=True,
    )
    thread.start()

    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        if _is_backend_healthy(base_url):
            return base_url
        if not thread.is_alive():
            break
        time.sleep(0.25)

    return base_url


def run_app() -> None:
    """Boot embedded FastAPI server (if needed) and launch the ORBIT Streamlit UI."""
    api_url = _ensure_embedded_backend()
    os.environ["ORBIT_API_BASE_URL"] = api_url
    if "api_base_url" not in st.session_state:
        st.session_state["api_base_url"] = api_url

    from frontend.streamlit_app import main as streamlit_main

    streamlit_main()


if __name__ == "__main__":
    run_app()
