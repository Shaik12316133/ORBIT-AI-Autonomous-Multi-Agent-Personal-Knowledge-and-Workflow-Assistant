"""Production Render/Docker process supervisor launching FastAPI + Streamlit cleanly."""

from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

ROOT_DIR = Path(__file__).resolve().parents[1]


def _can_reach_postgres(dsn: str, timeout: float = 1.5) -> bool:
    try:
        parsed = urlparse(dsn)
        host = parsed.hostname
        port = parsed.port or 5432
        if not host:
            return False
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _prepare_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT_DIR) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    env.setdefault("ORBIT_API_BASE_URL", "http://127.0.0.1:8000")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    dsn = env.get("DATABASE_URL", "").strip()
    if not dsn or not _can_reach_postgres(dsn):
        env["ORBIT_PERSISTENCE_BACKEND"] = "memory"
        env["ORBIT_USE_POSTGRES_CHECKPOINTER"] = "false"
    return env


def _wait_for_backend(base_url: str, proc: subprocess.Popen[bytes], timeout_s: float = 35.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"FastAPI backend exited early with code {proc.returncode}.")
        try:
            resp = httpx.get(health_url, timeout=1.5)
            if resp.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"Timed out waiting for FastAPI health check at {health_url}.")


def main() -> int:
    env = _prepare_env()
    port = env.get("PORT", "8501").strip() or "8501"
    backend_port = "8000"
    api_url = f"http://127.0.0.1:{backend_port}"
    env["ORBIT_API_BASE_URL"] = api_url

    backend_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "backend.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        backend_port,
        "--log-level",
        "info",
    ]
    frontend_cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "frontend/streamlit_app.py",
        "--server.port",
        port,
        "--server.address",
        "0.0.0.0",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--server.enableCORS",
        "false",
        "--server.enableXsrfProtection",
        "false",
    ]

    print(f"[ORBIT Render Launcher] Starting FastAPI backend on {api_url}...", flush=True)
    backend_proc = subprocess.Popen(backend_cmd, cwd=str(ROOT_DIR), env=env)
    frontend_proc: subprocess.Popen[bytes] | None = None

    def _shutdown(*_: object) -> None:
        for p in (frontend_proc, backend_proc):
            if p is not None and p.poll() is None:
                p.terminate()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        _wait_for_backend(api_url, backend_proc)
        print(
            f"[ORBIT Render Launcher] FastAPI healthy. Starting Streamlit UI on 0.0.0.0:{port}...",
            flush=True,
        )
        frontend_proc = subprocess.Popen(frontend_cmd, cwd=str(ROOT_DIR), env=env)

        while True:
            b_code = backend_proc.poll()
            f_code = frontend_proc.poll()
            if f_code is not None:
                return int(f_code)
            if b_code is not None:
                return int(b_code) or 1
            time.sleep(0.5)
    finally:
        _shutdown()
        for p in (frontend_proc, backend_proc):
            if p is not None and p.poll() is None:
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    raise SystemExit(main())
