"""FastAPI application entrypoint for ORBIT AI."""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from backend.api.dependencies import (
    get_connector_service,
    get_connector_store,
    get_mcp_client,
    get_middleware_pipeline,
    get_multi_agent_workflow,
    get_mvp_orchestrator,
    get_universal_state_memory,
    get_vectorstore,
)
from backend.api.routes.agents import router as agents_router
from backend.api.routes.chat import router as chat_router
from backend.api.routes.connectors import router as connectors_router
from backend.api.routes.conversations import router as conversations_router
from backend.api.routes.health import router as health_router
from backend.api.routes.knowledge import router as knowledge_router
from backend.api.routes.mcp import router as mcp_router
from backend.api.routes.memory import router as memory_router
from backend.api.routes.metrics import router as metrics_router
from backend.api.routes.orbit import router as orbit_router
from backend.api.routes.planning import router as planning_router
from backend.api.routes.workflows import router as workflows_router
from backend.core.config import get_settings
from backend.core.exceptions import OrbitError
from backend.core.logging import configure_logging, get_logger


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize structured logging and verify startup configuration."""
    settings = get_settings()
    if settings.hf_token is not None:
        tok = settings.hf_token.get_secret_value().strip()
        if tok and not os.environ.get("HF_TOKEN"):
            os.environ["HF_TOKEN"] = tok
    configure_logging(
        level=settings.orbit_log_level,
        secrets=settings.get_secret_values(),
    )
    logger = get_logger("main")
    logger.info(
        "Starting %s v%s (env=%s, provider=%s, default_model=%s)",
        settings.orbit_app_name,
        settings.orbit_app_version,
        settings.orbit_env,
        settings.orbit_llm_provider,
        settings.orbit_default_model,
    )
    yield
    state_mem = get_universal_state_memory()
    if state_mem.db_manager is not None:
        state_mem.db_manager.close()
    # Clear cached singletons bound to the closed pool so fresh TestClients/restarts reopen cleanly
    get_connector_service.cache_clear()
    get_connector_store.cache_clear()
    get_mcp_client.cache_clear()
    get_middleware_pipeline.cache_clear()
    get_universal_state_memory.cache_clear()
    get_vectorstore.cache_clear()
    get_multi_agent_workflow.cache_clear()
    get_mvp_orchestrator.cache_clear()
    logger.info("Shutting down %s", settings.orbit_app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.orbit_app_name,
        version=settings.orbit_app_version,
        description="ORBIT AI - Autonomous Multi-Agent Personal Knowledge and Workflow Assistant",
        lifespan=lifespan,
    )

    @app.exception_handler(OrbitError)
    async def orbit_error_handler(_: Request, exc: OrbitError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    app.include_router(health_router)
    app.include_router(chat_router)
    app.include_router(conversations_router)
    app.include_router(planning_router)
    app.include_router(knowledge_router)
    app.include_router(agents_router)
    app.include_router(orbit_router)
    app.include_router(workflows_router)
    app.include_router(memory_router)
    app.include_router(metrics_router)
    app.include_router(mcp_router)
    app.include_router(connectors_router)
    return app


app = create_app()
