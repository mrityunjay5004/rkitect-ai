"""FastAPI application entrypoint, lifecycle, middleware, and safe error handling."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.health import router as health_router
from app.api.reviews import router as reviews_router
from app.config import get_settings
from app.logging_config import get_logger, setup_logging
from app.models.db import engine, init_db


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Initialize logging and database tables on startup; dispose connections on shutdown."""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = get_logger("rkitect.app")
    init_db()
    logger.info("Application startup complete", extra={"status": "started"})
    try:
        yield
    finally:
        engine.dispose()
        logger.info("Application shutdown complete", extra={"status": "stopped"})


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = get_settings()
    application = FastAPI(
        title=settings.app_name,
        version="0.4.0",
        description="Agentic Architectural Design Review System",
        lifespan=lifespan,
    )
    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        logger = get_logger("rkitect.api")
        logger.error(
            "Unhandled internal error",
            extra={"error_code": type(exc).__name__, "status": "error"},
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": "An internal server error occurred.",
                "code": "internal_server_error",
            },
        )

    application.include_router(health_router)
    application.include_router(reviews_router)
    return application


app = create_app()
