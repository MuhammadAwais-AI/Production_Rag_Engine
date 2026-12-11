import logging
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.dependencies import create_rag_chain
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging import setup_logging

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    setup_logging(cfg.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        logger.info("Initializing %s v%s...", cfg.app_name, cfg.app_version)
        application.state.settings = cfg
        application.state.index_lock = threading.RLock()
        application.state.rag_chain = create_rag_chain(
            settings=cfg,
            allow_empty_db=True,
            allow_missing_llm=True,
        )
        logger.info("%s initialized successfully.", cfg.app_name)
        yield
        logger.info("Shutting down %s.", cfg.app_name)

    application = FastAPI(
        title=cfg.app_name,
        description="Document-based question answering API using hybrid retrieval, reranking, and Gemini.",
        version=cfg.app_version,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(router)
    return application


app = create_app()
