from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from src.api.routers import ops, system
from src.api.middleware import RequestContextMiddleware
from src.api.errors import tensor_twin_exception_handler, global_exception_handler
from src.utils.exceptions import TensorTwinError
from src.config.settings import settings
from src.storage.postgres_db import init_db
from src.utils.logger import setup_logger
from contextlib import asynccontextmanager
from fastapi.middleware.gzip import GZipMiddleware
from src.core.ingestion import IngestionService
from src.core.search import SearchService

# Global Service Singletons
ingestion_service: IngestionService = None
search_service: SearchService = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Optimization: Load heavy ML models once during startup.
    """
    global ingestion_service, search_service
    logger.info("🧠 Loading ML Models into Memory...")
    
    # Instantiate services (which triggers Model loading)
    ingestion_service = IngestionService()
    search_service = SearchService()
    
    logger.info("✅ Models Loaded. API Ready.")
    yield
    # Cleanup if needed
    logger.info("🛑 Shutting down...")

logger = setup_logger("api.main")

def create_app() -> FastAPI:
    app = FastAPI(
        title="TensorTwin Enterprise API",
        version="1.0.0",
        description="High-fidelity Identity Embedding Platform",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan
    )

    # 1. CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. Custom Middleware (Logging/Tracing)
    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # 3. Exception Handlers
    app.add_exception_handler(TensorTwinError, tensor_twin_exception_handler)
    app.add_exception_handler(Exception, global_exception_handler)

    # 4. Routes
    app.include_router(system.router, tags=["System"])
    app.include_router(ops.router, prefix="/v1", tags=["Operations"])

    # 5. Startup Events
    @app.on_event("startup")
    def startup_event():
        logger.info(f"🚀 Starting TensorTwin. Env: Production. Device: Checking...")
        init_db()
        # Initialize Metrics
        Instrumentator().instrument(app).expose(app)

    return app

app = create_app()

# Dependency Override for Routers
def get_global_ingestion_service():
    return ingestion_service

def get_global_search_service():
    return search_service

if __name__ == "__main__":
    import uvicorn
    # Use standard factory string for reload support in dev, but direct object here
    uvicorn.run(app, host="0.0.0.0", port=8000)