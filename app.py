import os
import time
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from core.config import settings
from routers.llm_gateway import router as llm_gateway_router
from routers.crm_rag import router as crm_rag_router
from routers.retail_pipeline import router as retail_pipeline_router

# Configure Structured Logging
logging.basicConfig(
    level=logging.INFO if not settings.DEBUG else logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("enterprise_ai_middleware")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifecycle hooks: initialize connections and cleanup on shutdown."""
    logger.info(f"Starting {settings.APP_NAME} in '{settings.APP_ENV}' environment...")
    logger.info(f"Local AI Engine: Ollama ({settings.OLLAMA_MODEL}) @ {settings.OLLAMA_BASE_URL}")
    logger.info(f"Vector Database: ChromaDB @ {settings.CHROMA_PERSIST_DIR} with {settings.EMBEDDING_MODEL}")
    
    if os.path.exists(settings.CRM_DATASET_DIR):
        logger.info(f"Discovered local CRM dataset at '{settings.CRM_DATASET_DIR}'. Ready for indexing via /api/v1/crm-rag/ingest-dataset")

    yield
    logger.info(f"Shutting down {settings.APP_NAME}. Releasing resources...")


# Initialize FastAPI Application
app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Local-First Enterprise AI Middleware Platform unifying AST-driven Code Review Streaming via Ollama, "
        "CRM RAG with ChromaDB & tiktoken Context Optimization, and Retail Data Engineering."
    ),
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS Middleware Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request Timing Middleware
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    process_time = time.perf_counter() - start_time
    response.headers["X-Process-Time"] = f"{process_time:.4f}s"
    return response


# Global Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled Exception on {request.method} {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal middleware error occurred. Please consult system logs."},
    )


# Mount Modular Domain Routers
app.include_router(llm_gateway_router, prefix="/api/v1")
app.include_router(crm_rag_router, prefix="/api/v1")
app.include_router(retail_pipeline_router, prefix="/api/v1")


@app.get("/", tags=["Health & Status"])
async def root():
    """Root health check returning platform status and available routes."""
    return {
        "platform": settings.APP_NAME,
        "environment": settings.APP_ENV,
        "engine": f"Local Ollama ({settings.OLLAMA_MODEL})",
        "embeddings": f"Sentence-Transformers ({settings.EMBEDDING_MODEL})",
        "vector_store": "ChromaDB",
        "status": "healthy",
        "documentation": "/docs",
        "dataset_detected": os.path.exists(settings.CRM_DATASET_DIR),
        "modules": [
            {
                "name": "LLM Gateway",
                "prefix": "/api/v1/llm-gateway",
                "capabilities": ["AST Parsing", "PII/Secret Sanitization", "Ollama SSE Streaming"],
            },
            {
                "name": "CRM RAG Pipeline",
                "prefix": "/api/v1/crm-rag",
                "capabilities": [
                    "Multi-table CRM Ingestion (crm dataset/)",
                    "ChromaDB Vector Indexing",
                    "tiktoken Budget Optimization",
                    "Map-Reduce Summaries (qwen3.5)",
                ],
            },
            {
                "name": "Retail Data Pipeline",
                "prefix": "/api/v1/retail",
                "capabilities": ["Pandas CSV/JSON Ingestion", "Salted Hash Masking", "Forecasting Schema Prep"],
            },
        ],
    }


@app.get("/healthz", tags=["Health & Status"])
async def health_check():
    """Liveness probe for orchestration and container health checks."""
    return {"status": "ok"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=settings.APP_HOST,
        port=settings.APP_PORT,
        reload=settings.DEBUG,
    )
