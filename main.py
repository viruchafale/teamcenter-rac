"""
Teamcenter RAG Chatbot — FastAPI Application.

Endpoints:
  GET  /health  → Health check
  POST /query   → Ask a question against the Teamcenter wiki
  POST /ingest  → Trigger the PDF ingestion pipeline
"""

import logging
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag_chain import query_rag
from ingest import run_ingestion_pipeline

# ─── Logging ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Lifespan ────────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup / shutdown hooks."""
    logger.info("🚀 Teamcenter RAG Chatbot API is starting …")
    yield
    logger.info("🛑 Teamcenter RAG Chatbot API is shutting down …")


# ─── FastAPI App ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Teamcenter RAG Chatbot",
    description=(
        "A Retrieval-Augmented Generation chatbot backed by Siemens Teamcenter "
        "wiki documentation. Upload PDFs, ingest them into a vector store, "
        "and query with natural language."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS (allow Eclipse plugin & any frontend) ─────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Models ───────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Payload for the /query endpoint."""
    question: str = Field(
        ...,
        min_length=1,
        description="The natural-language question to ask the Teamcenter knowledge base.",
        json_schema_extra={"example": "How do I configure the RAC client preferences?"},
    )


class SourceCitation(BaseModel):
    """A single source citation returned alongside an answer."""
    file: str = Field(..., description="PDF filename the chunk was extracted from.")
    page: int = Field(..., description="1-indexed page number within the PDF.")


class QueryResponse(BaseModel):
    """Payload returned by the /query endpoint."""
    answer: str = Field(..., description="The generated answer grounded in retrieved context.")
    sources: list[SourceCitation] = Field(
        default_factory=list,
        description="List of source citations used to generate the answer.",
    )


class IngestResponse(BaseModel):
    """Payload returned by the /ingest endpoint."""
    status: str
    message: str
    pages: int = 0
    chunks: int = 0


class HealthResponse(BaseModel):
    """Payload returned by the /health endpoint."""
    status: str = "ok"


# ─── Endpoints ───────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health Check",
    tags=["System"],
)
async def health_check():
    """Return a simple health-check response."""
    return HealthResponse(status="ok")


@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the Teamcenter Knowledge Base",
    tags=["RAG"],
)
async def query_endpoint(request: QueryRequest):
    """
    Accept a natural-language question and return an answer
    grounded in the ingested Teamcenter wiki PDFs, along with
    source citations.
    """
    try:
        logger.info("📨 Query received: %s", request.question)
        result = await query_rag(request.question)
        logger.info("✅ Answer generated with %d source(s).", len(result.get("sources", [])))
        return QueryResponse(**result)
    except ValueError as ve:
        logger.error("Configuration error: %s", ve)
        raise HTTPException(status_code=500, detail=str(ve))
    except Exception as exc:
        logger.error("Query failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"An error occurred while processing your query: {exc}",
        )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest PDFs into the Vector Store",
    tags=["Ingestion"],
)
async def ingest_endpoint():
    """
    Trigger the full ingestion pipeline:
    read PDFs → chunk → embed → store in ChromaDB.
    """
    try:
        logger.info("📥 Ingestion triggered via API.")
        result = run_ingestion_pipeline()
        return IngestResponse(**result)
    except ValueError as ve:
        logger.error("Configuration error: %s", ve)
        raise HTTPException(status_code=500, detail=str(ve))
    except Exception as exc:
        logger.error("Ingestion failed: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Ingestion pipeline failed: {exc}",
        )


# ─── Chat UI ─────────────────────────────────────────────────────────────────────

STATIC_DIR = Path(__file__).parent / "static"


@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the chat UI at the root URL."""
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─── CLI Entry Point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
