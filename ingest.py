"""
PDF Ingestion Pipeline for Teamcenter RAG Chatbot.

Reads all PDFs from the configured folder, chunks the text,
generates embeddings via OpenAI, and stores them in ChromaDB.
"""

import os
import logging
from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME,
    PDF_FOLDER,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

# ─── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── PDF Extraction ─────────────────────────────────────────────────────────────

def extract_documents_from_pdfs(pdf_folder: str) -> list[Document]:
    """
    Read every PDF in *pdf_folder* and return a flat list of
    LangChain Document objects — one per page — with metadata
    tracking the source filename and page number.
    """
    documents: list[Document] = []
    pdf_path = Path(pdf_folder)

    if not pdf_path.exists():
        logger.warning("PDF folder '%s' does not exist. Creating it …", pdf_folder)
        pdf_path.mkdir(parents=True, exist_ok=True)
        return documents

    pdf_files = sorted(pdf_path.glob("*.pdf"))
    if not pdf_files:
        logger.warning("No PDF files found in '%s'.", pdf_folder)
        return documents

    for pdf_file in pdf_files:
        logger.info("📄 Processing: %s", pdf_file.name)
        try:
            doc = fitz.open(str(pdf_file))
            page_count = len(doc)
            for page_num in range(page_count):
                page = doc[page_num]
                text = page.get_text("text")
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={
                                "source": pdf_file.name,
                                "page": page_num + 1,  # 1-indexed
                            },
                        )
                    )
            doc.close()
            logger.info("   ✔ Extracted %d pages from %s", page_count, pdf_file.name)
        except Exception as exc:
            logger.error("   ✘ Failed to process %s: %s", pdf_file.name, exc)

    logger.info("Total raw documents (pages): %d", len(documents))
    return documents


# ─── Chunking ────────────────────────────────────────────────────────────────────

def chunk_documents(documents: list[Document]) -> list[Document]:
    """
    Split page-level documents into smaller overlapping chunks
    while preserving the original metadata on each chunk.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(documents)
    logger.info("Chunked into %d pieces (chunk_size=%d, overlap=%d)",
                len(chunks), CHUNK_SIZE, CHUNK_OVERLAP)
    return chunks


# ─── Embedding + ChromaDB Storage ───────────────────────────────────────────────

def store_in_chromadb(chunks: list[Document]) -> Chroma:
    """
    Generate embeddings for every chunk and persist them in a
    local ChromaDB collection.
    """
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )

    logger.info("Generating embeddings and storing in ChromaDB at '%s' …", CHROMA_DB_PATH)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_DB_PATH,
    )

    logger.info("✅ Successfully stored %d chunks in collection '%s'.",
                len(chunks), CHROMA_COLLECTION_NAME)
    return vectorstore


# ─── Full Pipeline ──────────────────────────────────────────────────────────────

def run_ingestion_pipeline() -> dict:
    """
    End-to-end ingestion: extract → chunk → embed → store.
    Returns a summary dict with counts.
    """
    logger.info("═══════════════════════════════════════════════════")
    logger.info("  Teamcenter RAG — Ingestion Pipeline Started")
    logger.info("═══════════════════════════════════════════════════")

    # Step 1 — Extract
    documents = extract_documents_from_pdfs(PDF_FOLDER)
    if not documents:
        msg = "No documents extracted. Add PDFs to the '{}' folder.".format(PDF_FOLDER)
        logger.warning(msg)
        return {"status": "warning", "message": msg, "pages": 0, "chunks": 0}

    # Step 2 — Chunk
    chunks = chunk_documents(documents)

    # Step 3 — Embed & Store
    store_in_chromadb(chunks)

    summary = {
        "status": "success",
        "message": "Ingestion completed successfully.",
        "pages": len(documents),
        "chunks": len(chunks),
    }
    logger.info("═══════════════════════════════════════════════════")
    logger.info("  Pipeline Complete — %d pages → %d chunks", len(documents), len(chunks))
    logger.info("═══════════════════════════════════════════════════")
    return summary


# ─── CLI Entry Point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_ingestion_pipeline()
