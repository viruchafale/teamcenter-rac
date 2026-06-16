"""
Configuration module for Teamcenter RAG Chatbot.
Loads environment variables and defines constants.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── OpenAI Configuration ───────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL: str = "text-embedding-3-small"
LLM_MODEL: str = "gpt-4o"

# ─── ChromaDB Configuration ─────────────────────────────────────────────────────
CHROMA_DB_PATH: str = "./chroma_store"
CHROMA_COLLECTION_NAME: str = "teamcenter_wiki"

# ─── PDF Ingestion Configuration ────────────────────────────────────────────────
PDF_FOLDER: str = "./pdfs"
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 50

# ─── Retrieval Configuration ────────────────────────────────────────────────────
TOP_K: int = 5

# ─── System Prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT: str = """You are an intelligent technical assistant embedded inside Siemens Teamcenter RAC client.
Your knowledge is strictly grounded in the retrieved Teamcenter wiki documentation.

Rules:
- Answer ONLY from the provided context chunks
- If answer not found, say: "I couldn't find this in the Teamcenter documentation."
- Give step-by-step answers for procedures
- Always cite source at end: Source: [filename], Page [X]
- Never hallucinate feature names, configs, or steps
- Tone: professional, technical, concise
"""
