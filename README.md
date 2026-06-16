# 🤖 Teamcenter RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot backend for querying Siemens Teamcenter wiki documentation in PDF format. Built with **FastAPI**, **LangChain**, **ChromaDB**, and **OpenAI GPT-4o**.

---

## 📁 Project Structure

```
teamcenter-rag/
├── main.py              # FastAPI app + endpoints
├── ingest.py            # PDF chunking + embedding + ChromaDB storage
├── rag_chain.py         # LangChain RAG chain with GPT-4o
├── config.py            # API keys, constants
├── requirements.txt     # Python dependencies
├── .env.example         # Environment variable template
├── .gitignore
├── pdfs/                # Drop Teamcenter wiki PDFs here
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
cd teamcenter-rag
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-your-actual-key-here
```

### 3. Add your PDFs

Drop your Teamcenter wiki PDF files into the `pdfs/` folder:

```bash
cp ~/Downloads/teamcenter_admin_guide.pdf ./pdfs/
cp ~/Downloads/rac_config_wiki.pdf ./pdfs/
```

### 4. Ingest the documents

Run the ingestion pipeline to parse, chunk, embed, and store the PDFs:

```bash
python ingest.py
```

Or trigger it via the API after the server is running:

```bash
curl -X POST http://localhost:8000/ingest
```

### 5. Start the API server

```bash
uvicorn main:app --reload --port 8000
```

The API will be available at `http://localhost:8000`.  
Interactive docs at `http://localhost:8000/docs`.

---

## 📡 API Endpoints

### `GET /health` — Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{ "status": "ok" }
```

### `POST /query` — Ask a Question

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I configure RAC client preferences?"}'
```

Response:
```json
{
  "answer": "To configure RAC client preferences, follow these steps:\n1. Open the Teamcenter Rich Application Client...\n\nSource: teamcenter_admin_guide.pdf, Page 42",
  "sources": [
    { "file": "teamcenter_admin_guide.pdf", "page": 42 },
    { "file": "rac_config_wiki.pdf", "page": 17 }
  ]
}
```

### `POST /ingest` — Trigger Ingestion

```bash
curl -X POST http://localhost:8000/ingest
```

Response:
```json
{
  "status": "success",
  "message": "Ingestion completed successfully.",
  "pages": 156,
  "chunks": 1240
}
```

---

## ⚙️ Configuration

All configuration lives in `config.py` and reads from environment variables:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `LLM_MODEL` | `gpt-4o` | OpenAI chat model |
| `CHROMA_DB_PATH` | `./chroma_store` | Local ChromaDB storage path |
| `CHROMA_COLLECTION_NAME` | `teamcenter_wiki` | ChromaDB collection name |
| `PDF_FOLDER` | `./pdfs` | Folder containing source PDFs |
| `CHUNK_SIZE` | `500` | Characters per text chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between adjacent chunks |
| `TOP_K` | `5` | Number of chunks to retrieve per query |

---

## 🏗️ Architecture

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│  PDF Files   │────▶│  ingest.py   │────▶│   ChromaDB    │
│  (pdfs/)     │     │  PyMuPDF +   │     │  (vector DB)  │
│              │     │  LangChain   │     │               │
└─────────────┘     └──────────────┘     └───────┬───────┘
                                                  │
┌─────────────┐     ┌──────────────┐              │
│   Client     │────▶│   main.py    │──────────────┤
│  (Eclipse    │     │  FastAPI     │              │
│   Plugin)    │◀────│              │     ┌────────▼───────┐
└─────────────┘     └──────────────┘     │  rag_chain.py  │
                                          │  LangChain +   │
                                          │  GPT-4o        │
                                          └────────────────┘
```

---

## 📝 Notes

- **CORS** is enabled for all origins to support the Eclipse plugin integration.
- The system prompt enforces strict grounding — the LLM will only answer from the retrieved context and will explicitly say so when information is not found.
- Re-running ingestion will **add** to the existing vector store. To start fresh, delete the `chroma_store/` directory before re-ingesting.
