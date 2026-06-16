"""
LangChain RAG Chain for Teamcenter Knowledge Base.

Builds a retrieval-augmented generation chain that:
  1. Retrieves the top-K most relevant chunks from ChromaDB
  2. Feeds them as context into GPT-4o with a strict system prompt
  3. Returns the answer along with source citations
"""

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from config import (
    OPENAI_API_KEY,
    EMBEDDING_MODEL,
    LLM_MODEL,
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME,
    TOP_K,
    SYSTEM_PROMPT,
)


# ─── Vector Store & Retriever ───────────────────────────────────────────────────

def get_vectorstore() -> Chroma:
    """Load the persisted ChromaDB vectorstore."""
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
    )

    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings,
    )
    return vectorstore


def get_retriever():
    """Return a retriever that fetches the top-K similar chunks."""
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )


# ─── RAG Chain ──────────────────────────────────────────────────────────────────

RAG_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", """Use the following context chunks from the Teamcenter wiki to answer the question.

--- CONTEXT START ---
{context}
--- CONTEXT END ---

Question: {question}

Provide a clear, concise answer based strictly on the context above. 
Include source citations at the end of your answer."""),
])


def format_docs(docs) -> str:
    """
    Format retrieved documents into a single context string,
    each prefixed with its source metadata.
    """
    formatted_chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        formatted_chunks.append(
            f"[Chunk {i}] Source: {source}, Page {page}\n{doc.page_content}"
        )
    return "\n\n".join(formatted_chunks)


def extract_sources(docs) -> list[dict]:
    """
    Extract unique source citations from retrieved documents.
    Returns a list of dicts with 'file' and 'page' keys.
    """
    seen = set()
    sources = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", 0)
        key = (source, page)
        if key not in seen:
            seen.add(key)
            sources.append({"file": source, "page": page})
    return sources


def build_rag_chain():
    """
    Build and return the LangChain RAG chain.

    Pipeline:
      question → retriever → format context → prompt → LLM → parse output
    """
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )

    retriever = get_retriever()

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        openai_api_key=OPENAI_API_KEY,
    )

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | RAG_PROMPT_TEMPLATE
        | llm
        | StrOutputParser()
    )

    return rag_chain


async def query_rag(question: str) -> dict:
    """
    High-level function called by the API.

    Returns:
        {
            "answer": "...",
            "sources": [{"file": "...", "page": N}, ...]
        }
    """
    if not OPENAI_API_KEY:
        raise ValueError(
            "OPENAI_API_KEY is not set. "
            "Add it to your .env file or export it as an environment variable."
        )

    retriever = get_retriever()

    # Retrieve relevant documents
    docs = retriever.invoke(question)

    # Extract sources before building the answer
    sources = extract_sources(docs)

    # Build context string
    context = format_docs(docs)

    # Build LLM
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        openai_api_key=OPENAI_API_KEY,
    )

    # Build prompt
    messages = RAG_PROMPT_TEMPLATE.format_messages(
        context=context,
        question=question,
    )

    # Get LLM response
    response = await llm.ainvoke(messages)
    answer = response.content

    return {
        "answer": answer,
        "sources": sources,
    }
