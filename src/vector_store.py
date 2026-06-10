"""
Vector store management using FAISS + HuggingFace embeddings.

Each client gets its own isolated FAISS index stored under:
  data/vectorstores/<client_id>/

Public API:
  index_document(client_id, text, client_name, filename)  – chunk + embed + save
  retrieve_chunks(client_id, query, k)                    – similarity search
  retrieve_all_chunks(client_id, k)                       – fallback: top-k by order
  client_has_index(client_id)                             – check if index exists
"""
from pathlib import Path
from typing import List

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent / "data" / "vectorstores"
BASE_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_embeddings: HuggingFaceEmbeddings | None = None


def _get_embeddings() -> HuggingFaceEmbeddings:
    global _embeddings
    if _embeddings is None:
        _embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )
    return _embeddings


def _index_path(client_id: str) -> Path:
    return BASE_DIR / client_id


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def index_document(
    client_id: str,
    text: str,
    client_name: str = "",
    filename: str = "",
) -> int:
    """
    Chunk the given text, prepend metadata header to every chunk so that
    retrieval works even when the user refers to the client by name, then
    create embeddings and persist a FAISS index.

    Returns the number of chunks indexed.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    raw_chunks = splitter.split_text(text)
    if not raw_chunks:
        raise ValueError("Document produced zero text chunks after splitting.")

    # Build metadata header that gets prepended to every chunk.
    # This ensures the LLM/embeddings model understands which client
    # the chunk belongs to, even if the doc itself doesn't repeat the name.
    meta_header = (
        f"Client Name: {client_name}\n"
        f"Client ID: {client_id}\n"
        f"Document Type: Client Requirements\n"
        f"Uploaded File: {filename}\n"
        f"---\n"
    )
    enriched_chunks = [meta_header + chunk for chunk in raw_chunks]

    embeddings = _get_embeddings()
    index_dir = _index_path(client_id)
    index_dir.mkdir(parents=True, exist_ok=True)

    vectorstore = FAISS.from_texts(enriched_chunks, embeddings)
    vectorstore.save_local(str(index_dir))

    return len(enriched_chunks)


def retrieve_chunks(client_id: str, query: str, k: int = 6) -> List[str]:
    """
    Perform similarity search against the client's FAISS index.
    Returns top-k most relevant chunks.
    Raises FileNotFoundError if no index exists.
    """
    index_dir = _index_path(client_id)
    if not index_dir.exists():
        raise FileNotFoundError(
            f"No vector index found for client '{client_id}'. "
            "Please ask the admin to upload and index the requirements document first."
        )

    embeddings = _get_embeddings()
    vectorstore = FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    results = vectorstore.similarity_search(query, k=k)
    return [doc.page_content for doc in results]


def retrieve_all_chunks(client_id: str, k: int = 8) -> List[str]:
    """
    Fallback retrieval: return top-k chunks using a broad generic query.
    Used when targeted similarity search returns nothing useful.
    """
    generic_query = (
        "project overview requirements features functionality scope "
        "implementation specifications"
    )
    return retrieve_chunks(client_id, generic_query, k=k)


def client_has_index(client_id: str) -> bool:
    """Return True if a FAISS index already exists for the given client."""
    index_dir = _index_path(client_id)
    return (index_dir / "index.faiss").exists()
