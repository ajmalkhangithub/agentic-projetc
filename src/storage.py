"""
Persistent storage layer using JSON files.

Stores:
  • clients   – data/metadata/clients.json
  • users     – data/metadata/users.json
  • chats     – data/chats/<user_id>/<client_id>/<thread_id>.json

All functions are thread-safe enough for a single-process Streamlit app.
"""
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Base paths
# ---------------------------------------------------------------------------

META_DIR = Path(__file__).resolve().parent.parent / "data" / "metadata"
CHATS_DIR = Path(__file__).resolve().parent.parent / "data" / "chats"
UPLOADS_DIR = Path(__file__).resolve().parent.parent / "data" / "uploads"

for _d in (META_DIR, CHATS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CLIENTS_FILE = META_DIR / "clients.json"
USERS_FILE = META_DIR / "users.json"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _read_json(path: Path) -> Any:
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------

def get_all_clients() -> Dict[str, dict]:
    """Return dict of {client_id: client_info}."""
    return _read_json(CLIENTS_FILE)


def get_client(client_id: str) -> Optional[dict]:
    return get_all_clients().get(client_id)


def create_client(name: str) -> dict:
    """Create a new client and return its record."""
    clients = get_all_clients()
    # Normalise name → simple slug for id
    client_id = name.strip().lower().replace(" ", "_").replace("-", "_")
    # Ensure uniqueness
    base_id = client_id
    counter = 1
    while client_id in clients:
        client_id = f"{base_id}_{counter}"
        counter += 1

    record = {
        "client_id": client_id,
        "name": name.strip(),
        "created_at": _now(),
        "has_document": False,
        "document_filename": None,
        "document_uploaded_at": None,
        "chunk_count": 0,
    }
    clients[client_id] = record
    _write_json(CLIENTS_FILE, clients)
    return record


def update_client_document(
    client_id: str,
    filename: str,
    chunk_count: int,
) -> None:
    """Mark a client as having an indexed document."""
    clients = get_all_clients()
    if client_id not in clients:
        raise KeyError(f"Client '{client_id}' not found.")
    clients[client_id].update(
        {
            "has_document": True,
            "document_filename": filename,
            "document_uploaded_at": _now(),
            "chunk_count": chunk_count,
        }
    )
    _write_json(CLIENTS_FILE, clients)


# ---------------------------------------------------------------------------
# Users  (simple simulation – no passwords)
# ---------------------------------------------------------------------------

def get_all_users() -> Dict[str, dict]:
    return _read_json(USERS_FILE)


def get_or_create_user(username: str, role: str) -> dict:
    """Return existing user record or create one."""
    users = get_all_users()
    user_id = username.strip().lower().replace(" ", "_")
    if user_id not in users:
        users[user_id] = {
            "user_id": user_id,
            "username": username.strip(),
            "role": role,
            "created_at": _now(),
        }
        _write_json(USERS_FILE, users)
    return users[user_id]


# ---------------------------------------------------------------------------
# Chat sessions
# ---------------------------------------------------------------------------

def _chat_path(user_id: str, client_id: str, thread_id: str) -> Path:
    directory = CHATS_DIR / user_id / client_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{thread_id}.json"


def new_thread_id() -> str:
    return str(uuid.uuid4())


def save_chat(
    user_id: str,
    client_id: str,
    thread_id: str,
    messages: List[dict],
    title: Optional[str] = None,
) -> None:
    """Persist the full message list for a chat session."""
    path = _chat_path(user_id, client_id, thread_id)
    existing: dict = {}
    if path.exists():
        existing = _read_json(path)

    record = {
        "thread_id": thread_id,
        "user_id": user_id,
        "client_id": client_id,
        "title": title or (messages[0]["content"][:60] if messages else "New Chat"),
        "created_at": existing.get("created_at", _now()),
        "updated_at": _now(),
        "messages": messages,
    }
    _write_json(path, record)


def load_chat(user_id: str, client_id: str, thread_id: str) -> Optional[dict]:
    path = _chat_path(user_id, client_id, thread_id)
    if not path.exists():
        return None
    return _read_json(path)


def list_user_chats(user_id: str, client_id: Optional[str] = None) -> List[dict]:
    """
    Return a list of chat summaries belonging to user_id.
    Optionally filter by client_id.
    Results are sorted newest-first.
    """
    user_dir = CHATS_DIR / user_id
    if not user_dir.exists():
        return []

    summaries: List[dict] = []
    search_dirs = (
        [user_dir / client_id] if client_id else list(user_dir.iterdir())
    )
    for client_dir in search_dirs:
        if not client_dir.is_dir():
            continue
        for chat_file in client_dir.glob("*.json"):
            data = _read_json(chat_file)
            summaries.append(
                {
                    "thread_id": data.get("thread_id", ""),
                    "client_id": data.get("client_id", ""),
                    "title": data.get("title", "Untitled"),
                    "updated_at": data.get("updated_at", ""),
                    "message_count": len(data.get("messages", [])),
                }
            )

    summaries.sort(key=lambda x: x["updated_at"], reverse=True)
    return summaries


def delete_chat(user_id: str, client_id: str, thread_id: str) -> bool:
    path = _chat_path(user_id, client_id, thread_id)
    if path.exists():
        path.unlink()
        return True
    return False


# ---------------------------------------------------------------------------
# Upload helper – save raw bytes to disk
# ---------------------------------------------------------------------------

def save_upload(client_id: str, filename: str, content: bytes) -> str:
    """
    Save an uploaded file to data/uploads/<client_id>/<filename>.
    Returns the full path as a string.
    """
    dest_dir = UPLOADS_DIR / client_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / filename
    with open(dest, "wb") as fh:
        fh.write(content)
    return str(dest)
