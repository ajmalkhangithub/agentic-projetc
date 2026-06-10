"""
Client Requirements AI Bot — Streamlit UI
Run with:  streamlit run app.py
"""
# Load .env before anything else
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

st.set_page_config(
    page_title="Client Requirements AI Bot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.auth import (
    require_login, is_admin, current_user_id,
    current_username, current_role, logout,
)
from src.storage import (
    get_all_clients, get_client, create_client,
    update_client_document, save_upload,
    save_chat, load_chat, list_user_chats, new_thread_id,
)
from src.document_loader import load_from_bytes
from src.vector_store import index_document, client_has_index
from src.graph import run_graph
from src.utils import messages_to_txt, messages_to_json, truncate


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def _init_session() -> None:
    defaults = {
        "selected_client_id": None,
        "current_thread_id": None,
        "chat_messages": [],
        "chat_title": "New Chat",
        "show_debug": False,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------------------------
# Admin portal
# ---------------------------------------------------------------------------

def _render_admin_portal() -> None:
    st.title("🛠️ Admin Portal")
    st.markdown("Manage clients and upload their requirements documents.")

    tab_client, tab_upload, tab_clients_list = st.tabs(
        ["➕ Create Client", "📤 Upload Document", "📋 All Clients"]
    )

    # ---- Create client ----
    with tab_client:
        st.subheader("Create a New Client")
        with st.form("create_client_form"):
            client_name_input = st.text_input(
                "Client Name", placeholder="e.g. Allied Pro"
            )
            submitted = st.form_submit_button("Create Client")
        if submitted:
            if client_name_input.strip():
                try:
                    new_client = create_client(client_name_input)
                    st.success(
                        f"✅ Client **{new_client['name']}** created "
                        f"(ID: `{new_client['client_id']}`)"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Error: {exc}")
            else:
                st.warning("Please enter a client name.")

    # ---- Upload document ----
    with tab_upload:
        st.subheader("Upload Requirements Document")
        clients = get_all_clients()
        if not clients:
            st.warning("No clients exist yet. Create a client first.")
        else:
            client_options = {v["name"]: k for k, v in clients.items()}
            target_name = st.selectbox(
                "Select Client", list(client_options.keys()), key="upload_client_sel"
            )
            target_id = client_options[target_name]

            # Warn if re-indexing will overwrite existing index
            if client_has_index(target_id):
                st.info(
                    "ℹ️ This client already has an indexed document. "
                    "Uploading a new file will **replace** the existing index."
                )

            uploaded_file = st.file_uploader(
                "Upload requirements document",
                type=["pdf", "docx", "txt"],
                help="Supported formats: PDF, DOCX, TXT",
            )

            if uploaded_file is not None:
                file_bytes = uploaded_file.read()
                st.info(
                    f"📄 **{uploaded_file.name}** "
                    f"({len(file_bytes) / 1024:.1f} KB) — ready to index"
                )

                if st.button("📥 Index Document", type="primary"):
                    with st.spinner(
                        "Extracting text and building vector index… "
                        "(first run downloads embedding model ~90 MB)"
                    ):
                        try:
                            text = load_from_bytes(file_bytes, uploaded_file.name)
                            if not text.strip():
                                st.error("The document appears to be empty.")
                                st.stop()

                            save_upload(target_id, uploaded_file.name, file_bytes)

                            # Pass client_name and filename so every chunk gets
                            # metadata prepended for better retrieval
                            chunk_count = index_document(
                                client_id=target_id,
                                text=text,
                                client_name=target_name,
                                filename=uploaded_file.name,
                            )
                            update_client_document(
                                target_id, uploaded_file.name, chunk_count
                            )

                            st.success(
                                f"✅ Document indexed successfully!\n\n"
                                f"- **Client:** {target_name}\n"
                                f"- **File:** {uploaded_file.name}\n"
                                f"- **Chunks indexed:** {chunk_count}"
                            )

                            with st.expander("📖 Document Preview (first 1 000 chars)"):
                                st.text(text[:1000] + ("…" if len(text) > 1000 else ""))

                        except Exception as exc:
                            st.error(f"Failed to index document: {exc}")

    # ---- All clients ----
    with tab_clients_list:
        st.subheader("All Clients")
        clients = get_all_clients()
        if not clients:
            st.info("No clients yet.")
        else:
            for cid, cinfo in clients.items():
                has_doc = cinfo.get("has_document", False)
                status = "✅ Document indexed" if has_doc else "⚠️ No document uploaded"
                with st.expander(f"**{cinfo['name']}** — {status}"):
                    st.json(cinfo)


# ---------------------------------------------------------------------------
# User portal
# ---------------------------------------------------------------------------

def _render_user_portal() -> None:
    st.title("🤖 Client Requirements AI Bot")

    client_id = st.session_state.selected_client_id

    if not client_id:
        st.info("👈 Please select a client from the sidebar to start chatting.")
        return

    client_info = get_client(client_id)
    if not client_info:
        st.error("Selected client not found.")
        return

    client_name = client_info.get("name", client_id)

    if not client_has_index(client_id):
        st.warning(
            f"⚠️ No requirements document has been indexed for "
            f"**{client_name}** yet. "
            "Please ask an admin to upload and index the document."
        )
        return

    if not st.session_state.current_thread_id:
        st.session_state.current_thread_id = new_thread_id()

    # Header
    st.subheader(f"💬 Chat — {client_name}")
    st.caption(
        f"Document: `{client_info.get('document_filename', 'N/A')}` | "
        f"Thread: `{st.session_state.current_thread_id[:8]}…`"
    )

    # Debug toggle (shown as a small checkbox in the main area)
    show_debug = st.checkbox(
        "🔍 Show debug info",
        value=st.session_state.show_debug,
        key="debug_toggle",
        help="Show intent, retrieval query, confidence score and retry count",
    )
    st.session_state.show_debug = show_debug

    # Display existing messages
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Chat input
    user_input = st.chat_input(
        f"Ask anything about {client_name}'s requirements…"
    )

    if user_input:
        # Show user bubble immediately
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.chat_messages.append(
            {"role": "user", "content": user_input}
        )

        # Run LangGraph
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    result = run_graph(
                        question=user_input,
                        user_id=current_user_id(),
                        role=current_role(),
                        client_id=client_id,
                        client_name=client_name,
                        thread_id=st.session_state.current_thread_id,
                        chat_history=st.session_state.chat_messages[:-1],
                    )
                    bot_response = result.get("final_response", "No response generated.")
                    intent_detected   = result.get("intent", "")
                    retrieval_query   = result.get("retrieval_query", "")
                    num_chunks        = len(result.get("retrieved_docs", []))
                    confidence        = result.get("confidence_score", 1.0)
                    retry_count       = result.get("retry_count", 0)

                except Exception as exc:
                    bot_response    = f"❌ An error occurred: {exc}"
                    intent_detected = "error"
                    retrieval_query = ""
                    num_chunks      = 0
                    confidence      = 0.0
                    retry_count     = 0

            st.markdown(bot_response)

            # Debug panel — shown only when checkbox is ticked
            if st.session_state.show_debug:
                with st.expander("🔍 LangGraph Debug Info", expanded=True):
                    col1, col2, col3, col4 = st.columns(4)
                    col1.metric("Intent", intent_detected)
                    col2.metric("Chunks Retrieved", num_chunks)
                    col3.metric("Confidence", f"{confidence:.0%}")
                    col4.metric("Retries", retry_count)
                    if retrieval_query:
                        st.markdown(f"**Retrieval query:** `{retrieval_query}`")
                    st.markdown(
                        f"**Thread ID:** `{st.session_state.current_thread_id}`"
                    )

        st.session_state.chat_messages.append(
            {"role": "assistant", "content": bot_response}
        )

        # Set chat title from first user message
        if len(st.session_state.chat_messages) == 2:
            st.session_state.chat_title = truncate(user_input, 60)

        # Persist chat to disk
        save_chat(
            user_id=current_user_id(),
            client_id=client_id,
            thread_id=st.session_state.current_thread_id,
            messages=st.session_state.chat_messages,
            title=st.session_state.chat_title,
        )

        st.rerun()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not require_login():
        st.stop()

    _init_session()

    # ---- Sidebar ----
    with st.sidebar:
        st.markdown(f"### 👤 {current_username()}")
        st.markdown(f"Role: `{current_role()}`")

        if st.button("🚪 Logout", use_container_width=True):
            logout()
            st.rerun()

        st.divider()

        # Client selector
        clients = get_all_clients()
        client_options = {v["name"]: k for k, v in clients.items()}

        if client_options:
            selected_name = st.selectbox(
                "📁 Select Client",
                options=list(client_options.keys()),
                key="client_selector",
            )
            selected_client_id = client_options[selected_name]

            if st.session_state.selected_client_id != selected_client_id:
                st.session_state.selected_client_id = selected_client_id
                st.session_state.current_thread_id = None
                st.session_state.chat_messages = []
        else:
            if not is_admin():
                st.info("No clients yet. Please wait for an admin to create one.")
            selected_client_id = None
            st.session_state.selected_client_id = None

        st.divider()

        # Chat history (private per user)
        st.markdown("#### 💬 My Chats")
        if st.button("➕ New Chat", use_container_width=True):
            st.session_state.current_thread_id = new_thread_id()
            st.session_state.chat_messages = []
            st.session_state.chat_title = "New Chat"
            st.rerun()

        user_chats = list_user_chats(
            current_user_id(),
            client_id=st.session_state.selected_client_id,
        )
        for chat in user_chats[:20]:
            label = truncate(chat["title"], 35)
            if st.button(f"🗨 {label}", key=f"chat_{chat['thread_id']}", use_container_width=True):
                loaded = load_chat(
                    current_user_id(),
                    chat["client_id"],
                    chat["thread_id"],
                )
                if loaded:
                    st.session_state.current_thread_id = chat["thread_id"]
                    st.session_state.selected_client_id = chat["client_id"]
                    st.session_state.chat_messages = loaded.get("messages", [])
                    st.session_state.chat_title = loaded.get("title", "Chat")
                    st.rerun()

        # Download / export chat
        if st.session_state.chat_messages:
            st.divider()
            st.markdown("#### 📥 Download Chat")
            msgs = st.session_state.chat_messages
            meta = {
                "user_id": current_user_id(),
                "client_id": st.session_state.selected_client_id,
                "thread_id": st.session_state.current_thread_id,
            }
            thread_short = (st.session_state.current_thread_id or "chat")[:8]
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    label="TXT",
                    data=messages_to_txt(msgs),
                    file_name=f"chat_{thread_short}.txt",
                    mime="text/plain",
                    use_container_width=True,
                )
            with col2:
                st.download_button(
                    label="JSON",
                    data=messages_to_json(msgs, meta),
                    file_name=f"chat_{thread_short}.json",
                    mime="application/json",
                    use_container_width=True,
                )

    # ---- Main area ----
    if is_admin():
        _render_admin_portal()
    else:
        _render_user_portal()


main()
