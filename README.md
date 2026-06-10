# 🤖 Client Requirements AI Bot

A university group assignment demonstrating **LangGraph** + **Streamlit** for intelligent Q&A over client requirements documents.

---

## 📋 Table of Contents
1. [Project Overview](#project-overview)
2. [Setup & Installation](#setup--installation)
3. [Architecture](#architecture)
4. [LangGraph Workflow Flowchart](#langgraph-workflow-flowchart)
5. [Feature Checklist](#feature-checklist)
6. [Demo Guide](#demo-guide)
7. [5-Minute Presentation Guide](#5-minute-presentation-guide)

---

## Project Overview

An admin uploads a client's requirements document (PDF, DOCX, or TXT). The system indexes the document into a local FAISS vector store. Users can then chat with the bot to:

- Ask factual questions about the requirements
- Request suggestions, improvements, or risk analysis
- Generate structured step-by-step development task breakdowns

All chat history is private per user. Every answer is grounded in the uploaded document.

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- A free [Groq API key](https://console.groq.com/)

### 1. Clone / extract the project

```bash
cd client-requirements-ai-bot
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` downloads a ~90 MB model on first run. Ensure you have an internet connection.

### 4. Configure environment variables

```bash
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux
```

Edit `.env` and set your Groq API key:

```
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx
GROQ_MODEL=llama-3.1-8b-instant
```

### 5. Run the application

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## Architecture

```
client-requirements-ai-bot/
├── app.py                  # Streamlit UI entry point
├── requirements.txt
├── .env.example
├── README.md
├── src/
│   ├── __init__.py
│   ├── graph.py            # LangGraph graph builder & run helper
│   ├── state.py            # TypedDict state definition
│   ├── nodes.py            # LangGraph node functions (7 nodes)
│   ├── models.py           # Pydantic models for structured output
│   ├── document_loader.py  # PDF / DOCX / TXT text extraction
│   ├── vector_store.py     # FAISS index management (per-client)
│   ├── storage.py          # JSON persistence (clients, users, chats)
│   ├── auth.py             # Streamlit session-based auth simulation
│   ├── tools.py            # LangChain tools (calculator, doc stats)
│   └── utils.py            # Chat export helpers
└── data/
    ├── uploads/            # Raw uploaded documents (per client)
    ├── vectorstores/       # FAISS indexes (per client)
    ├── chats/              # Chat JSON files (per user/client/thread)
    └── metadata/           # clients.json, users.json
```

### Key Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| LLM | ChatGroq (Llama 3.1) | Language generation |
| Graph | LangGraph StateGraph | Orchestration & routing |
| Memory | LangGraph MemorySaver | Per-thread conversation persistence |
| Embeddings | HuggingFace MiniLM-L6-v2 | Local, free, fast embeddings |
| Vector DB | FAISS (CPU) | Per-client similarity search |
| Document parsing | pypdf + python-docx | PDF and DOCX text extraction |
| UI | Streamlit | Web interface |
| Storage | JSON files | Client/user/chat metadata |

---

## LangGraph Workflow Flowchart

```
START
  │
  ▼
┌─────────────────────┐
│  classify_intent    │  ← Pydantic structured output (IntentClassification)
│  (Node 1)           │
└─────────────────────┘
  │
  ├─── requirement_question ──┐
  ├─── suggestion_request ────┤
  ├─── task_breakdown ────────┼──► retrieve_context (Node 2)
  │                           │         │
  ├─── needs_clarification ───┼─┐       ├─► answer_requirements (Node 3)
  └─── out_of_scope ──────────┼─┤       ├─► suggestion         (Node 4)
                              │ │       └─► task_breakdown      (Node 5)
                              │ │               │
                              │ │               ▼
                              │ │   ┌─────────────────────┐
                              │ │   │   quality_check      │  ← Pydantic structured output (QualityCheck)
                              │ │   │   (Node 6)           │
                              │ │   └─────────────────────┘
                              │ │         │           │
                              │ │   needs_retry    confident
                              │ │   & count < 2    or count ≥ 2
                              │ │         │           │
                              │ │         ▼           │
                              │ │  ┌─────────────┐   │
                              │ │  │increment_   │   │
                              │ │  │retry        │───┘
                              │ │  └─────────────┘
                              │ │    (loops back to answer node)
                              │ │
                              └─┴──► final_response (Node 7)
                                           │
                                           ▼
                                          END
```

### Node Descriptions

| # | Node | Role |
|---|------|------|
| 1 | `classify_intent` | Uses `with_structured_output(IntentClassification)` to route the query |
| 2 | `retrieve_context` | Searches client's FAISS index for relevant chunks |
| 3 | `answer_requirements` | Factual Q&A — answers only from retrieved context |
| 4 | `suggestion` | Generates suggestions, risks, improvements from context |
| 5 | `task_breakdown` | Creates structured plan via `with_structured_output(TaskBreakdown)` |
| 6 | `quality_check` | Uses `with_structured_output(QualityCheck)` — triggers retry loop if low quality |
| 7 | `final_response` | Assembles user-facing response with attribution notes |

---

## Feature Checklist

### LangGraph Requirements
- [x] **TypedDict state** — `GraphState` in `src/state.py`
- [x] **3+ meaningful nodes** — 7 nodes total
- [x] **Conditional edges** — intent routing + quality-based routing
- [x] **Retry loop** — quality_check → increment_retry → answer node (max 2 retries)
- [x] **Tool use** — `calculator_tool` and `document_stats_tool` in `src/tools.py`
- [x] **MemorySaver** — thread-based memory with `thread_id`
- [x] **Pydantic structured output** — `IntentClassification`, `QualityCheck`, `TaskBreakdown`
- [x] **Streamlit UI** — full working interface

### App Features
- [x] Admin portal with login simulation
- [x] Client create / select
- [x] Document upload (PDF, DOCX, TXT)
- [x] Text extraction and chunking
- [x] FAISS vector index per client
- [x] User portal with client selection
- [x] New chat / load previous chat
- [x] Private chat history per user
- [x] Chat download as TXT and JSON
- [x] LangGraph debug info (intent, confidence, retries)
- [x] Out-of-scope query handling
- [x] Structured task breakdown output

---

## Demo Guide

### Step 1 — Start the app
```bash
streamlit run app.py
```

### Step 2 — Admin: Create a client
1. Login as `admin` / role: `admin`
2. Go to **Admin Portal → Create Client**
3. Enter `Allied Pro` → click **Create Client**

### Step 3 — Admin: Upload document
1. Go to **Upload Document** tab
2. Select client `Allied Pro`
3. Upload a `.txt` or `.pdf` requirements file (sample below)
4. Click **Index Document**

> **Sample requirements text** (save as `allied_pro_requirements.txt`):
> ```
> Allied Pro Software Requirements
> 1. User authentication with OAuth2
> 2. Dashboard with real-time analytics
> 3. PDF report generation
> 4. REST API with rate limiting
> 5. Mobile-responsive design
> 6. Role-based access control (admin, manager, user)
> 7. Data export to CSV and Excel
> 8. Email notifications system
> 9. Audit log for all user actions
> 10. Multi-language support (English, Arabic)
> ```

### Step 4 — User: Chat with the bot
1. Logout and login as `john_doe` / role: `user`
2. Select client `Allied Pro`
3. Try these queries:

| Query | Expected Intent |
|-------|----------------|
| `What are the main requirements for Allied Pro?` | `requirement_question` |
| `What authentication method is required?` | `requirement_question` |
| `What are the risks of this project?` | `suggestion_request` |
| `Create a step-by-step development task list` | `task_breakdown` |
| `What is the weather today?` | `out_of_scope` |

### Step 5 — Download chat
- Use **TXT** or **JSON** buttons in the sidebar

---

## 5-Minute Presentation Guide

### 0:00 – 1:00 | Problem & Idea
> "Teams working with client requirements often struggle to quickly find specific details or plan implementation steps. Our bot lets users ask natural language questions about uploaded requirements documents and receive structured, grounded answers."

### 1:00 – 2:30 | Architecture
Point to the flowchart above and explain:
- LangGraph manages a **conditional + iterative workflow**
- **7 nodes** handle intent classification, retrieval, generation, quality checking, and response assembly
- **MemorySaver** persists conversation context per thread
- **FAISS** provides per-client vector search — no data leaks between clients
- **Pydantic structured output** ensures reliable, schema-validated LLM responses

### 2:30 – 4:30 | Live Demo
Follow the Demo Guide above:
1. Upload Allied Pro document as admin
2. Switch to user and ask requirement questions
3. Request task breakdown (show structured phases)
4. Ask out-of-scope question (show conditional routing)
5. Show chat history and download

### 4:30 – 5:00 | Q&A Prep

**Q: Why LangGraph instead of a simple chain?**
> LangGraph gives us conditional routing, retry loops, and persistent state — a simple chain can't handle the quality-check retry loop or the multi-path intent routing.

**Q: How is data isolated per client?**
> Each client has its own FAISS index stored in `data/vectorstores/<client_id>/`. Retrieval is always scoped to the selected client.

**Q: How is chat history private?**
> Chats are stored as `data/chats/<user_id>/<client_id>/<thread_id>.json`. The sidebar only loads chats filtered by the logged-in `user_id`.

---

## License

University Assignment — Group Project
