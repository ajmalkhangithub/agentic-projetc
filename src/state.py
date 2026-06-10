"""
State definition for the LangGraph workflow.
Uses TypedDict to define the shared state passed between nodes.
"""
from typing import TypedDict, List, Optional, Any


class GraphState(TypedDict):
    """
    Central state object that flows through every node in the LangGraph graph.
    Each node reads from and writes to this state.
    """
    # Session identifiers
    user_id: str
    role: str                        # "admin" or "user"
    client_id: str
    client_name: str                 # human-readable name e.g. "Allied Pro"
    thread_id: str

    # Current query
    question: str

    # Rewritten retrieval query (client name stripped, keywords expanded)
    retrieval_query: str

    # Conversation history: list of {"role": ..., "content": ...}
    chat_history: List[dict]

    # Document retrieval
    retrieved_docs: List[str]        # list of text chunks returned by vector search

    # Intent classification result
    intent: str                      # "requirement_question" | "suggestion_request" |
                                     # "task_breakdown" | "out_of_scope" | "needs_clarification"

    # Generated content
    answer: str                      # raw answer from generation node
    confidence_score: float          # 0.0 – 1.0 from quality check
    retry_count: int                 # how many times we have retried
    structured_plan: Optional[Any]   # TaskBreakdown pydantic object (serialised dict)

    # Final assembled response shown to user
    final_response: str

    # Control flags
    needs_retry: bool
    error: Optional[str]
