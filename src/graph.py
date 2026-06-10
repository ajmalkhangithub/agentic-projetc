"""
LangGraph graph definition for the Client Requirements AI Bot.

Architecture:
  START
    └─► classify_intent
          ├─(requirement_question)──► rewrite_query ──► retrieve_context ──► answer_requirements ──► quality_check
          ├─(suggestion_request)───► rewrite_query ──► retrieve_context ──► suggestion           ──► quality_check
          ├─(task_breakdown)───────► rewrite_query ──► retrieve_context ──► task_breakdown        ──► quality_check
          ├─(needs_clarification)──► final_response
          └─(out_of_scope)─────────► final_response

  quality_check
    ├─(needs_retry=True, retry_count<2) ──► increment_retry ──► back to answer node (loop)
    └─(otherwise) ───────────────────────► final_response

  final_response ──► END
"""
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from src.state import GraphState
from src.nodes import (
    classify_intent_node,
    rewrite_query_node,
    retrieve_context_node,
    answer_requirements_node,
    suggestion_node,
    task_breakdown_node,
    quality_check_node,
    final_response_node,
)

# ---------------------------------------------------------------------------
# Routing functions (conditional edges)
# ---------------------------------------------------------------------------

def route_after_intent(state: GraphState) -> str:
    """Route after intent classification."""
    intent = state.get("intent", "out_of_scope")
    if intent in ("requirement_question", "suggestion_request", "task_breakdown"):
        return "rewrite_query"
    return "final_response"


def route_after_retrieve(state: GraphState) -> str:
    """After retrieval, route to the appropriate generation node."""
    intent = state.get("intent", "requirement_question")
    routing = {
        "requirement_question": "answer_requirements",
        "suggestion_request": "suggestion",
        "task_breakdown": "task_breakdown",
    }
    return routing.get(intent, "answer_requirements")


def route_after_quality_check(state: GraphState) -> str:
    """After quality check, retry or proceed to final response."""
    needs_retry = state.get("needs_retry", False)
    retry_count = state.get("retry_count", 0)

    if needs_retry and retry_count < 2:
        intent = state.get("intent", "requirement_question")
        routing = {
            "requirement_question": "answer_requirements",
            "suggestion_request": "suggestion",
            "task_breakdown": "task_breakdown",
        }
        return routing.get(intent, "answer_requirements")

    return "final_response"


# ---------------------------------------------------------------------------
# Retry counter node
# ---------------------------------------------------------------------------

def increment_retry_node(state: GraphState) -> dict:
    """Increment retry counter before looping back to an answer node."""
    return {"retry_count": state.get("retry_count", 0) + 1}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Build and compile the LangGraph StateGraph with MemorySaver."""
    builder = StateGraph(GraphState)

    # Register all nodes
    builder.add_node("classify_intent", classify_intent_node)
    builder.add_node("rewrite_query", rewrite_query_node)
    builder.add_node("retrieve_context", retrieve_context_node)
    builder.add_node("answer_requirements", answer_requirements_node)
    builder.add_node("suggestion", suggestion_node)
    builder.add_node("task_breakdown", task_breakdown_node)
    builder.add_node("increment_retry", increment_retry_node)
    builder.add_node("quality_check", quality_check_node)
    builder.add_node("final_response", final_response_node)

    # Entry point
    builder.set_entry_point("classify_intent")

    # After intent: route to rewrite_query or final_response
    builder.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {
            "rewrite_query": "rewrite_query",
            "final_response": "final_response",
        },
    )

    # rewrite_query always goes to retrieve_context
    builder.add_edge("rewrite_query", "retrieve_context")

    # After retrieval: route to the correct generation node
    builder.add_conditional_edges(
        "retrieve_context",
        route_after_retrieve,
        {
            "answer_requirements": "answer_requirements",
            "suggestion": "suggestion",
            "task_breakdown": "task_breakdown",
        },
    )

    # All generation nodes feed into quality_check
    builder.add_edge("answer_requirements", "quality_check")
    builder.add_edge("suggestion", "quality_check")
    builder.add_edge("task_breakdown", "quality_check")

    # After quality check: retry loop or proceed
    builder.add_conditional_edges(
        "quality_check",
        route_after_quality_check,
        {
            "answer_requirements": "increment_retry",
            "suggestion": "increment_retry",
            "task_breakdown": "increment_retry",
            "final_response": "final_response",
        },
    )

    # After incrementing retry: go back to the correct answer node
    builder.add_conditional_edges(
        "increment_retry",
        route_after_retrieve,
        {
            "answer_requirements": "answer_requirements",
            "suggestion": "suggestion",
            "task_breakdown": "task_breakdown",
        },
    )

    # Final response → END
    builder.add_edge("final_response", END)

    # Compile with MemorySaver for thread-based conversation persistence
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# Singleton compiled graph instance
_graph = None


def get_graph():
    """Return the singleton compiled graph instance."""
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph


# ---------------------------------------------------------------------------
# Public run helper
# ---------------------------------------------------------------------------

def run_graph(
    question: str,
    user_id: str,
    role: str,
    client_id: str,
    client_name: str,
    thread_id: str,
    chat_history: list,
) -> dict:
    """
    Invoke the graph for a single user turn.
    Returns the final state dict.
    """
    graph = get_graph()

    initial_state: GraphState = {
        "user_id": user_id,
        "role": role,
        "client_id": client_id,
        "client_name": client_name,
        "thread_id": thread_id,
        "question": question,
        "retrieval_query": "",
        "chat_history": chat_history,
        "retrieved_docs": [],
        "intent": "",
        "answer": "",
        "confidence_score": 1.0,
        "retry_count": 0,
        "structured_plan": None,
        "final_response": "",
        "needs_retry": False,
        "error": None,
    }

    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(initial_state, config=config)
