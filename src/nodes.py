"""
LangGraph node functions.

Nodes:
  1. classify_intent_node     – structured intent classification (context-aware)
  2. rewrite_query_node       – strip client name, expand keywords for better retrieval
  3. retrieve_context_node    – vector-store similarity search + fallback
  4. answer_requirements_node – structured factual Q&A from retrieved context
  5. suggestion_node          – suggestions / improvements / risks
  6. task_breakdown_node      – document-specific structured dev plan
  7. quality_check_node       – Pydantic quality gate + retry trigger
  8. final_response_node      – assemble user-facing message
"""
import os
import re
from typing import Any, Dict, List

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from src.state import GraphState
from src.models import IntentClassification, QualityCheck, TaskBreakdown
from src.vector_store import retrieve_chunks, retrieve_all_chunks
from src.utils import format_task_breakdown

# ---------------------------------------------------------------------------
# LLM initialisation
# ---------------------------------------------------------------------------

def _get_llm(temperature: float = 0.3) -> ChatGroq:
    """Return a configured ChatGroq instance."""
    api_key = os.getenv("GROQ_API_KEY", "")
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    return ChatGroq(api_key=api_key, model=model, temperature=temperature)


# ---------------------------------------------------------------------------
# Helper: strip client/project name from a query string
# ---------------------------------------------------------------------------

def _strip_client_name(question: str, client_name: str) -> str:
    """Remove the client name (and common suffixes) from the question."""
    if not client_name:
        return question
    # Remove "Allied Pro client", "Allied Pro project", "Allied Pro" etc.
    pattern = re.compile(
        r"\b" + re.escape(client_name) + r"\b(\s+(client|project|app|system|platform|document|requirements))?",
        re.IGNORECASE,
    )
    cleaned = pattern.sub("", question).strip()
    # Clean up leftover punctuation/spaces
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,?")
    return cleaned if cleaned else question


# ---------------------------------------------------------------------------
# Helper: detect clearly out-of-scope topics
# ---------------------------------------------------------------------------

_OUT_OF_SCOPE_KEYWORDS = [
    "weather", "forecast", "temperature", "rain", "snow",
    "sport", "football", "cricket", "basketball", "soccer",
    "politics", "election", "government", "president",
    "cooking", "recipe", "food", "restaurant",
    "stock market", "cryptocurrency", "bitcoin",
    "celebrity", "movie", "music", "song",
    "joke", "riddle", "poem",
]

def _is_clearly_out_of_scope(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in _OUT_OF_SCOPE_KEYWORDS)


# ---------------------------------------------------------------------------
# 1. classify_intent_node
# ---------------------------------------------------------------------------

def classify_intent_node(state: GraphState) -> Dict[str, Any]:
    """
    Classify the user's question into one of five intents.

    Key rule: if the question references the selected client/project name
    or uses words like 'this project', 'this document', 'this client',
    it is treated as requirement_question (never out_of_scope).
    """
    question = state.get("question", "").strip()
    client_name = state.get("client_name", "")

    if not question:
        return {"intent": "out_of_scope", "error": "Empty question received."}

    # Fast-path: clearly unrelated topics → out_of_scope immediately
    if _is_clearly_out_of_scope(question):
        return {"intent": "out_of_scope", "error": None}

    # Fast-path: question mentions client name or project pronouns → requirement
    project_refs = ["this project", "this client", "this document", "this app",
                    "this system", "the project", "the client", "the document"]
    q_lower = question.lower()
    if client_name and client_name.lower() in q_lower:
        # Could still be task_breakdown or suggestion — let LLM decide,
        # but prime it with the context
        pass
    elif any(ref in q_lower for ref in project_refs):
        pass  # Let LLM classify but with strong hint

    llm = _get_llm()
    structured_llm = llm.with_structured_output(IntentClassification)

    # Build the client context hint
    client_hint = ""
    if client_name:
        client_hint = (
            f"\n\nIMPORTANT CONTEXT: The user has already selected the client "
            f"'{client_name}' in the UI. "
            f"If the question mentions '{client_name}', the project name, "
            f"'this project', 'this client', 'this document', or any app/system name "
            f"that could refer to this client's document, classify it as "
            f"'requirement_question' (or 'task_breakdown'/'suggestion_request' if appropriate). "
            f"NEVER classify such questions as 'out_of_scope'."
        )

    system = (
        "You are an intent classifier for a client-requirements Q&A bot.\n"
        "Classify the user question into exactly one of these intents:\n\n"
        "  • requirement_question  – user is asking what the document says, "
        "what the project/client requires, features, overview, specs, bugs, screens\n"
        "  • suggestion_request    – user wants suggestions, improvements, risks, "
        "recommendations, best practices\n"
        "  • task_breakdown        – user wants a task list, development plan, "
        "implementation steps, phases, sprint plan, timeline\n"
        "  • needs_clarification   – question is genuinely too vague to answer "
        "without more information (use sparingly)\n"
        "  • out_of_scope          – question is CLEARLY about weather, sports, "
        "politics, cooking, news, or other topics completely unrelated to software "
        "development or the uploaded document\n\n"
        "When in doubt between requirement_question and out_of_scope, "
        "choose requirement_question."
        + client_hint
    )

    try:
        result: IntentClassification = structured_llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=question)]
        )
        return {"intent": result.intent, "error": None}
    except Exception as exc:
        # Fallback: default to requirement_question so we always try to answer
        return {"intent": "requirement_question", "error": str(exc)}


# ---------------------------------------------------------------------------
# 2. rewrite_query_node
# ---------------------------------------------------------------------------

def rewrite_query_node(state: GraphState) -> Dict[str, Any]:
    """
    Rewrite the user's question into a better retrieval query.

    - Strips the client name (it's in every chunk already via metadata)
    - Expands vague questions with relevant keywords
    - Stored as state['retrieval_query']
    """
    question = state.get("question", "").strip()
    client_name = state.get("client_name", "")
    intent = state.get("intent", "requirement_question")

    # Strip client name from the query — it's already in every indexed chunk
    base_query = _strip_client_name(question, client_name)

    # Keyword expansion map for common vague queries
    expansions = {
        "what is this project about": (
            "project overview purpose description main features requirements scope"
        ),
        "what is this": (
            "project overview purpose description main features requirements"
        ),
        "tell me about": (
            "project overview purpose description main features requirements scope"
        ),
        "what are the requirements": (
            "functional requirements non-functional requirements features specifications"
        ),
        "main requirements": (
            "main functional requirements features screens specifications"
        ),
        "requirements": (
            "functional requirements non-functional requirements features specifications"
        ),
        "overview": (
            "project overview purpose description main features summary"
        ),
        "features": (
            "features functionality screens modules components"
        ),
        "bugs": (
            "bugs fixes issues problems errors reported defects"
        ),
        "screens": (
            "screens pages UI user interface views components"
        ),
        "api": (
            "API backend endpoints services integration"
        ),
        "task": (
            "implementation tasks development steps phases"
        ),
        "plan": (
            "development plan phases tasks implementation steps"
        ),
    }

    q_lower = base_query.lower()
    for key, expansion in expansions.items():
        if key in q_lower:
            base_query = expansion
            break

    # For task breakdown, always use an implementation-focused query
    if intent == "task_breakdown":
        base_query = (
            "requirements features screens functionality bugs fixes "
            "implementation specifications tasks"
        )
    elif intent == "suggestion_request":
        base_query = (
            "requirements features issues risks improvements recommendations "
            + base_query
        )

    return {"retrieval_query": base_query}


# ---------------------------------------------------------------------------
# 3. retrieve_context_node
# ---------------------------------------------------------------------------

def retrieve_context_node(state: GraphState) -> Dict[str, Any]:
    """
    Retrieve top-k relevant chunks using the rewritten retrieval_query.
    Falls back to broad retrieval if targeted search yields nothing useful.
    """
    client_id = state.get("client_id", "")
    retrieval_query = state.get("retrieval_query", "") or state.get("question", "")

    if not client_id:
        return {
            "retrieved_docs": [],
            "error": "No client selected. Cannot retrieve context.",
        }

    try:
        chunks = retrieve_chunks(client_id, retrieval_query, k=6)

        # Check if chunks are actually useful (not just metadata headers)
        useful = [c for c in chunks if len(c.strip()) > 100]

        if not useful:
            # Fallback: broad retrieval to get something from the document
            fallback = retrieve_all_chunks(client_id, k=8)
            return {
                "retrieved_docs": fallback,
                "error": None,
            }

        return {"retrieved_docs": chunks, "error": None}

    except FileNotFoundError as exc:
        return {"retrieved_docs": [], "error": str(exc)}
    except Exception as exc:
        return {"retrieved_docs": [], "error": f"Retrieval error: {exc}"}


# ---------------------------------------------------------------------------
# 4. answer_requirements_node
# ---------------------------------------------------------------------------

def answer_requirements_node(state: GraphState) -> Dict[str, Any]:
    """
    Answer a factual question about the requirements document.
    Uses a structured format for broad questions.
    """
    question = state.get("question", "")
    retrieved = state.get("retrieved_docs", [])
    retry_count = state.get("retry_count", 0)
    quality_feedback = state.get("error", "")
    client_name = state.get("client_name", "this client")

    if not retrieved:
        return {
            "answer": (
                f"I could not find this information in the uploaded document for "
                f"**{client_name}**. "
                "Please ensure the admin has uploaded and indexed the requirements document."
            ),
            "needs_retry": False,
        }

    context = "\n\n---\n\n".join(retrieved)

    retry_note = ""
    if retry_count > 0 and quality_feedback:
        retry_note = (
            f"\n\nNote: A previous answer was insufficient. "
            f"Feedback: {quality_feedback}. Please be more thorough."
        )

    system = (
        f"You are a requirements analyst assistant for the client '{client_name}'.\n\n"
        "You are given document context from the uploaded requirements document. "
        "Answer the user's question based ONLY on this context.\n\n"
        "For broad questions like 'What are the requirements?' or 'What is this project about?', "
        "structure your answer using these sections (only include sections that have content):\n\n"
        f"**Requirements for {client_name}:**\n\n"
        "### Project Overview\n"
        "### Main Functional Requirements\n"
        "### UI / Screen Requirements\n"
        "### Backend / API Requirements\n"
        "### Bugs / Fixes Requested\n"
        "### Additional Notes\n\n"
        "For specific focused questions, answer directly and precisely.\n\n"
        "IMPORTANT RULES:\n"
        "- Use ONLY information from the provided document context.\n"
        "- If a section has no relevant content, skip it.\n"
        "- Do NOT say 'I could not find' if you have context — extract and present it.\n"
        "- Never invent information not present in the context."
    )

    user_prompt = (
        f"Document context:\n{context}\n\n"
        f"Question: {question}{retry_note}"
    )

    llm = _get_llm(temperature=0.2)
    try:
        response = llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user_prompt)]
        )
        return {"answer": response.content, "needs_retry": False}
    except Exception as exc:
        return {"answer": f"Error generating answer: {exc}", "needs_retry": False}


# ---------------------------------------------------------------------------
# 5. suggestion_node
# ---------------------------------------------------------------------------

def suggestion_node(state: GraphState) -> Dict[str, Any]:
    """
    Generate suggestions, improvements, or risk analysis based on context.
    """
    question = state.get("question", "")
    retrieved = state.get("retrieved_docs", [])
    retry_count = state.get("retry_count", 0)
    quality_feedback = state.get("error", "")
    client_name = state.get("client_name", "this client")

    if not retrieved:
        return {
            "answer": (
                f"I could not generate suggestions because no document was found for "
                f"**{client_name}**. Please ensure the document has been uploaded."
            ),
            "needs_retry": False,
        }

    context = "\n\n---\n\n".join(retrieved)

    retry_note = ""
    if retry_count > 0 and quality_feedback:
        retry_note = (
            f"\n\nPrevious response was insufficient. "
            f"Feedback: {quality_feedback}. Please be more detailed."
        )

    system = (
        f"You are a software consultant reviewing the requirements for '{client_name}'.\n"
        "Based on the provided requirements document context, provide practical suggestions.\n\n"
        "Structure your response with these sections (skip any with no content):\n"
        "### Potential Improvements\n"
        "### Risk Areas\n"
        "### Best Practices to Consider\n"
        "### Missing Requirements to Investigate\n\n"
        "Always state clearly that suggestions are based on the uploaded requirements document.\n"
        "Be specific — reference actual features or requirements mentioned in the document."
    )

    user_prompt = (
        f"Requirements document context:\n{context}\n\n"
        f"User request: {question}{retry_note}"
    )

    llm = _get_llm(temperature=0.4)
    try:
        response = llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user_prompt)]
        )
        return {"answer": response.content, "needs_retry": False}
    except Exception as exc:
        return {"answer": f"Error generating suggestions: {exc}", "needs_retry": False}


# ---------------------------------------------------------------------------
# 6. task_breakdown_node
# ---------------------------------------------------------------------------

def task_breakdown_node(state: GraphState) -> Dict[str, Any]:
    """
    Generate a document-specific structured development plan.
    Tasks are derived directly from the requirements — no generic boilerplate.
    """
    question = state.get("question", "")
    retrieved = state.get("retrieved_docs", [])
    retry_count = state.get("retry_count", 0)
    quality_feedback = state.get("error", "")
    client_name = state.get("client_name", "Project")

    if not retrieved:
        return {
            "answer": (
                f"I could not generate a task breakdown — no document was found "
                f"for **{client_name}**. Please ensure the document has been uploaded."
            ),
            "structured_plan": None,
            "needs_retry": False,
        }

    context = "\n\n---\n\n".join(retrieved)

    retry_note = ""
    if retry_count > 0 and quality_feedback:
        retry_note = (
            f"\n\nPrevious attempt was insufficient: {quality_feedback}. "
            "Please add more specific tasks derived from the document."
        )

    system = (
        f"You are a senior software architect creating a development plan for '{client_name}'.\n\n"
        "CRITICAL RULES:\n"
        "1. Generate tasks ONLY from the specific requirements mentioned in the document context.\n"
        "2. DO NOT include generic tasks like 'Review requirements', 'Create roadmap', "
        "'Deploy app', or 'Maintenance' unless the document explicitly mentions them.\n"
        "3. Each task must reference a specific feature, screen, bug, or requirement "
        "from the document.\n"
        "4. Group tasks into logical development phases.\n"
        "5. Be specific: instead of 'Implement login', say 'Implement login with "
        "keyboard/done button fix (as mentioned in requirements)'\n\n"
        "Examples of GOOD tasks derived from requirements:\n"
        "- Fix create account keyboard/done button bug\n"
        "- Add country and currency selection on signup screen\n"
        "- Store user country/currency in profile settings\n"
        "- Implement optional biometric authentication after standard login\n"
        "- Add project categories and subcategories management\n"
        "- Implement construction cost heads module\n"
        "- Add receipt image preview functionality\n"
        "- Build dashboard aggregation APIs\n\n"
        "For each task: name, description (referencing the document), "
        "priority (High/Medium/Low), estimated difficulty (Easy/Medium/Hard)."
    )

    user_prompt = (
        f"Requirements document context:\n{context}\n\n"
        f"Request: {question}\n"
        f"Client: {client_name}{retry_note}"
    )

    llm = _get_llm(temperature=0.2)
    structured_llm = llm.with_structured_output(TaskBreakdown)

    try:
        plan: TaskBreakdown = structured_llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user_prompt)]
        )
        plan_dict = plan.model_dump()
        human_readable = format_task_breakdown(plan_dict)
        return {
            "answer": human_readable,
            "structured_plan": plan_dict,
            "needs_retry": False,
        }
    except Exception as exc:
        # Fallback to plain text
        try:
            response = _get_llm(temperature=0.2).invoke(
                [SystemMessage(content=system), HumanMessage(content=user_prompt)]
            )
            return {
                "answer": response.content,
                "structured_plan": None,
                "needs_retry": False,
            }
        except Exception as exc2:
            return {
                "answer": f"Error generating task breakdown: {exc2}",
                "structured_plan": None,
                "needs_retry": False,
            }


# ---------------------------------------------------------------------------
# 7. quality_check_node
# ---------------------------------------------------------------------------

def quality_check_node(state: GraphState) -> Dict[str, Any]:
    """
    Evaluate answer quality. Triggers retry if:
    - Answer says 'could not find' but retrieved_docs are actually available
    - Confidence score < 0.6 and retry_count < 2
    """
    answer = state.get("answer", "")
    question = state.get("question", "")
    retrieved = state.get("retrieved_docs", [])
    retry_count = state.get("retry_count", 0)

    if not answer.strip():
        return {
            "confidence_score": 0.0,
            "needs_retry": retry_count < 2,
            "error": "Answer is empty. Please generate a proper response.",
        }

    # If the answer says "could not find" but we DO have context → force retry
    no_info_phrases = ["could not find", "not find", "cannot find", "no information",
                       "not have enough", "not found in"]
    answer_lower = answer.lower()
    has_no_info_claim = any(phrase in answer_lower for phrase in no_info_phrases)
    has_real_context = len([c for c in retrieved if len(c.strip()) > 100]) > 0

    if has_no_info_claim and has_real_context and retry_count < 2:
        return {
            "confidence_score": 0.3,
            "needs_retry": True,
            "error": (
                "The answer claimed no information was found, but document context "
                "is available. Please re-read the context carefully and extract "
                "all relevant information from it."
            ),
        }

    # If no context at all, accept the answer as-is
    if not retrieved:
        return {
            "confidence_score": 0.5,
            "needs_retry": False,
            "error": None,
        }

    context_preview = "\n".join(retrieved[:2])[:800]

    system = (
        "You are a quality evaluator for an AI Q&A system. "
        "Assess whether the answer adequately addresses the question "
        "using the provided document context."
    )

    user_prompt = (
        f"Question: {question}\n\n"
        f"Context (sample):\n{context_preview}\n\n"
        f"Answer:\n{answer}"
    )

    llm = _get_llm()
    structured_llm = llm.with_structured_output(QualityCheck)

    try:
        result: QualityCheck = structured_llm.invoke(
            [SystemMessage(content=system), HumanMessage(content=user_prompt)]
        )
        should_retry = result.needs_retry and retry_count < 2
        return {
            "confidence_score": result.confidence_score,
            "needs_retry": should_retry,
            "error": result.feedback if should_retry else None,
        }
    except Exception:
        return {
            "confidence_score": 0.75,
            "needs_retry": False,
            "error": None,
        }


# ---------------------------------------------------------------------------
# 8. final_response_node
# ---------------------------------------------------------------------------

def final_response_node(state: GraphState) -> Dict[str, Any]:
    """
    Assemble the final user-facing response with attribution notes.
    """
    answer = state.get("answer", "")
    intent = state.get("intent", "")
    confidence = state.get("confidence_score", 1.0)
    client_name = state.get("client_name", "the selected client")

    if intent == "out_of_scope":
        final = (
            "⚠️ This question appears to be outside the scope of the uploaded "
            "requirements document.\n\n"
            "I can help you with:\n"
            f"- Questions about **{client_name}**'s requirements\n"
            "- Suggestions and risk analysis based on the document\n"
            "- Step-by-step development task breakdowns\n\n"
            "Please try asking about the client's features, requirements, or development plan."
        )
        return {"final_response": final}

    if intent == "needs_clarification":
        final = (
            "🤔 Could you clarify what you'd like to know?\n\n"
            "For example:\n"
            f"- *'What are the main requirements for {client_name}?'*\n"
            f"- *'What screens are mentioned in the {client_name} document?'*\n"
            "- *'Create a step-by-step development task list.'*\n"
            "- *'What are the risks of this project?'*"
        )
        return {"final_response": final}

    if not answer:
        return {
            "final_response": (
                "I was unable to generate a response. "
                "Please try rephrasing your question."
            )
        }

    # Attribution footer
    if intent == "task_breakdown":
        footer = (
            "\n\n---\n"
            f"📄 *Task breakdown generated from the uploaded requirements document for **{client_name}**.*"
        )
    elif intent == "suggestion_request":
        footer = (
            "\n\n---\n"
            f"💡 *Suggestions are based on the uploaded requirements document for **{client_name}**. "
            "These are inferred recommendations, not guaranteed outcomes.*"
        )
    else:
        footer = (
            "\n\n---\n"
            f"📄 *Answer based on the uploaded requirements document for **{client_name}**.*"
        )

    if confidence < 0.5:
        footer += (
            f"\n⚠️ *Confidence: {confidence:.0%} — answer may be incomplete. "
            "Verify against the source document.*"
        )

    return {"final_response": answer + footer}
