"""
Pydantic models used for structured LLM output.
"""
from pydantic import BaseModel, Field
from typing import List, Optional


# ---------------------------------------------------------------------------
# Intent classification
# ---------------------------------------------------------------------------

class IntentClassification(BaseModel):
    """Structured output for the intent-classification node."""

    intent: str = Field(
        description=(
            "The intent category of the user's question. "
            "Must be exactly one of: "
            "'requirement_question', 'suggestion_request', 'task_breakdown', "
            "'out_of_scope', 'needs_clarification'."
        )
    )
    reasoning: str = Field(
        description="Brief one-sentence explanation of why this intent was chosen."
    )


# ---------------------------------------------------------------------------
# Quality check
# ---------------------------------------------------------------------------

class QualityCheck(BaseModel):
    """Structured output for the quality-check node."""

    is_grounded: bool = Field(
        description="True if the answer is grounded in the retrieved document context."
    )
    is_complete: bool = Field(
        description="True if the answer fully addresses the user's question."
    )
    is_helpful: bool = Field(
        description="True if the answer is practically useful to the user."
    )
    confidence_score: float = Field(
        ge=0.0, le=1.0,
        description="Overall quality score between 0.0 (poor) and 1.0 (excellent)."
    )
    needs_retry: bool = Field(
        description=(
            "True if the answer quality is insufficient and should be regenerated. "
            "Set to True when confidence_score < 0.6 or the answer is empty/unhelpful."
        )
    )
    feedback: str = Field(
        description="Short feedback on what is missing or could be improved."
    )


# ---------------------------------------------------------------------------
# Task breakdown
# ---------------------------------------------------------------------------

class Task(BaseModel):
    """A single implementation task."""
    task_name: str = Field(description="Short name of the task.")
    description: str = Field(description="What this task involves.")
    priority: str = Field(description="Priority level: High / Medium / Low.")
    estimated_difficulty: str = Field(
        description="Estimated effort: Easy / Medium / Hard."
    )


class Phase(BaseModel):
    """A development phase containing multiple tasks."""
    phase_number: int = Field(description="Phase sequence number (1, 2, 3, ...).")
    phase_name: str = Field(description="Name of this development phase.")
    tasks: List[Task] = Field(description="List of tasks in this phase.")


class TaskBreakdown(BaseModel):
    """Structured full development plan derived from the requirements document."""
    project_title: str = Field(description="Title of the project or client name.")
    summary: str = Field(description="One-paragraph summary of the overall plan.")
    phases: List[Phase] = Field(description="Ordered list of development phases.")
    total_estimated_weeks: Optional[int] = Field(
        None, description="Optional rough total timeline in weeks."
    )
