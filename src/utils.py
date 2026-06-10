"""
General utility helpers.
"""
import json
from datetime import datetime, timezone
from typing import List


def messages_to_txt(messages: List[dict]) -> str:
    """
    Convert a list of chat messages to a plain-text transcript.

    Args:
        messages: List of dicts with 'role' and 'content' keys.

    Returns:
        Formatted string suitable for a .txt download.
    """
    lines = [
        "=" * 60,
        "Client Requirements AI Bot – Chat Export",
        f"Exported at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "=" * 60,
        "",
    ]
    for msg in messages:
        role = msg.get("role", "unknown").upper()
        content = msg.get("content", "")
        lines.append(f"[{role}]")
        lines.append(content)
        lines.append("")
    return "\n".join(lines)


def messages_to_json(messages: List[dict], metadata: dict = None) -> str:
    """
    Serialise chat messages to a JSON string for download or export.

    Args:
        messages: List of message dicts.
        metadata: Optional dict with session metadata (user_id, client_id, etc.)

    Returns:
        Indented JSON string.
    """
    payload = {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
        "messages": messages,
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, default=str)


def truncate(text: str, max_chars: int = 80) -> str:
    """Truncate text to max_chars and add ellipsis if needed."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def format_task_breakdown(plan: dict) -> str:
    """
    Convert a serialised TaskBreakdown dict into a readable Markdown string.
    """
    if not plan:
        return ""

    lines = [
        f"## 📋 Development Plan: {plan.get('project_title', 'Project')}",
        "",
        f"**Summary:** {plan.get('summary', '')}",
        "",
    ]

    if plan.get("total_estimated_weeks"):
        lines.append(
            f"**Estimated Timeline:** ~{plan['total_estimated_weeks']} weeks\n"
        )

    for phase in plan.get("phases", []):
        lines.append(
            f"### Phase {phase.get('phase_number', '')}: {phase.get('phase_name', '')}"
        )
        for task in phase.get("tasks", []):
            lines.append(
                f"- **{task.get('task_name', '')}** "
                f"[Priority: {task.get('priority', '?')} | "
                f"Difficulty: {task.get('estimated_difficulty', '?')}]"
            )
            lines.append(f"  {task.get('description', '')}")
        lines.append("")

    return "\n".join(lines)
