"""
LangGraph / LangChain tools available to the agent.

Tools:
  1. calculator_tool  – evaluates a safe arithmetic expression
  2. document_stats_tool – returns basic statistics about retrieved chunks
"""
import re
import operator
from typing import List
from langchain_core.tools import tool


# ---------------------------------------------------------------------------
# 1. Calculator tool
# ---------------------------------------------------------------------------

# Safe operators only
_OPERATORS = {
    "+": operator.add,
    "-": operator.sub,
    "*": operator.mul,
    "/": operator.truediv,
    "**": operator.pow,
    "%": operator.mod,
}

_SAFE_PATTERN = re.compile(r"^[\d\s\+\-\*\/\(\)\.\%\*\*]+$")


@tool
def calculator_tool(expression: str) -> str:
    """
    Evaluate a simple arithmetic expression and return the result as a string.
    Supports: +, -, *, /, **, % and parentheses.
    Example input: '(12 + 8) * 3 / 2'
    """
    expression = expression.strip()

    if not _SAFE_PATTERN.match(expression):
        return "Error: expression contains unsupported characters. Only digits and +, -, *, /, **, % are allowed."

    try:
        result = eval(expression, {"__builtins__": {}}, {})  # noqa: S307  (safe because of regex guard above)
        return f"Result: {result}"
    except ZeroDivisionError:
        return "Error: division by zero."
    except Exception as exc:  # pragma: no cover
        return f"Error evaluating expression: {exc}"


# ---------------------------------------------------------------------------
# 2. Document statistics tool
# ---------------------------------------------------------------------------

@tool
def document_stats_tool(chunks: List[str]) -> str:
    """
    Return basic statistics about a list of document text chunks.
    Input: a list of strings (text chunks).
    Output: a formatted statistics summary string.
    """
    if not chunks:
        return "No document chunks provided."

    total_chunks = len(chunks)
    total_chars = sum(len(c) for c in chunks)
    avg_chars = total_chars / total_chunks if total_chunks else 0
    total_words = sum(len(c.split()) for c in chunks)

    return (
        f"Document Statistics:\n"
        f"  • Total chunks  : {total_chunks}\n"
        f"  • Total characters: {total_chars:,}\n"
        f"  • Average chunk length: {avg_chars:.0f} characters\n"
        f"  • Approximate word count: {total_words:,}"
    )


# Expose a list of tools for easy registration
ALL_TOOLS = [calculator_tool, document_stats_tool]
