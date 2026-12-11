"""Deterministic Python utility tools (safe arithmetic & relative date resolution)."""

import ast
import operator
from datetime import date, timedelta
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from backend.tools.base import ToolExecutionTracker, build_validated_tool

_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class _MathArgs(BaseModel):
    expression: str = Field(..., min_length=1, max_length=200, description="Arithmetic expression e.g. '(120 * 3) + 45'.")


class _DateArgs(BaseModel):
    relative_phrase: str = Field(..., min_length=1, max_length=64, description="e.g. 'today', 'tomorrow', 'next week', '+5 days'.")
    reference_date: str | None = Field(default=None, description="Anchor ISO date YYYY-MM-DD.")


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return float(_ALLOWED_UNARYOPS[type(node.op)](_safe_eval_node(node.operand)))
    raise ValueError(f"Unsupported arithmetic expression element: {type(node).__name__}")


def evaluate_math_expression(expression: str) -> dict[str, Any]:
    """Safely evaluate basic arithmetic expressions via AST inspection."""
    tree = ast.parse(expression.strip(), mode="eval")
    value = _safe_eval_node(tree)
    formatted = int(value) if value.is_integer() else round(value, 6)
    return {"ok": True, "expression": expression.strip(), "result": formatted}


def resolve_relative_date(
    relative_phrase: str, reference_date: str | None = None
) -> dict[str, Any]:
    """Resolve common relative date phrases deterministically."""
    anchor = date.fromisoformat(reference_date) if reference_date else date.today()
    phrase = relative_phrase.strip().lower()
    if phrase == "today":
        resolved = anchor
    elif phrase == "tomorrow":
        resolved = anchor + timedelta(days=1)
    elif phrase == "yesterday":
        resolved = anchor - timedelta(days=1)
    elif phrase == "next week":
        resolved = anchor + timedelta(days=7)
    elif phrase.startswith("+") and "day" in phrase:
        days = int("".join(ch for ch in phrase if ch.isdigit()))
        resolved = anchor + timedelta(days=days)
    elif phrase.startswith("-") and "day" in phrase:
        days = int("".join(ch for ch in phrase if ch.isdigit()))
        resolved = anchor - timedelta(days=days)
    else:
        # Try direct ISO parse
        resolved = date.fromisoformat(phrase)
    return {
        "ok": True,
        "reference_date": anchor.isoformat(),
        "phrase": relative_phrase,
        "resolved_date": resolved.isoformat(),
    }


def create_utility_tools(
    *, tracker: ToolExecutionTracker | None = None
) -> list[StructuredTool]:
    """Build deterministic math and date utility tools."""
    return [
        build_validated_tool(
            name="evaluate_math_expression",
            description="Safely compute exact arithmetic calculations (e.g., pricing totals, percentages).",
            args_schema=_MathArgs,
            func=evaluate_math_expression,
            tracker=tracker,
        ),
        build_validated_tool(
            name="resolve_relative_date",
            description="Resolve relative date terms ('today', 'tomorrow', 'next week', '+3 days') to ISO YYYY-MM-DD.",
            args_schema=_DateArgs,
            func=resolve_relative_date,
            tracker=tracker,
        ),
    ]
