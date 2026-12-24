"""Tool integration: a registry the agent can call, with a safe calculator.

The calculator parses the expression with `ast` and only allows arithmetic,
so a model (or a user) cannot run arbitrary code through it.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Callable

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    raise ValueError(f"Disallowed expression element: {type(node).__name__}")


def calculator(expression: str) -> str:
    result = _eval_node(ast.parse(expression, mode="eval"))
    return str(int(result)) if result == int(result) else str(round(result, 6))


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    func: Callable[[str], str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def describe(self) -> str:
        return "\n".join(f"- {t.name}(argument): {t.description}" for t in self._tools.values())

    def call(self, name: str, argument: str) -> str:
        if name not in self._tools:
            return f"Error: unknown tool '{name}'"
        try:
            return self._tools[name].func(argument)
        except Exception as exc:  # tool errors go back to the model as observations
            return f"Error: {exc}"


def default_tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        Tool(
            name="calculator",
            description="Evaluate an arithmetic expression, e.g. calculator(145 * 6 + 30)",
            func=calculator,
        )
    )
    return registry
