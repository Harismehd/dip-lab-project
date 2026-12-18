"""
src/solver.py — Compiler-Style Expression Validator & Safe Arithmetic Evaluator
Performs:
  1. Lexical Analysis (tokenization & legal alphabet verification)
  2. Syntax Analysis (parentheses balance & operator sequence grammar)
  3. Semantic Analysis (division-by-zero prevention)
  4. Safe AST-based Numerical Evaluation
"""

import ast
import operator
from dataclasses import dataclass
from typing import List, Optional


LEGAL_CHARS = set("0123456789+-*/()= ")

SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


@dataclass
class SolverResult:
    raw_expression: str
    cleaned_expression: str
    tokens: List[str]
    lexical_ok: bool
    syntax_ok: bool
    semantic_ok: bool
    is_valid: bool
    value: Optional[float]
    formatted_value: str
    status_message: str


def tokenize_expression(expr: str) -> List[str]:
    """Splits an arithmetic string into multi-digit numbers, operators, and parentheses."""
    tokens: List[str] = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch.isdigit():
            j = i
            while j < n and expr[j].isdigit():
                j += 1
            tokens.append(expr[i:j])
            i = j
        else:
            tokens.append(ch)
            i += 1
    return tokens


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
        return SAFE_OPERATORS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
        left_val = _eval_ast_node(node.left)
        right_val = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Div) and abs(right_val) < 1e-12:
            raise ZeroDivisionError("Semantic Error: Division by zero detected.")
        return SAFE_OPERATORS[type(node.op)](left_val, right_val)
    raise ValueError(f"Unsupported syntax construct: {type(node).__name__}")


def validate_and_solve(raw_expr: str) -> SolverResult:
    """Runs lexical, syntax, and semantic checks on recognized math string and evaluates it."""
    cleaned = raw_expr.strip()
    # Strip trailing '=' (and any trailing '?' guess after '=') e.g. "24 + 6 =" or "3 + 3 = ?"
    if "=" in cleaned:
        cleaned = cleaned.split("=", 1)[0].strip()

    if not cleaned:
        return SolverResult(
            raw_expression=raw_expr,
            cleaned_expression="",
            tokens=[],
            lexical_ok=False,
            syntax_ok=False,
            semantic_ok=False,
            is_valid=False,
            value=None,
            formatted_value="N/A",
            status_message="Lexical Error: Empty expression (no valid symbols detected).",
        )

    # 1. Lexical Check
    illegal = [c for c in cleaned if c not in LEGAL_CHARS or c == "="]
    tokens = tokenize_expression(cleaned)
    if illegal:
        return SolverResult(
            raw_expression=raw_expr,
            cleaned_expression=cleaned,
            tokens=tokens,
            lexical_ok=False,
            syntax_ok=False,
            semantic_ok=False,
            is_valid=False,
            value=None,
            formatted_value="N/A",
            status_message=f"Lexical Error: Unsupported token(s) {illegal}.",
        )

    # 2. Syntax Check (Parentheses balance + consecutive binary operators + AST parse)
    depth = 0
    for tok in tokens:
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                return SolverResult(
                    raw_expression=raw_expr,
                    cleaned_expression=cleaned,
                    tokens=tokens,
                    lexical_ok=True,
                    syntax_ok=False,
                    semantic_ok=False,
                    is_valid=False,
                    value=None,
                    formatted_value="N/A",
                    status_message="Syntax Error: Unmatched closing parenthesis ')'.",
                )
    if depth != 0:
        return SolverResult(
            raw_expression=raw_expr,
            cleaned_expression=cleaned,
            tokens=tokens,
            lexical_ok=True,
            syntax_ok=False,
            semantic_ok=False,
            is_valid=False,
            value=None,
            formatted_value="N/A",
            status_message="Syntax Error: Unclosed parenthesis '('.",
        )

    # Reject accidental double operators like '++', '*/', '/*'
    for a, b in zip(tokens, tokens[1:]):
        if a in "+-*/" and b in "+*/":
            return SolverResult(
                raw_expression=raw_expr,
                cleaned_expression=cleaned,
                tokens=tokens,
                lexical_ok=True,
                syntax_ok=False,
                semantic_ok=False,
                is_valid=False,
                value=None,
                formatted_value="N/A",
                status_message=f"Syntax Error: Invalid consecutive operators '{a} {b}'.",
            )

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        return SolverResult(
            raw_expression=raw_expr,
            cleaned_expression=cleaned,
            tokens=tokens,
            lexical_ok=True,
            syntax_ok=False,
            semantic_ok=False,
            is_valid=False,
            value=None,
            formatted_value="N/A",
            status_message=f"Syntax Error: Malformed expression ({exc.msg}).",
        )

    # 3. Semantic Check & Evaluation
    try:
        val = _eval_ast_node(parsed)
    except ZeroDivisionError as zerr:
        return SolverResult(
            raw_expression=raw_expr,
            cleaned_expression=cleaned,
            tokens=tokens,
            lexical_ok=True,
            syntax_ok=True,
            semantic_ok=False,
            is_valid=False,
            value=None,
            formatted_value="Undefined (Div by 0)",
            status_message=str(zerr),
        )
    except Exception as err:
        return SolverResult(
            raw_expression=raw_expr,
            cleaned_expression=cleaned,
            tokens=tokens,
            lexical_ok=True,
            syntax_ok=False,
            semantic_ok=False,
            is_valid=False,
            value=None,
            formatted_value="N/A",
            status_message=f"Evaluation Error: {err}",
        )

    if abs(val - round(val)) < 1e-9:
        fmt = str(int(round(val)))
    else:
        fmt = f"{val:.4f}".rstrip("0").rstrip(".")

    spaced = " ".join(tokens)
    return SolverResult(
        raw_expression=raw_expr,
        cleaned_expression=spaced,
        tokens=tokens,
        lexical_ok=True,
        syntax_ok=True,
        semantic_ok=True,
        is_valid=True,
        value=val,
        formatted_value=fmt,
        status_message=f"VALID ({len(tokens)} tokens) — Lexical, Syntax & Semantic checks passed.",
    )
