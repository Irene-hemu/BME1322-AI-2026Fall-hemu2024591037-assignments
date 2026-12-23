import ast
from fractions import Fraction
import re


def _arithmetic(source):
    """Translate only explicit arithmetic. Neither source text nor AST is evaluated."""
    source = re.sub(r"\\(?:times|cdot)\b|×", "*", source)
    source = re.sub(r"\\div\b|÷", "/", source).replace("−", "-")
    source = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", source)
    if not re.fullmatch(r"[0-9.\s+*/()-]+", source):
        raise ValueError("unsupported token")
    source = source.strip().replace("\n", " ")

    def emit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(source, node)
            value = Fraction(literal)
            return f"Fraction({value.numerator}, {value.denominator})"
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return ("-" if isinstance(node.op, ast.USub) else "+") + emit(node.operand)
        operators = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return f"({emit(node.left)} {operators[type(node.op)]} {emit(node.right)})"
        raise ValueError("unsupported operation")

    return emit(ast.parse(source, mode="eval").body)
