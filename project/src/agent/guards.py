"""Validate inputs against explicit assertions, without inferring domains from branches."""

import ast
from fractions import Fraction
import math
import re
import textwrap


class UnsupportedDomain(ValueError):
    pass


class InvalidInput(ValueError):
    pass


class NoDivision(UnsupportedDomain):
    """No source division to probe. Other kinds of branch defects may still apply."""


def _value(node, params):
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int, float, str)):
        return node.value
    if isinstance(node, ast.Name) and node.id in params:
        return params[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
        value = _value(node.operand, params)
        return -value if isinstance(node.op, ast.USub) else (+value if isinstance(node.op, ast.UAdd) else not value)
    if isinstance(node, ast.Compare):
        left, valid = _value(node.left, params), True
        for op, right_node in zip(node.ops, node.comparators):
            right = _value(right_node, params)
            if isinstance(op, ast.Lt):
                valid = left < right
            elif isinstance(op, ast.LtE):
                valid = left <= right
            elif isinstance(op, ast.Gt):
                valid = left > right
            elif isinstance(op, ast.GtE):
                valid = left >= right
            elif isinstance(op, ast.Eq):
                valid = left == right
            elif isinstance(op, ast.NotEq):
                valid = left != right
            else:
                raise UnsupportedDomain("Unsupported comparison operator")
            if not valid:
                return False
            left = right
        return valid
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        values = [_value(child, params) for child in node.values]
        return all(values) if isinstance(node.op, ast.And) else any(values)
    raise UnsupportedDomain("Assertion contains unsupported or unbound input constraints")


def python_blocks(source):
    return re.findall(r"(?ms)^\s*```[^\n]*python[^\n]*\n(.*?)^\s*```\s*$", source)


def explicit_assertions(source):
    """Find executable assert statements inside Python fences; ignore if/elif branches."""
    assertions = []
    for block in python_blocks(source):
        try:
            tree = ast.parse(textwrap.dedent(block))
        except SyntaxError:
            continue
        assertions.extend(node.test for node in ast.walk(tree) if isinstance(node, ast.Assert))
    return assertions


def explicit_domain_error(source, params):
    """Return an error only when an explicit source assertion rejects tested inputs."""
    for assertion in explicit_assertions(source):
        try:
            if not _value(assertion, params):
                return "Test input violates an explicit source assert."
        except (UnsupportedDomain, KeyError, TypeError, ValueError, ZeroDivisionError):
            return "Explicit source domain could not be evaluated safely."
    return None


def _denominator(node, params):
    """Require exact zero in addition to the sandbox's native arithmetic."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
        a, b = _denominator(node.left, params), _denominator(node.right, params)
        if isinstance(node.op, ast.Mult):
            return a * b
        return a + b if isinstance(node.op, ast.Add) else a - b
    if not isinstance(node, (ast.Constant, ast.Name, ast.UnaryOp)):
        raise UnsupportedDomain("Unsupported source denominator")
    value = _value(node, params)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise UnsupportedDomain("Expected finite scalar denominator inputs")
    return Fraction(str(value))


def division_path(source, span, tested):
    """Trace a single guarded return without executing the textbook's Python."""
    blocks = [b for b in python_blocks(source) if span in b]
    if len(blocks) != 1 or blocks[0].count(span) != 1:
        raise UnsupportedDomain("Need a unique Python source anchor")
    code = textwrap.dedent(blocks[0])
    functions = [n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef)
                 and span.strip() in ast.get_source_segment(code, n)]
    if len(functions) != 1 or functions[0].decorator_list:
        raise UnsupportedDomain("Expected one plain function containing the target")
    fn = functions[0]
    if not any(isinstance(n, ast.Div) for n in ast.walk(fn)):
        raise NoDivision("No source division")
    names = {a.arg for a in fn.args.args}
    if (not names or not names <= tested.keys() or fn.args.posonlyargs or fn.args.kwonlyargs
            or fn.args.vararg or fn.args.kwarg or 'denominator' in names):
        raise UnsupportedDomain("Missing original function inputs")
    params = {k: tested[k] for k in sorted(names)}
    assertions, branches = [], []
    for stmt in fn.body:
        if isinstance(stmt, ast.Assert):
            if not _value(stmt.test, params):
                raise InvalidInput("Input violates a source assertion")
            assertions.append(stmt.test)
        elif isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return):
            if _value(stmt.test, params):
                raise UnsupportedDomain("An earlier return bypasses the division")
            branches.append(stmt.test)
        elif isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) and t.id not in names for t in stmt.targets):
            # Local numerator variables cannot be referenced by guards or divisor.
            if any(isinstance(n, (ast.Div, ast.FloorDiv, ast.Mod, ast.NamedExpr)) for n in ast.walk(stmt)):
                raise UnsupportedDomain("Ambiguous arithmetic before the return")
            continue
        elif isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.BinOp) and isinstance(stmt.value.op, ast.Div):
            divisor = stmt.value.right
            used = {n.id for n in ast.walk(divisor) if isinstance(n, ast.Name)}
            constrained = {n.id for a in assertions for n in ast.walk(a) if isinstance(n, ast.Name)}
            if not used or not used <= constrained or not used <= names:
                raise UnsupportedDomain("Source assertions must cover the denominator inputs")
            if _denominator(divisor, params) != 0:
                raise UnsupportedDomain("Source denominator is not exactly zero")
            return params, assertions, branches, divisor
        else:
            raise UnsupportedDomain("Unresolved control flow before division")
    raise UnsupportedDomain("No reachable return division")
