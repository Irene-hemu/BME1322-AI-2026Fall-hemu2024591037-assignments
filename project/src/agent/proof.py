"""Bounded Decomposer -> Executor -> Auditor state machine and patch recheck."""
import ast
from difflib import SequenceMatcher
from fractions import Fraction
import json
import math
import re

from ..config import load_config
from .llm_client import canonical
from .grounding import _fraction

def align_span(text: str, proposed: str) -> str:
    """One safe same-paragraph alignment, preserving all non-whitespace content."""
    if proposed in text:
        return proposed
    stripped = proposed.strip('`"\' \n\t')
    ratio = load_config().model.alignment_min_ratio
    if stripped and stripped in text and len(stripped) / len(proposed) >= ratio:
        return stripped
    source_positions = [i for i, char in enumerate(text) if not char.isspace()]
    normalized = "".join(text[i] for i in source_positions)
    needle = "".join(stripped.split())
    if needle and normalized.count(needle) == 1:
        start = normalized.index(needle)
        exact = text[source_positions[start]:source_positions[start + len(needle) - 1] + 1]
        longest = SequenceMatcher(None, stripped, exact, autojunk=False).find_longest_match()
        if longest.size / max(1, len(stripped)) >= ratio or "".join(exact.split()) == needle:
            return exact
    raise ValueError("highlight_span alignment failed: copy an exact continuous substring of the stated pid")


_INFINITE_EXPRESSION = re.compile(
    r"\\lim(?![a-zA-Z])|(?:\\(?:sum|prod|int)(?![a-zA-Z])|[∑∏∫])[^$]*?(?:\\infty(?![a-zA-Z])|∞)")


_LIMIT_CLAIM = re.compile(r"收敛到|收敛于|趋于|极限为|\bconverges? to\b", re.I)


_LIMIT_FORMULA = re.compile(
    r"(?P<delimiter>\${1,2})\s*\\lim\s*_\s*\{\s*[a-zA-Z]\s*\\(?:to|rightarrow)\s*"
    r"(?P<point>[+-]?(?:\d+(?:\.\d+)?|\\infty))\s*(?:\^\s*(?P<side>[+-]|\{[+-]\}))?\s*\}"
    r"(?P<expression>[^=$]+)=\s*(?P<value>[^=$]+?)(?P=delimiter)")


def direct_limit(span):
    """Separate an explicit expression from an iterative convergence theorem."""
    return bool(_LIMIT_CLAIM.search(span) and re.search(r"\$[^$\n]*=[^$\n]+\$", span)
                and not re.search(r"递推|迭代|步长|更新|\\sum\b|∑|_\s*\{\s*[a-zA-Z]\s*[+-]\s*1\}", span))


def limit_value(text):
    """Read a single exact scalar without evaluating arbitrary source expressions."""
    text = text.strip()
    if len(text) > 80:
        return None
    text = re.sub(r"^([+-]?)\\[dt]?frac\s*\{(-?\d+)\}\s*\{([1-9]\d*)\}$", r"\1\2/\3", text)
    if re.fullmatch(r"[+-]?\d+(?:\.\d+|/[1-9]\d*)?", text):
        return Fraction(text)
    return None


def formula_limit(span):
    match = _LIMIT_FORMULA.fullmatch(span.strip().rstrip("。"))
    if (match and match["expression"].strip() and span.count(r"\lim") == 1
            and limit_value(match["value"]) is not None):
        return match
    return None


def limit_sides(match):
    if r"\infty" in match["point"]:
        return ()
    return (match["side"].strip("{}"),) if match["side"] else ("-", "+")


_SHAPE = re.compile(r"(?<![\d.])([1-9]\d*)\s*(?:×|\\times|[xX])\s*([1-9]\d*)(?!\d)")


def _shape_label(shape):
    match = _SHAPE.fullmatch(shape.strip()) if isinstance(shape, str) else None
    return "×".join(match.groups()) if match else None


def _case_shape(params):
    """Only interpret a scalar as matrix order when the recorded rows confirm it."""
    shape = params.get("shape")
    label = _shape_label(shape)
    if "matrix" not in params:
        return label
    matrix = params["matrix"]
    if not (isinstance(matrix, list) and matrix and isinstance(matrix[0], list) and matrix[0]
            and all(isinstance(row, list) and len(row) == len(matrix[0]) for row in matrix)):
        return None
    actual = f"{len(matrix)}×{len(matrix[0])}"
    if type(shape) is int:
        label = f"{shape}×{shape}"
    return actual if label == actual else None


def _case_inputs(params):
    """Match dimension notation without editing the recorded inputs."""
    shape = _case_shape(params) if isinstance(params, dict) else None
    if shape:
        params = {**params, "shape": shape}
    return normalized_inputs(params)


def self_comparison_error(code, *, require_assert=False):
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError):
        return None

    def operand(node):
        # Serializing the same result twice does not make it independent.
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "str" and len(node.args) == 1 and not node.keywords):
            node = node.args[0]
        return ast.dump(node)

    def constant_indicator(node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"int", "str", "bool"}:
            return len(node.args) == 1 and constant_indicator(node.args[0])
        if isinstance(node, ast.Name):
            assignments = [a.value for a in tree.body if isinstance(a, ast.Assign) and a.lineno < node.lineno
                           and any(isinstance(t, ast.Name) and t.id == node.id for t in a.targets)]
            return len(assignments) == 1 and isinstance(assignments[0], ast.Constant)
        return isinstance(node, ast.Constant)

    has_assert = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            fields = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
            if "excluded_by" in fields and constant_indicator(fields.get("lhs")):
                return "excluded_by: calculate the premise indicator from the original input instead of a constant."
            if {"lhs", "rhs"} <= fields.keys() and operand(fields["lhs"]) == operand(fields["rhs"]):
                expression = ast.unparse(fields["lhs"])[:160]
                return f"Self-comparison in checks: lhs and rhs both use {expression}. Compute an independent reference."
        if isinstance(node, ast.Assert):
            test = node.test
            if isinstance(test, ast.Constant):
                return "Self-comparison: replace the constant assert with an independent check."
            if (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                    and operand(test.left) == operand(test.comparators[0])):
                return "Self-comparison in assert. Check against an independent reference."
            has_assert = True
    if require_assert and not has_assert:
        return "Missing self-check: repair the failed assertion instead of deleting it."
    return None


def render_execution(plan):
    """Add protocol framing to declared computed results, retaining sandbox checks."""
    if plan.action_type != "PYTHON_SANDBOX" or not plan.result_variable or not plan.var_map.strip():
        return plan
    tree = ast.parse(plan.code_or_query)
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    computation = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    # The sandbox still validates every node and the computed result independently.
    has_json = any(isinstance(node, ast.Import) and any(
        alias.name == "json" and not alias.asname for alias in node.names) for node in imports)
    code = ("" if has_json else "import json\n") + ast.unparse(
        ast.Module(body=imports + computation, type_ignores=[]))
    code += "\nprint('=== VAR_MAP ===')\nprint(" + repr(plan.var_map) + ")"
    code += "\nprint('=== RESULT ===')\nprint(json.dumps(" + plan.result_variable + ", ensure_ascii=False))"
    code += "\nprint('=== PLOT_DATA_JSON ===')\nprint('{}')"
    return plan.model_copy(update={"code_or_query": code, "result_variable": None})


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("Evidence values must be numeric")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite evidence")
    return Fraction(str(value))


def _approximate(value):
    """JSON stringification must not turn floating-point residuals into exact proofs."""
    return isinstance(value, float) or (isinstance(value, str) and "/" not in value
                                        and any(mark in value.lower() for mark in (".", "e")))


class EvidenceFormatError(ValueError):
    """Malformed tool output, not mathematical evidence against the textbook."""


def _error_bound(item):
    bound = _number(item.get("rhs_error_bound", 0))
    if bound < 0:
        raise ValueError("Negative error bound")
    return bound


def validate_limit_result(target, rows):
    """Bind the comparison to the printed value and cover each requested side per input."""
    match = formula_limit(target)
    if match:
        claimed = limit_value(match["value"])
        sides = limit_sides(match)
    elif direct_limit(target) and len(_LIMIT_CLAIM.findall(target)) == 1:
        end = re.fullmatch(r"\s*\$([^$]+)\$\s*[。.]?", target[_LIMIT_CLAIM.search(target).end():])
        if not end or (claimed := limit_value(end[1])) is None:
            return
        sides = ()
    else:
        return
    seen = set()
    for row in rows:
        if row["relation"] != "eq" or _number(row["lhs"]) != claimed:
            raise EvidenceFormatError("LIMIT_CHECK: compare the stated limit as lhs using eq")
        if sides:
            side = row.get("limit_side")
            if side not in sides or not row.get("case_params"):
                raise EvidenceFormatError("LIMIT_CHECK: record the requested limit_side and shared case_params")
            key = (_case_key(row), side)
            if key in seen:
                raise EvidenceFormatError("LIMIT_CHECK: duplicate side for the same input")
            seen.add(key)
    if any((key, side) not in seen for key, _ in seen for side in sides):
        raise EvidenceFormatError("LIMIT_CHECK: both sides required at a two-sided finite limit")


def validate_numeric_proof(payload, *, target=""):
    """Normalize exact vector equalities in place and validate the numeric RESULT contract."""
    checks = payload.get("checks")
    if not isinstance(checks, list) or not checks:
        raise EvidenceFormatError("RESULT.checks must be a nonempty list")
    if type(payload.get("symbolic_equivalence")) is not bool:
        raise EvidenceFormatError("RESULT.symbolic_equivalence must be a boolean")
    # Finite approximations alone cannot refute an infinite expression.
    limit_target = _INFINITE_EXPRESSION.search(target) or _LIMIT_CLAIM.search(target)
    for index, item in enumerate(checks):
        if not isinstance(item, dict):
            raise EvidenceFormatError(f"checks[{index}] must be an object")
        # A reversible operation can return an integer state vector. Its exact
        # equality is equivalent to zero differing positions. Retain raw stdout.
        left, right = item.get("lhs"), item.get("rhs")
        if (item.get("relation") == "eq" and not limit_target and "rhs_error_bound" not in item
                and isinstance(left, list) and isinstance(right, list) and left and len(left) == len(right)
                and all(type(value) is int for seq in (left, right) for value in seq)):
            item.update(lhs=sum(a != b for a, b in zip(left, right)), rhs=0,
                        label=str(item.get("label", "")) + "（不相同的位置数）")
        for field in ("lhs", "rhs"):
            try:
                _number(item.get(field))
            except (ValueError, TypeError, OverflowError, ZeroDivisionError):
                raise EvidenceFormatError(f"checks[{index}].{field} must be a finite number or numeric fraction string; put symbolic/prose descriptions in notes") from None
        if limit_target and "rhs_error_bound" not in item:
            raise EvidenceFormatError("For a limit or infinite expression compare the claimed value (lhs) "
                                      "with an independent rhs and a justified rhs_error_bound, zero only "
                                      "for an exact derivation. Do not compare a finite value to its limit.")
        if "rhs_error_bound" in item:
            try:
                _error_bound(item)
            except (ValueError, OverflowError, ZeroDivisionError):
                raise EvidenceFormatError(f"checks[{index}].rhs_error_bound must be finite and nonnegative") from None
            if not isinstance(payload.get("notes"), str) or not payload["notes"].strip():
                raise EvidenceFormatError("Explain the error bound or exact derivation in RESULT.notes")
        if item.get("relation") not in {"eq", "le", "ge"}:
            raise EvidenceFormatError(f"checks[{index}].relation must be eq/le/ge, expressing the source claim even when the calculation disproves it")
        if "case_params" in item and not isinstance(item["case_params"], dict):
            raise EvidenceFormatError(f"checks[{index}].case_params must be an object")
        for field in ("legal", "nondegenerate"):
            if type(item.get(field)) is not bool:
                raise EvidenceFormatError(f"checks[{index}].{field} must be a boolean")
    if limit_target:
        validate_limit_result(target, checks)


def proof_checks(payload: dict) -> tuple[bool, bool, int]:
    """Independently compare numeric tool outputs; model verdict text is insufficient."""
    return _proof_checks(payload, load_config().model)


def _proof_checks(payload, cfg):
    checks = payload.get("checks", [])
    if not isinstance(checks, list) or not checks:
        return False, False, 0
    contradictions, all_pass, nondegenerate = False, True, set()
    for item in checks:
        try:
            lhs, rhs = _number(item["lhs"]), _number(item["rhs"])
            relation = item.get("relation", "eq")
            approximate = _approximate(item["lhs"]) or _approximate(item["rhs"])
            bound = _error_bound(item)
            tolerance = (max(_number(cfg.proof_abs_tol), _number(cfg.proof_rel_tol) * max(abs(lhs), abs(rhs)))
                         if approximate else 0)
            # Overlap is inconclusive. Only a separated interval proves a violation.
            delta = lhs - rhs
            if relation == "eq":
                passed = bound == 0 and abs(delta) <= tolerance
                violated = abs(delta) > bound + tolerance
            elif relation == "le":
                passed = delta + bound <= tolerance
                violated = delta > bound + tolerance
            elif relation == "ge":
                passed = delta - bound >= -tolerance
                violated = -delta > bound + tolerance
            else:
                raise ValueError("Unknown evidence relation")
            legal = item.get("legal") is True
            contradictions |= legal and violated
            all_pass &= legal and passed
            if legal and item.get("nondegenerate") is True:
                # Distinct numerical cases, not repeated rows with renamed labels.
                nondegenerate.add(_case_key(item))
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError):
            return False, False, 0
    return contradictions, all_pass, len(nondegenerate)


def _case_key(item):
    params = item.get("case_params")
    if isinstance(params, dict) and params:
        return canonical(_case_inputs(params))
    return canonical([item.get("lhs"), item.get("rhs"), item.get("relation")])


def counterexample_inputs(proof):
    """Keep one copy of each failing input, never silently omit an unrecorded witness."""
    inputs = {}
    cfg = load_config().model
    for row in proof.get("checks", []):
        if not _proof_checks({"checks": [row]}, cfg)[0]:
            continue
        params = row.get("case_params")
        if not isinstance(params, dict) or not params:
            return []
        inputs.setdefault(_case_key(row), params)
    return list(inputs.values())

def valid_evidence(claim, state):
    for ledger in claim.get("ledger_rounds", []):
        if ledger["action_type"] != "PYTHON_SANDBOX" or ledger["var_map_check"] != "PASS":
            continue
        try:
            output = json.loads(ledger["tool_output_summary"])
            if output.get("exit_code") == 0 and output.get("timed_out") is False and proof_checks(output.get("result") or {})[0]:
                return True
        except (ValueError, KeyError, TypeError):
            continue
    for index, event in enumerate(state["events"]):
        if event.get("event") != "reference_blind_review" or event.get("confirmed") is not True or event.get("claim_id") != claim["claim_id"]:
            continue
        decision = next((e for e in state["events"][index + 1:] if e.get("event") == "audit_decision"
                         and e.get("claim_id") == claim["claim_id"] and not e.get("reverify")), None)
        if decision and decision["round_id"] <= len(claim.get("ledger_rounds", [])):
            return True
    return False

def normalized_inputs(value):
    """Use the same numeric identity for experiment retries and coverage."""
    if isinstance(value, dict):
        return {k: normalized_inputs(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [normalized_inputs(v) for v in value]
    number = _fraction(value)
    return {"rational": str(number)} if number is not None else value
