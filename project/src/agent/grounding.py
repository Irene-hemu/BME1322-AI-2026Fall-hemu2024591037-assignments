import ast
from fractions import Fraction
import re

NUMBER = r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)"


_ILLUSTRATIVE_CLAUSE = re.compile(r"(?:例如|比如|如取|当取|举例)[^。；;\n]*")

_LITERAL = re.compile(rf"{NUMBER}(?:\s*/\s*[+-]?\d+)?")


def _fraction(value):
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        if len(str(value)) > 40 or not _LITERAL.fullmatch(str(value).strip()):
            return None
        return Fraction(str(value).replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return None


def _tree(code):
    try:
        return ast.parse(code)
    except SyntaxError:
        # The sandbox's existing syntax-error repair owns malformed Python.
        return None


def filter_illustrations(text):
    return _ILLUSTRATIVE_CLAUSE.sub("", text)


def fixed_premise_error(text, params, code="", *, audited_settings=()):
    """Enforce unambiguous literal assignments/bounds, never infer missing ones."""
    text = filter_illustrations(text).replace("\\", "").replace("$", "")
    name = r"(?<![\w])([A-Za-z][A-Za-z_]*|[α-ωΑ-Ω])"
    end = r"(?![\w]|\.\d|\s*[/+*^])"
    fixed = {}
    assignment = r"(?:=|＝|固定为|固定是|等于|为|是)"
    for match in re.finditer(rf"{name}\s*{assignment}\s*({_LITERAL.pattern}){end}", text):
        fixed.setdefault(match.group(1), set()).add(_fraction(match.group(2)))
    actual = {key: [value] for key, value in params.items()}
    tree = _tree(code)
    if tree is not None:
        for node in tree.body:
            if isinstance(node, ast.Assign):
                try:
                    literal = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    continue
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        actual.setdefault(target.id, []).append(literal)
    for key, values in fixed.items():
        if key in audited_settings:
            continue
        if (len(values) == 1 and None not in values and key in actual
                and any(_fraction(value) not in values for value in actual[key])):
            required = str(next(iter(values)))
            return (f"Fixed source premise {key} was changed; required source value is {required}. "
                    "Preserve it in both the computation and every RESULT.case_params entry; "
                    "vary only legal free parameters. Derive source and reference sides independently.")
    vectors = {}
    for match in re.finditer(rf"{name}\s*{assignment}\s*\[([^\[\]\n]+)\]", text):
        vector = tuple(_fraction(part.strip()) for part in match.group(2).split(","))
        if vector and None not in vector:
            vectors.setdefault(match.group(1), set()).add(vector)
    for key, values in vectors.items():
        if key in audited_settings:
            continue
        if len(values) != 1:
            continue
        for value in actual.get(key, []):
            normalized = tuple(_fraction(v) for v in value) if isinstance(value, (list, tuple)) else None
            if normalized not in values:
                return f"Fixed source vector {key} was changed."
    operators = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b,
                 "<=": lambda a, b: a <= b, "≥": lambda a, b: a >= b, "≤": lambda a, b: a <= b}
    for match in re.finditer(rf"{name}\s*(>=|<=|>|<|≥|≤)\s*({_LITERAL.pattern}){end}", text):
        key, op, raw = match.groups()
        a_values, b = [_fraction(value) for value in actual.get(key, [])], _fraction(raw)
        if b is not None and any(a is not None and not operators[op](a, b) for a in a_values):
            return f"Source domain bound for {key} was violated."
    return None


def patch_clause_error(paragraph, old_text, new_text):
    """Prevent a local patch leaving an identical removed formula in its sentence."""
    start = paragraph.find(old_text)
    if start < 0:
        return None  # The main alignment gate reports this separately.
    end = start + len(old_text)
    left = max(paragraph.rfind(mark, 0, start) for mark in ("。", "！", "？", "\n")) + 1
    bounds = [paragraph.find(mark, end) for mark in ("。", "！", "？", "\n")]
    right = min((bound for bound in bounds if bound >= 0), default=len(paragraph))
    outside = paragraph[left:start] + paragraph[end:right]
    formulas = re.findall(r"\$([^$\n]+)\$", old_text)
    for formula in formulas:
        token = "$" + formula + "$"
        if token not in new_text and token in outside:
            return "Patch must cover every occurrence of the changed formula in the same sentence, including parentheses."
    return None
