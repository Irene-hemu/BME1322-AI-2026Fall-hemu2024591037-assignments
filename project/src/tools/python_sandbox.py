"""Restricted mathematical Python subset in a timed isolated subprocess.

This is an AST capability gate, not an OS/VM security boundary. No arbitrary
Python capabilities, reflection, filesystem APIs, networking, or process APIs.
"""
import ast
import json
import math
import os
import subprocess
import sys
import tempfile
from time import perf_counter

from ..config import load_config
from ..schemas import SandboxResult


class SandboxSecurityError(ValueError):
    pass


class OutputFormatError(ValueError):
    pass


_BUILTINS = set("print abs min max sum range len list tuple dict set frozenset sorted zip enumerate round float int complex bool str all any reversed isinstance divmod pow hash".split())
_FORBIDDEN_NAMES = set("open exec eval compile globals locals vars getattr setattr delattr hasattr type object input help dir breakpoint memoryview bytes bytearray classmethod staticmethod property exit quit".split())
_EXPORTS = {
    "math": set("sqrt isqrt sin cos tan asin acos atan atan2 sinh cosh tanh exp log log2 log10 log1p expm1 factorial comb perm gcd lcm floor ceil trunc fabs fsum prod hypot degrees radians isclose isfinite isinf isnan pi e tau inf nan".split()),
    "cmath": set("sqrt sin cos tan exp log log10 phase polar rect isclose isfinite isinf isnan pi e inf nan".split()),
    "fractions": {"Fraction"}, "decimal": {"Decimal"},
    "itertools": set("product permutations combinations combinations_with_replacement accumulate chain repeat islice count".split()),
    "functools": {"reduce"}, "collections": {"Counter", "deque"},
    "json": {"dumps", "loads"},
    "random": set("seed random uniform randint randrange choice choices sample shuffle gauss normalvariate getrandbits".split()),
    "statistics": set("mean fmean median median_low median_high mode multimode variance pvariance stdev pstdev geometric_mean harmonic_mean".split()),
    "sympy": set("Symbol symbols Integer Rational Float Matrix ImmutableMatrix Eq Ne Sum Product summation product simplify expand factor cancel together apart diff integrate limit solve solveset linsolve nonlinsolve Poly degree sqrt root exp log sin cos tan asin acos atan sinh cosh tanh factorial binomial Abs Min Max N pi E I oo S".split()) - {"S"},
    "numpy": set("array asarray arange linspace logspace zeros ones eye diag reshape transpose concatenate stack vstack hstack dot matmul einsum sum prod mean median std var min max argmin argmax all any allclose isclose isfinite isnan isinf sqrt exp log log2 log10 sin cos tan abs maximum minimum clip where power unique sort diff gradient trapz trapezoid float64 int64 pi e inf nan".split()),
    "numpy.linalg": set("norm solve inv det eig eigvals eigh svd matrix_rank lstsq".split()),
    "numpy.random": set("seed random rand randn uniform normal randint choice".split()),
    "scipy": set(),
    "scipy.special": set("gamma gammaln beta betaln erf erfc expit logit factorial comb".split()),
    "scipy.linalg": set("solve inv det eig eigvals eigh svd norm lstsq".split()),
}
_MODULES = {name.split(".")[0] for name in _EXPORTS}
_PATHS = {f"{module}.{name}" for module, names in _EXPORTS.items() for name in names}
_CONSTANTS = {
    f"{module}.{name}" for module in ("math", "cmath", "sympy", "numpy")
    for name in ("pi", "e", "tau", "inf", "nan", "E", "I", "oo", "float64", "int64")
} - {"numpy.float64", "numpy.int64"}
_METHODS = set("subs evalf simplify expand factor doit equals diff integrate limit det inv norm dot cross transpose reshape tolist item sum prod mean min max append extend add update discard remove clear union intersection difference symmetric_difference issubset issuperset isdisjoint pop popleft appendleft count index get items keys values setdefault sort reverse most_common elements copy".split())
_DATA_METHODS = set("append extend add update discard remove clear union intersection difference symmetric_difference issubset issuperset isdisjoint pop popleft appendleft count index get items keys values setdefault sort reverse most_common elements copy".split())
_PROPERTIES = {"shape", "T", "real", "imag", "numerator", "denominator", "free_symbols",
               "is_real", "is_integer", "is_finite"}
_TEXT_SAFE = {"sympy.Symbol", "sympy.symbols", "decimal.Decimal", "fractions.Fraction", "json.dumps", "json.loads"}
_NODES = {
    ast.Module, ast.Expr, ast.Assign, ast.AugAssign, ast.Import, ast.ImportFrom,
    ast.alias, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.Call, ast.keyword, ast.Attribute, ast.Subscript,
    ast.Slice, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
    ast.If, ast.For, ast.While, ast.Break, ast.Continue, ast.Pass, ast.Assert,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.JoinedStr, ast.FormattedValue, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.FloorDiv, ast.Mod, ast.Pow, ast.MatMult, ast.USub, ast.UAdd, ast.Not,
    ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
    ast.In, ast.NotIn, ast.Is, ast.IsNot,
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.BitOr, ast.BitAnd, ast.BitXor, ast.Invert, ast.LShift, ast.RShift, ast.Starred,
}


class _Gate(ast.NodeVisitor):
    def __init__(self, tree):
        self.aliases = {}
        self.functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        if len(self.functions) != sum(isinstance(node, ast.FunctionDef) for node in tree.body):
            self.reject("Duplicate function definition")
        self.in_function = False
        self.call_targets = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}

    def reject(self, message):
        raise SandboxSecurityError(message)

    def generic_visit(self, node):
        if type(node) not in _NODES:
            self.reject(f"AST node forbidden: {type(node).__name__}")
        super().generic_visit(node)

    def register(self, name, path):
        if name.startswith("_") or name in self.aliases or name in _BUILTINS:
            self.reject(f"Import alias forbidden: {name}")
        self.aliases[name] = path

    def visit_Import(self, node):
        for item in node.names:
            if item.name not in _EXPORTS or item.name.split(".")[0] not in _MODULES:
                self.reject(f"Import forbidden: {item.name}")
            self.register(item.asname or item.name.split(".")[0], item.name if item.asname else item.name.split(".")[0])

    def visit_ImportFrom(self, node):
        if node.level or node.module not in _EXPORTS:
            self.reject(f"Import forbidden: {node.module}")
        for item in node.names:
            path = f"{node.module}.{item.name}"
            if path not in _PATHS and path not in _EXPORTS:
                self.reject(f"Import capability forbidden: {path}")
            self.register(item.asname or item.name, path)

    def visit_FunctionDef(self, node):
        if self.in_function or node.decorator_list or node.returns or node.type_comment:
            self.reject("Nested/decorated/annotated functions forbidden")
        if node.name.startswith("_") or node.name in _BUILTINS | _FORBIDDEN_NAMES or node.name in self.aliases:
            self.reject("Protected function name")
        args = node.args
        if args.vararg or args.kwarg or args.defaults or args.kw_defaults or args.kwonlyargs:
            self.reject("Only plain positional function arguments allowed")
        self.in_function = True
        for arg in args.posonlyargs + args.args:
            if arg.annotation or arg.arg.startswith("_") or arg.arg in _BUILTINS | _FORBIDDEN_NAMES | self.functions or arg.arg in self.aliases:
                self.reject("Protected/annotated function argument")
        self.generic_visit(node)
        self.in_function = False

    def visit_Name(self, node):
        if (node.id.startswith("_") and node.id != "_") or node.id in _FORBIDDEN_NAMES:
            self.reject(f"Private or reflective name forbidden: {node.id}")
        if isinstance(node.ctx, ast.Store) and (node.id in self.aliases or node.id in _BUILTINS or node.id in self.functions):
            self.reject(f"Rebinding a protected name: {node.id}")
        if node.id in self.functions and isinstance(node.ctx, ast.Load) and id(node) not in self.call_targets:
            self.reject("Function aliases and callbacks forbidden")
        path = self.aliases.get(node.id)
        if (isinstance(node.ctx, ast.Load) and path in _PATHS and path not in _CONSTANTS
                and id(node) not in self.call_targets):
            self.reject("Passing scientific callables as values is forbidden")

    def path(self, node):
        if isinstance(node, ast.Name):
            return self.aliases.get(node.id)
        if isinstance(node, ast.Attribute):
            base = self.path(node.value)
            return f"{base}.{node.attr}" if base else None
        return None

    def visit_Attribute(self, node):
        path = self.path(node)
        if node.attr.startswith("_"):
            self.reject(f"Private attribute forbidden: {node.attr}")
        if path:
            if path not in _PATHS and path not in _EXPORTS:
                self.reject(f"Scientific capability forbidden: {path}")
            if path in _PATHS and path not in _CONSTANTS and id(node) not in self.call_targets:
                self.reject("Passing scientific callables as values is forbidden")
        elif node.attr not in _METHODS | _PROPERTIES:
            self.reject(f"Instance capability forbidden: {node.attr}")
        elif node.attr in _METHODS and id(node) not in self.call_targets:
            self.reject("Passing bound methods as values is forbidden")
        if not isinstance(node.ctx, ast.Load):
            self.reject("Attribute mutation forbidden")
        self.generic_visit(node)

    def visit_Assign(self, node):
        # No function/module aliases: all call targets remain statically visible.
        path = self.path(node.value)
        if path in _CONSTANTS:
            self.generic_visit(node)
            return
        if path or isinstance(node.value, ast.Attribute):
            if not (isinstance(node.value, ast.Attribute) and node.value.attr in _PROPERTIES):
                self.reject("Assigning module/function capabilities is forbidden")
        self.generic_visit(node)

    def visit_Call(self, node):
        path = self.path(node.func)
        if isinstance(node.func, ast.Name):
            if node.func.id not in _BUILTINS | self.functions and path not in _PATHS:
                self.reject(f"Call forbidden: {node.func.id}")
        elif isinstance(node.func, ast.Attribute):
            if path and path not in _PATHS:
                self.reject(f"Call forbidden: {path}")
            if not path and node.func.attr not in _METHODS:
                self.reject(f"Method forbidden: {node.func.attr}")
        else:
            self.reject("Indirect calls are forbidden")
        if any(item.arg is None or item.arg in {"file", "out"} for item in node.keywords):
            self.reject("Expanded keywords or output redirection forbidden")
        self.generic_visit(node)


class _WrapScientificCalls(ast.NodeTransformer):
    def __init__(self, gate):
        self.gate = gate

    def visit_ListComp(self, node):
        # Check the actual container at runtime for [x for x in rows if x != scalar].
        # Do not change row ordering or silently choose a flattening convention.
        node = self.generic_visit(node)
        if len(node.generators) != 1 or not isinstance(node.elt, ast.Name):
            return node
        loop = node.generators[0]
        if not isinstance(loop.target, ast.Name) or loop.target.id != node.elt.id or len(loop.ifs) != 1:
            return node
        cond = loop.ifs[0]
        if not (isinstance(cond, ast.Compare) and len(cond.ops) == 1
                and isinstance(cond.ops[0], (ast.Eq, ast.NotEq))):
            return node
        left, right = cond.left, cond.comparators[0]
        if isinstance(left, ast.Constant):
            left, right = right, left
        if (isinstance(left, ast.Name) and left.id == loop.target.id
                and isinstance(right, ast.Constant) and type(right.value) in (int, float)):
            loop.iter = ast.copy_location(ast.Call(
                func=ast.Name(id="_check_scalar_filter", ctx=ast.Load()), args=[loop.iter], keywords=[]), loop.iter)
        return node

    def visit_Assert(self, node):
        """Expose both measured operands on failure without evaluating them twice."""
        node = self.generic_visit(node)
        test = node.test
        if (node.msg is None and isinstance(test, ast.Compare) and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)):
            test.left = ast.NamedExpr(ast.Name("_check_left", ast.Store()), test.left)
            test.comparators[0] = ast.NamedExpr(ast.Name("_check_right", ast.Store()), test.comparators[0])
            node.msg = ast.Dict([ast.Constant("lhs"), ast.Constant("rhs")],
                                [ast.Name("_check_left", ast.Load()), ast.Name("_check_right", ast.Load())])
        return node

    def visit_Call(self, node):
        path = self.gate.path(node.func)
        is_builtin = isinstance(node.func, ast.Name) and node.func.id in _BUILTINS
        node = self.generic_visit(node)
        if is_builtin or path in _TEXT_SAFE or (isinstance(node.func, ast.Name) and node.func.id in self.gate.functions):
            return node
        if not path and isinstance(node.func, ast.Attribute) and node.func.attr in _DATA_METHODS:
            return ast.copy_location(ast.Call(
                func=ast.Name(id="_data_call", ctx=ast.Load()),
                args=[node.func, *node.args], keywords=node.keywords,
            ), node)
        # Scientific libraries often sympify strings with eval internally.
        # Reject strings recursively at runtime, including dynamically built ones.
        return ast.copy_location(ast.Call(
            func=ast.Name(id="_numeric_call", ctx=ast.Load()),
            args=[node.func, *node.args], keywords=node.keywords,
        ), node)


def validate_code(code: str) -> tuple[ast.Module, _Gate]:
    if len(code) > load_config().sandbox_max_code_chars:
        raise SandboxSecurityError("Code exceeds configured limit")
    tree = ast.parse(code)
    gate = _Gate(tree)
    # Imports must be at module top level and before computation.
    seen_computation = False
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if seen_computation:
                raise SandboxSecurityError("Imports must precede computation")
            gate.visit(node)
        else:
            seen_computation = True
            if any(isinstance(child, (ast.Import, ast.ImportFrom)) for child in ast.walk(node)):
                raise SandboxSecurityError("Nested imports forbidden")
            gate.visit(node)
    return tree, gate


_MARKERS = ("=== VAR_MAP ===", "=== RESULT ===", "=== PLOT_DATA_JSON ===")


def parse_output(stdout: str) -> tuple[str, str, dict]:
    """Require exactly three ordered full-line markers and a finite JSON object."""
    lines = stdout.splitlines()
    markers = [(i, line) for i, line in enumerate(lines) if line in _MARKERS]
    if [line for _, line in markers] != list(_MARKERS):
        raise OutputFormatError("Expected exactly three ordered output markers")
    a, b, c = [position for position, _ in markers]
    var_map = "\n".join(lines[a + 1:b]).strip()
    result = "\n".join(lines[b + 1:c]).strip()
    if not var_map or not result:
        raise OutputFormatError("VAR_MAP and RESULT must not be empty")

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON number: {value}")

    def unique_object(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate JSON key: {key}")
            value[key] = item
        return value

    try:
        plot = json.loads("\n".join(lines[c + 1:]), parse_constant=reject_constant,
                          object_pairs_hook=unique_object)
        if not isinstance(plot, dict):
            raise ValueError("PLOT_DATA_JSON must be an object")
        def check_finite(value):
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite plot data")
            if isinstance(value, dict):
                for item in value.values():
                    check_finite(item)
            elif isinstance(value, list):
                for item in value:
                    check_finite(item)
        check_finite(plot)
    except (ValueError, RecursionError) as error:
        raise OutputFormatError(f"Invalid plot JSON: {error}") from error
    return var_map, result, plot


def _program(tree, gate, seed: int, output_limit: int) -> str:
    source = ast.unparse(ast.fix_missing_locations(_WrapScientificCalls(gate).visit(tree)))
    prelude = f'''
import sys as _sys
import random as _random
_random.seed({seed})
_sys.stdout.reconfigure(encoding="utf-8", errors="strict")
_sys.stderr.reconfigure(encoding="utf-8", errors="strict")
class _CappedWriter:
    def __init__(self, stream):
        self.stream = stream
        self.remaining = {output_limit}
    def write(self, text):
        if len(text) > self.remaining:
            raise RuntimeError("Sandbox output limit exceeded")
        self.remaining -= len(text)
        return self.stream.write(text)
    def flush(self):
        return self.stream.flush()
_sys.stdout = _CappedWriter(_sys.stdout)
_sys.stderr = _CappedWriter(_sys.stderr)
def _check_scalar_filter(values):
    if isinstance(values, (list, tuple)) and values and all(isinstance(v, (list, tuple)) for v in values):
        raise ValueError("Scalar filter applied to rows. Select the intended column or flatten by the source order before filtering.")
    return values
def _numeric_call(function, *args, **kwargs):
    def check(value):
        if isinstance(value, (str, bytes)):
            raise ValueError("Scientific string parsing is forbidden; use Symbol/symbols and numeric expressions")
        if isinstance(value, (list, tuple, set)):
            for item in value:
                check(item)
        elif isinstance(value, dict):
            for key, item in value.items():
                check(key)
                check(item)
    # SymPy's direction is an enum, not an expression. Keep all operands numeric.
    is_limit = function is getattr(_sys.modules.get("sympy"), "limit", None)
    def direction(value):
        return type(value) is str and value in ("+", "-")
    check(args[:3] if is_limit and len(args) == 4 and direction(args[3]) else args)
    for key, value in kwargs.items():
        if is_limit and key == "dir" and direction(value):
            continue
        check(value)
    return function(*args, **kwargs)
def _data_call(function, *args, **kwargs):
    owner = getattr(function, "__self__", None)
    if isinstance(owner, (list, dict, tuple, set)):
        return function(*args, **kwargs)
    return _numeric_call(function, *args, **kwargs)
'''
    if any(path.startswith("numpy") for path in gate.aliases.values()):
        prelude += f"\nimport numpy as _np\n_np.random.seed({seed})\n"
    return prelude + "\n" + source


def run_sandbox(code: str, timeout_sec: float | None = None) -> SandboxResult:
    config = load_config()
    timeout = config.sandbox_timeout_sec if timeout_sec is None else timeout_sec
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= config.sandbox_timeout_sec:
        raise ValueError("timeout must be positive and at most the configured limit")
    started = perf_counter()
    try:
        tree, gate = validate_code(code)
    except (SandboxSecurityError, SyntaxError, RecursionError) as error:
        return SandboxResult(exit_code=2, timed_out=False, raw_stdout="",
                             stderr=f"AST_REJECTED: {error}", duration_ms=(perf_counter() - started) * 1000)
    # No inherited API keys, proxies, Python path, or user-site customizations.
    env = {key: os.environ[key] for key in ("SystemRoot", "WINDIR") if key in os.environ}
    env.update({"PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    config.runtime_path.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sandbox-", dir=config.runtime_path) as temp_dir:
        env.update({"TEMP": temp_dir, "TMP": temp_dir, "HOME": temp_dir, "USERPROFILE": temp_dir})
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-c", _program(tree, gate, config.seed, config.sandbox_max_output_chars)],
                cwd=temp_dir, timeout=timeout, capture_output=True, text=True,
                encoding="utf-8", errors="replace", env=env,
            )
        except subprocess.TimeoutExpired as error:
            def decode(value):
                return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else (value or "")
            return SandboxResult(exit_code=124, timed_out=True, raw_stdout=decode(error.stdout),
                                 stderr=decode(error.stderr) + "\nTIMEOUT", duration_ms=(perf_counter() - started) * 1000)
    var_map = result = plot = None
    stderr, exit_code = completed.stderr, completed.returncode
    if exit_code == 0:
        try:
            var_map, result, plot = parse_output(completed.stdout)
        except OutputFormatError as error:
            exit_code = 3
            stderr += f"\nOUTPUT_FORMAT_ERROR: {error}"
    return SandboxResult(
        exit_code=exit_code, timed_out=False, var_map_block=var_map,
        result_block=result, plot_data=plot, raw_stdout=completed.stdout,
        stderr=stderr, duration_ms=(perf_counter() - started) * 1000,
    )
