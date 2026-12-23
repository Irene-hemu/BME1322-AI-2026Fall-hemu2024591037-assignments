"""四层循证审校引擎的隔离沙箱扩展与精确常数复算。"""
import ast
from importlib.util import module_from_spec, spec_from_file_location

from .contracts import ExecutionPlan
from ..config import load_config
from .arithmetic import _arithmetic
from ..tools import python_sandbox

_spec = spec_from_file_location(python_sandbox.__name__, python_sandbox.__file__)
box = module_from_spec(_spec)
_spec.loader.exec_module(box)
for module, names in {
    "sympy": "Piecewise Interval FiniteSet Mod floor ceiling eye zeros ones diag series collect trigsimp "
             "And Or Not true false logcombine factorint conjugate re im sign numer denom nsimplify Matrix.hstack Matrix.vstack",
    "math": "dist",
    "decimal": "ROUND_HALF_UP ROUND_HALF_EVEN",
    "numpy": "dtype argwhere array_equal count_nonzero outer full trace",
}.items():
    box._EXPORTS[module].update(names.split())
    box._PATHS.update(module + "." + n for n in names.split())
box._METHODS.update("join split strip replace coeff as_numer_denom eigenvals rank flatten argmax removeO degree rewrite quantize hstack vstack".split())
box._PROPERTIES.update("lhs rhs args is_positive is_nonnegative is_zero ndim size rows cols is_zero_matrix p q".split())
box._CONSTANTS.update({"numpy.float64", "numpy.int64", "decimal.ROUND_HALF_UP", "decimal.ROUND_HALF_EVEN"})
box._CONSTANTS.update({"sympy.true", "sympy.false"})

class Gate(box._Gate):
    def visit_FunctionDef(self, node):
        """注解仅作说明，默认参数只接受简单常量，再复用原有函数限制。"""
        if getattr(node, "type_params", []):
            self.reject("Generic functions forbidden")
        for arg in [node, *node.args.posonlyargs, *node.args.args]:
            field = "returns" if arg is node else "annotation"
            annotation = getattr(arg, field)
            if annotation and any(not isinstance(n, (ast.Name, ast.Load, ast.Tuple, ast.Subscript,
                                                      ast.Constant, ast.BinOp, ast.BitOr)) or
                                  isinstance(n, ast.Name) and n.id.startswith("_") for n in ast.walk(annotation)):
                self.reject("Unsafe annotation")
            setattr(arg, field, None)
        defaults = node.args.defaults
        for value in defaults:
            if not isinstance(value, ast.Constant) and not (
                    isinstance(value, ast.UnaryOp) and isinstance(value.op, (ast.UAdd, ast.USub))
                    and isinstance(value.operand, ast.Constant)):
                self.reject("Nonliteral default")
        node.args.defaults = []
        super().visit_FunctionDef(node)
        node.args.defaults = defaults

    def visit_Call(self, node):
        """禁止把回调传给会在库内部调用函数的参数。"""
        if any(k.arg in {"cls", "key", "default_factory"} for k in node.keywords):
            self.reject("Callbacks forbidden")
        if self.path(node.func) in {"sympy.Matrix.hstack", "sympy.Matrix.vstack"}:
            self.call_targets.add(id(node.func.value))
        if isinstance(node.func, ast.Attribute) and node.func.attr == "rewrite":
            if len(node.args)!=1 or self.path(node.args[0]) not in {"sympy.exp","sympy.sin","sympy.cos"}:
                self.reject("Unsupported rewrite target")
            self.call_targets.add(id(node.args[0]))
        super().visit_Call(node)

# 在隔离子进程按实际接收者分流，保留 SymPy 对动态字符串的拦截。
_RUNTIME = '''
import re as _re
from fractions import Fraction as _Fraction
def _normalize(x):
    """只转换已知标量和容器，准确保留有理数。"""
    if isinstance(x, dict):
        return {k:_normalize(v) for k,v in x.items()}
    if isinstance(x, (set, frozenset)):
        x = sorted(x, key=repr)
    if isinstance(x, (list, tuple)):
        return [_normalize(v) for v in x]
    sp, np = _sys.modules.get("sympy"), _sys.modules.get("numpy")
    if isinstance(x, _Fraction) or sp and isinstance(x, sp.Rational):
        return int(x) if x.denominator == 1 else str(x)
    if sp and (x is sp.true or x is sp.false) or np and isinstance(x, np.bool_):
        return bool(x)
    if np and isinstance(x, np.integer):
        return int(x)
    if sp and isinstance(x, sp.Float) or np and isinstance(x, np.floating):
        return float(x)
    return x
_strict = _numeric_call
def _numeric_call(fn, /, *args, **kw):
    owner = getattr(fn, "__self__", None)
    module = getattr(fn, "__module__", "") or type(owner).__module__
    if isinstance(owner, str) or module.split(".")[0] in ("numpy", "scipy", "decimal"):
        return fn(*args, **kw)
    if fn is getattr(_sys.modules.get("sympy"), "Rational", None):
        if all(type(x) in (int, float) or type(x) is str and
               _re.fullmatch(r"[+-]?(?:[0-9]+/[0-9]+|[0-9]*\\.?[0-9]+(?:[eE][+-]?[0-9]+)?)", x)
               for x in (*args, *kw.values())):
            return fn(*args, **kw)
    def inspect_value(x):
        if isinstance(x, (list, tuple, set, dict, frozenset)):
            for v in x:
                inspect_value(v)
            if isinstance(x, dict):
                for v in x.values():
                    inspect_value(v)
        elif isinstance(x, (str, bytes)) or hasattr(x, "__next__"):
            raise ValueError("Scientific string parsing or iterator forbidden")
        elif type(x).__module__.startswith("numpy") and x.dtype.kind not in "biufc":
            raise ValueError("Non-numeric array")
    if module.startswith("sympy") and fn is not getattr(_sys.modules.get("sympy"), "limit", None):
        inspect_value((args, kw))
    return _strict(fn, *args, **kw)
'''

class Wrapper(box._WrapScientificCalls):
    def visit_Call(self, node):
        """在子进程的 JSON 输出边界统一类型。"""
        dumps = self.gate.path(node.func) == "json.dumps"
        node = super().visit_Call(node)
        if dumps and node.args:
            node.args[0] = ast.Call(ast.Name("_normalize", ast.Load()), [node.args[0]], [])
        return node

    def visit_Module(self, node):
        """只在用户代码完成检查和改写后插入可信运行时。"""
        self.generic_visit(node)
        node.body[:0] = ast.parse(_RUNTIME).body
        return node

box._Gate, box._WrapScientificCalls = Gate, Wrapper

def run_math_sandbox(code, timeout_sec=None):
    """执行带三段输出标记的脚本，沿用原超时和环境清理。"""
    return box.run_sandbox(code, timeout_sec)

def exact_plan(span):
    """只把无变量的四则等式翻译为 Fraction，逐个等号独立对照。"""
    expr = span.strip().strip("$").removeprefix(r"\[").removesuffix(r"\]")
    if "=" not in expr or len(expr) > load_config().sandbox_max_code_chars:
        return None
    try:
        first, *rest = map(_arithmetic, expr.split("="))
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return None
    code = f"""from fractions import Fraction
original = {first}
terms = [{', '.join(rest)}]
checks = [dict(lhs=str(x),rhs=str(original),relation='eq',legal=True,nondegenerate=True,
               case_params=dict(step=i)) for i,x in enumerate(terms,1)]
result = dict(symbolic_equivalence=False,checks=checks)"""
    return ExecutionPlan(action_type="PYTHON_SANDBOX", code_or_query=code, tested_params={},
                         rationale="精确分数复算", result_variable="result",
                         var_map="original 为等式最左项，terms 为其余各项。")
