"""Rebuild finite witnesses from failed plans through the math sandbox."""

import ast
import math
import re

from ..config import load_config
from . import engine
from .guards import division_path, explicit_domain_error, InvalidInput, UnsupportedDomain


class UnsupportedScript(UnsupportedDomain):
    """The original code needs an executor rewrite before it can be cross-checked."""


def execution_target(target):
    # Apply only to an anchored Python branch. Keep the original span for audit.
    span = re.sub(r"(?m)^[ \t]*(?:if|elif)\s+.+:[ \t]*$", "", target.highlight_span)
    return target.model_copy(update={"highlight_span": span})


def division_evidence(plan, target, source):
    params, assertions, branches, divisor = division_path(source, target.highlight_span, plan.tested_params)
    lines = [f"{name} = {value!r}" for name, value in params.items()]
    lines.extend(f"assert {ast.unparse(a)}" for a in assertions)
    lines.extend(f"assert not ({ast.unparse(b)})" for b in branches)
    lines.append(f"denominator = {ast.unparse(divisor)}")
    lines.append(f"""assert denominator == 0
result = dict(symbolic_equivalence=False, verification_kind='UNDEFINED_ON_VALID_INPUT',
              observed=dict(status='UNDEFINED', reason='DIVISION_BY_ZERO', denominator=denominator),
              expected=dict(status='DEFINED'), violation_expected=True,
              notes='Input assertions hold and earlier returns are bypassed. Compare denominator != 0 with 1.',
              checks=[dict(lhs=int(denominator != 0), rhs=1, relation='eq', legal=True,
                           nondegenerate=False, case_params={params!r})])""")
    probe = plan.model_copy(update=dict(code_or_query="\n".join(lines), tested_params=params,
        var_map=f"原函数同名形参，原分母 {ast.unparse(divisor)}，lhs 为分母非零指示，rhs 为定义要求。"))
    return engine.execute(probe, execution_target(target))


def _name(node):
    if not isinstance(node, ast.Name):
        raise UnsupportedDomain("Expected a single bound variable")
    return node.id


def _gradient_parts(plan):
    """Split the script at a first derivative. Keep only straight-line computations."""
    tree = ast.parse(plan.code_or_query)
    imports = [n for n in tree.body if isinstance(n, ast.Import)]
    aliases = [a.asname or a.name for n in imports for a in n.names if a.name == 'sympy']
    if len(aliases) != 1 or any(n.id.startswith('probe_') for n in ast.walk(tree) if isinstance(n, ast.Name)):
        raise UnsupportedDomain("Expected one SymPy import and fresh probe names")
    sp = aliases[0]
    items = [n for n in tree.body if n not in imports]
    if not all(isinstance(n, ast.Assign) and len(n.targets) == 1 for n in items):
        raise UnsupportedDomain("Only straight-line assignments can be replayed")
    assignments = {_name(n.targets[0]): n.value for n in items}
    diffs = [(k, v) for k, v in assignments.items() if isinstance(v, ast.Call) and ast.unparse(v.func) == sp + '.diff']
    if len(assignments) != len(items) or len(diffs) != 1 or len(diffs[0][1].args) != 2 or diffs[0][1].keywords:
        raise UnsupportedDomain("Expected a single first derivative and unique bindings")
    derivative, call = diffs[0]
    expression, coordinate = call.args
    name = _name(coordinate.value if isinstance(coordinate, ast.Subscript) else coordinate)
    value = assignments.get(name)
    params = plan.tested_params
    if value is None or name not in params:
        raise UnsupportedDomain("Unbound differentiation input")
    if isinstance(coordinate, ast.Subscript):
        if not isinstance(value, ast.Call) or ast.unparse(value.func) != sp + '.Matrix' or len(value.args) != 1:
            raise UnsupportedDomain("Expected a literal matrix input")
        value = value.args[0]
        index = ast.literal_eval(coordinate.slice)
        if type(index) is not int or not isinstance(params[name], list) or not 0 <= index < len(params[name]):
            raise UnsupportedDomain("Invalid differentiation index")
    if ast.literal_eval(value) != params[name]:
        raise UnsupportedDomain("Differentiation input was changed")
    point = params[name][index] if isinstance(coordinate, ast.Subscript) else params[name]
    if type(point) not in (int, float) or not math.isfinite(point):
        raise InvalidInput("Non-finite or non-scalar coordinate")
    prefix = [ast.unparse(n) for n in imports]
    body = []
    for key, val in assignments.items():
        if key == derivative:
            break
        body.append(f"    {key} = {ast.unparse(val)}")
        if key == name:
            body.append(f"    {ast.unparse(coordinate)} = probe_x")
    body.append(f"    return {ast.unparse(expression)}")
    prefix.extend(['def probe_function(probe_x):', *body])
    return sp, name, index if isinstance(coordinate, ast.Subscript) else None, point, '\n'.join(prefix), items, derivative


def gradient_evidence(plan, target, source):
    script_params = plan.tested_params
    try:
        sp, name, index, point, script, items, derivative = _gradient_parts(plan)
    except UnsupportedDomain as exc:
        raise UnsupportedScript(str(exc)) from exc
    if error := explicit_domain_error(source, script_params):
        raise InvalidInput(error)
    cfg = load_config().model
    # Use the first actual comparison from the original script. Recompute its
    # reference before running the existing point substitutions in the sandbox.
    original = '\n'.join(ast.unparse(n) if _name(n.targets[0]) != derivative
                         else f'{derivative} = probe_ref' for n in items)
    h = math.sqrt(cfg.proof_abs_tol) * max(1, abs(point))
    for delta in (h, h / 2):
        for offset in (-delta, delta):
            if point + offset == point:
                raise UnsupportedDomain('Unrepresentable step')
            value = point + offset
            if index is not None:
                value = list(script_params[name])
                value[index] = point + offset
            if error := explicit_domain_error(source, {**script_params, name: value}):
                raise InvalidInput(error)
    script += f"""
probe_point = {point!r}
probe_base = probe_function(probe_point)
probe_samples = []
for probe_h in [{h!r}, {h / 2!r}]:
    probe_plus = probe_function(probe_point + probe_h)
    probe_minus = probe_function(probe_point - probe_h)
    probe_forward = float((probe_plus - probe_base) / probe_h)
    probe_backward = float((probe_base - probe_minus) / probe_h)
    probe_samples.append(dict(step=probe_h, forward=probe_forward, backward=probe_backward,
                              central=(probe_forward + probe_backward) / 2))
probe_x = {sp}.Symbol('probe_x', real=True)
probe_ref = {sp}.diff(probe_function(probe_x), probe_x).subs(probe_x, probe_point)
{original}
probe_row = result['checks'][0]
assert 'rhs_error_bound' not in probe_row
result = dict(symbolic_equivalence=False, verification_kind='GRADIENT_CROSS_CHECK',
              differences=probe_samples, original_rhs=probe_row['rhs'],
              notes='Central differences at two steps, checked against differentiation before substitution.',
              checks=[dict(lhs=probe_row['lhs'], rhs=float(probe_ref), relation=probe_row['relation'],
                           legal=probe_row['legal'], nondegenerate=probe_row['nondegenerate'],
                           case_params=probe_row['case_params'])])"""
    probe = plan.model_copy(update=dict(code_or_query=script,
        var_map=plan.var_map + ' probe_x 为原求导分量，probe_function 为被求导式，lhs 为原式，rhs 为先求导再代入的值。'))
    record, proof = engine.execute(probe, target)
    row = proof['checks'][0]
    ref = row['rhs']
    if (row['case_params'] != script_params or not row['legal'] or row['relation'] != 'eq'
            or not engine.proof_checks({'checks': [dict(row, lhs=proof['original_rhs'])]})[1]):
        raise UnsupportedDomain('Original comparison does not match the derivative probe')
    for sample in proof['differences']:
        if not math.isclose(sample['central'], ref, rel_tol=cfg.proof_rel_tol, abs_tol=cfg.proof_abs_tol):
            raise UnsupportedDomain('Unstable central difference')
        for side in ('forward', 'backward'):
            if not math.isclose(sample[side], ref, rel_tol=math.sqrt(cfg.proof_rel_tol), abs_tol=math.sqrt(cfg.proof_abs_tol)):
                raise UnsupportedDomain('One-sided slopes disagree')
    return record, proof
