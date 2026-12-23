"""No keys or private examples. Run the whole Review Agent path with synthetic model outputs."""

import json
from unittest.mock import Mock

import pytest

from ..agent import audit as engine, llm_client as llm, prompts as p
from ..agent.proof import valid_evidence
from ..schemas import SectionAuditTrace
from ..tools.markdown_chunker import chunk_markdown


def checked_trace(state, key, row):
    trace = SectionAuditTrace.model_validate(state["trace"])
    if (trace.section_id != key or trace.chapter_title != row["heading"]
            or trace.paragraphs != chunk_markdown(row["section_text"])):
        raise ValueError("Unbound trace")
    return trace

DIV = '''```python
def quotient(t):
    assert -1 <= t <= 1
    if t > 1:
        return 0
    return t / (1 - t)
```'''
BRANCH = 'if t > 1:\n        return 0'
SPAN = 'return t / (1 - t)'
SLOPE = '二次函数的导数等于自变量。'
SERIES = r'$\sum_{i=0}^{\infty} (1/2)^i = 3$'


def target(span, pid='P01'):
    return p.Target(pid=pid, highlight_span=span, suspected_category='D', priority='HIGH',
                    route='DOMAIN_WELL_DEFINEDNESS', falsifiable_question='命题成立吗', suspicion_hypothesis='检验端点')


def plan(code, t=1):
    return p.Plan(code_or_query=code, tested_params={'t': t}, var_map='t 为原输入', rationale='取端点')


def check(t=1, lhs='int(t != 1)', bound=''):
    return plan(f"""t = {t}
result = dict(symbolic_equivalence=False, notes='按定义精确计算',
    checks=[dict(lhs={lhs}, rhs=1, relation='eq', case_params=dict(t=t), legal=True, nondegenerate=True{bound})])""", t)


def slope(lhs):
    return plan(f"""import sympy as sp
t = 2
f = t**2
g = sp.diff(f, t)
result = dict(symbolic_equivalence=False, checks=[dict(lhs={lhs}, rhs=float(g), relation='eq',
    case_params=dict(t=t), legal=True, nondegenerate=True)])""", 2)


def audit(verdict='ERROR', basis='DIRECT'):
    return p.Balanced(support='原式', challenge='复算', impact='结果', risk='REVIEW', provenance=None, object_check='NOT_APPLICABLE', verdict=verdict, var_map_check='PASS', basis=basis, reason='复算')


def sanity(finding='KEEP'):
    return p.Sanity(target_claim_quantity='定义要求', lhs_measured_quantity='实测', rhs_measured_quantity='定义要求',
                    rhs_definition_quote='SAME_TARGET_RECOMPUTATION', heterogeneous_metric_injected=False,
                    finding=finding, reason='复核前提')


def run(source, span, *responses, verify=False, preceding=''):
    row = dict(heading='示例', section_text=source, preceding_text=preceding)
    client = Mock()
    client.complete.side_effect = [p.Selection(claims=[target(span)]), *responses]
    state = {}
    trace = engine.audit_section(client, 'section_01', row, state, verify)
    state['trace'] = trace.model_dump()
    assert checked_trace(state, 'section_01', row) == trace
    assert set(state['patch_rechecks']) == {c.claim_id for c in trace.claims if c.final_verdict == 'ERROR'}
    assert len(trace.claims) == 1
    return trace.claims[0], state, [c.args for c in client.complete.call_args_list]


@pytest.mark.parametrize('span,bad,reason', [
    (SPAN, plan('result = 1 / 0'), 'DIVISION'), (BRANCH, check(), 'DOMAIN_GUARD')])
def test_reachable_division_and_branch(span, bad, reason):
    claim, state, calls = run(DIV, span, bad, bad, audit(), sanity())
    assert [c[3] for c in calls] == [p.Selection, p.Plan, p.Plan, p.Balanced, p.Sanity]
    assert valid_evidence(claim.model_dump(), state)
    proof = json.loads(claim.ledger_rounds[0].tool_output_summary)['result']
    assert proof['observed']['reason'] == 'DIVISION_BY_ZERO'
    assert state['events'][-1]['stages'] == [reason]
    assert state['patch_rechecks'] == {'C01': 'DEFERRED'}


@pytest.mark.parametrize('source,t,span', [
    (DIV, 2, SPAN), (DIV, 0, SPAN), (DIV.replace('t > 1', 't == 1'), 1, SPAN),
    ('普通公式', 1, '普通公式'), (DIV.replace('assert -1 <= t <= 1', ''), 1, SPAN)])
def test_raw_exception_is_not_a_witness(source, t, span):
    bad = plan('result = 1 / 0', t)
    claim, state, calls = run(source, span, bad, bad)
    assert claim.final_verdict == 'NEEDS_HUMAN' and not claim.ledger_rounds and len(calls) == 3
    assert state['events'][-2]['event'] == 'recovery_failed'


def test_domain_guard_does_not_relax_prose_or_explicit_assert():
    claim, _, _ = run('t > 1', 't > 1', check(), check())
    assert claim.final_verdict == 'NEEDS_HUMAN'
    claim, state, _ = run(DIV, SPAN, check(2, 't - 2'), audit())
    assert claim.final_verdict == 'NEEDS_HUMAN' and state['events'][-1]['event'] == 'domain_rejected'


def test_guard_ignores_another_function_and_local_branch_assertions():
    code = DIV.replace('def quotient(t):', 'def unrelated(x):\n    assert x != 0\n\ndef quotient(t):').replace(
        '        return 0', '        assert t < 0\n        return 0')
    claim, _, _ = run(code, SPAN, check(), audit(), sanity())
    assert claim.final_verdict == 'ERROR'


def test_gradient_rebuild_requires_cross_checked_mismatch():
    bad = slope('t')
    claim, state, _ = run(SLOPE, SLOPE, bad, bad, audit(), sanity())
    assert claim.final_verdict == 'ERROR' and valid_evidence(claim.model_dump(), state)
    assert state['events'][-1]['stages'] == ['EXECUTION']
    good = slope('2*t')
    claim, state, _ = run(SLOPE, SLOPE, good, good)
    assert claim.final_verdict == 'NEEDS_HUMAN'
    assert any(e.get('status') == 'VALUE_MATCH' for e in state['events'])


def test_error_bound_and_filter_can_recover_in_one_claim():
    bad = check()
    fixed = check(bound=', rhs_error_bound=0')
    claim, state, calls = run(SERIES, SERIES, bad, bad, fixed, audit(), llm.StructuredOutputError('invalid'), sanity())
    assert 'rhs_error_bound' in calls[3][2]['recovery_feedback']['action']
    assert calls[-2][2]['experiment'] == calls[-1][2]['experiment']
    assert state['events'][-1]['stages'] == ['EVIDENCE_CONTRACT', 'AUDITOR_FORMAT']
    assert claim.final_verdict == 'ERROR' and len(claim.ledger_rounds) == 1


def test_recovered_counterexample_must_respect_preceding_domain():
    series = SERIES.replace('(1/2)', 't')
    claim, state, calls = run(series, series, check(), check(), check(bound=', rhs_error_bound=0'),
                              preceding=r'$t \in (0,1)$')
    assert claim.final_verdict == 'NEEDS_HUMAN' and 'INVALID_INPUT' in claim.evidence_summary
    assert len(calls) == 4 and state['events'][-2]['event'] == 'recovery_failed'


@pytest.mark.parametrize('prefix,value,invalid', [
    (r'$\alpha \in (-1/2, 0.5]$', '-1/2', True), (r'$\alpha ∈ [-1/2, 0.5]$', 0.5, False),
    (r'$\alpha ∈ [-1/2, 0.5]$', -0.75, True), (r'$\alpha ∈ [0, 1)$', 1, True),
    (r'$\alpha ∈ [0, 1]$。$\alpha ∈ (1, 2]$', 1, True), (r'$x ∈ (0,1)$', 1, False),
    ('~~~python\n# alpha ∈ (0,1)\n~~~', 1, False), (r'例如 $\alpha ∈ (0,1)$。', 1, False)])
def test_literal_interval_scope(prefix, value, invalid):
    proof = dict(checks=[dict(case_params={'alpha': value, 'x': value})])
    if invalid:
        with pytest.raises(engine.InvalidInput):
            engine._check_intervals(prefix, target(r'$\alpha^2$'), proof)
    else:
        engine._check_intervals(prefix, target(r'$\alpha^2$'), proof)


@pytest.mark.parametrize('last', [sanity('INVALID_INPUT'), llm.StructuredOutputError('invalid again')])
def test_filter_does_not_override_rejection_or_loop(last):
    claim, state, calls = run('$4/2=3$', '$4/2=3$', audit(), llm.StructuredOutputError('schema'), last)
    assert claim.final_verdict == 'NEEDS_HUMAN' and len(calls) == 4
    assert state['events'][-1]['after'] == 'NEEDS_HUMAN'
    assert len(claim.ledger_rounds) == 1


def test_no_retry_for_substantive_finding_or_alignment_failure():
    bad = plan('result = 1 / 0')
    claim, state, calls = run(DIV, SPAN, bad, bad, audit(), sanity('SWAPPED_OBJECTIVE'))
    assert claim.final_verdict == 'NEEDS_HUMAN' and len(calls) == 5
    assert state['events'][-1]['stages'] == ['DIVISION']
    claim, _, calls = run(DIV, SPAN, bad, bad, audit(basis='AMBIGUOUS'))
    assert claim.final_verdict == 'NEEDS_HUMAN' and len(calls) == 4


def test_stale_error_does_not_override_later_evidence():
    claim, state, calls = run(DIV, SPAN, plan('result = 1 / 0'), check(), audit('NEEDS_HUMAN'))
    assert claim.final_verdict == 'NEEDS_HUMAN' and len(calls) == 4
    assert not any(e['event'] == 'recovery_start' for e in state['events'])


def test_prior_audit_round_survives_second_round_recovery():
    bad = plan('result = 1 / 0')
    claim, state, _ = run(DIV, SPAN, check(0), audit('RETRY', 'INSUFFICIENT'), bad, bad, audit(), sanity())
    assert claim.final_verdict == 'ERROR' and [r.round_id for r in claim.ledger_rounds] == [1, 2]
    assert [e['round_id'] for e in state['events'] if e['event'] == 'audit_decision'] == [1, 2]


def test_ordinary_verification_and_patches():
    claim, state, calls = run('$1+1=2$', '$1+1=2$')
    assert claim.final_verdict == 'VERIFIED' and len(calls) == 1
    revision = p.Revision(old_text='$4/2=3$', new_text='$4/2=2$', mode='CORRECTION')
    script = plan('''result=dict(symbolic_equivalence=False,checks=[dict(lhs=(2*x)/2,rhs=x,relation='eq',
        legal=True,nondegenerate=True,case_params=dict(step=x)) for x in (1,2,3)])''')
    claim, state, _ = run('$4/2=3$', '$4/2=3$', audit(), sanity(), revision, script, audit('VERIFIED'), verify=True)
    assert state['patch_rechecks'] == {'C01': 'VERIFIED'} and claim.patch.reverify_status == 'VERIFIED'
