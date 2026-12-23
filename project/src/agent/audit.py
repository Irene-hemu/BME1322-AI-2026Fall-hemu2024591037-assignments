"""One section in, one trace out. Recover only a terminal, attributable failure."""

import ast
import json
import re

from .grounding import _fraction, _LITERAL, filter_illustrations
from .llm_client import StructuredOutputError
from ..config import load_config
from . import recovery
from .sandbox_ext import box
from ..schemas import ClaimAudit, SectionAuditTrace, ContextAnchor
from . import engine, prompts as p
from . import evidence
from .guards import InvalidInput, NoDivision, UnsupportedDomain, _value, python_blocks


class ClaimClient:
    """Keep the actual plan and last filter failure local to one claim, including on replay."""

    def __init__(self, client):
        self.client = client
        self.plan = None
        self.issues = None

    def complete(self, node, system, payload, schema, **kwargs):
        try:
            result = self.client.complete(node, system, payload, schema, **kwargs)
        except StructuredOutputError:
            if schema is p.Sanity:
                self.issues = self._filter_issues()
            raise
        if schema is p.Plan:
            self.plan = result
        return result

    def _filter_issues(self):
        base = getattr(self.client, 'base', self.client)
        cache = getattr(base, 'cache', None)
        metrics = getattr(base, 'metrics', None)
        if cache is None or not isinstance(metrics, list) or not metrics or metrics[-1].get('node') != 'auditor':
            return ['结构化返回无效，请逐项核对复筛字段。']
        entry = dict(node='auditor', failure=True, metrics=metrics[-1:])
        return recovery.schema_issues([entry], cache)


_INTERVAL = re.compile(
    r'(?<![\\\w])\\?([A-Za-z][A-Za-z_0-9]*|[α-ωΑ-Ω])\s*(?:\\in\b|∈)\s*'
    rf'([\[(])\s*({_LITERAL.pattern})\s*[,，]\s*({_LITERAL.pattern})\s*([\])])')


def _check_intervals(prefix, target, proof):
    """Check literal scalar domains even when retrieval missed the declaration."""
    prose = re.sub(r'(?ms)^\s*(```|~~~).*?^\s*\1[^\n]*', '', prefix)
    bounds = {}
    for match in _INTERVAL.finditer(filter_illustrations(prose)):
        name, left, low, high, right = match.groups()
        if not re.search(rf'(?<!\w)\\?{re.escape(name)}(?!\w)', target.highlight_span):
            continue
        lo, hi = _fraction(low), _fraction(high)
        if lo is not None and hi is not None:
            bounds.setdefault(name, {})[left, lo, hi, right] = match[0]
    for check in proof['checks']:
        for name, domains in bounds.items():
            raw = check['case_params'].get(name)
            value = _fraction(raw)
            if value is None:
                continue
            for (left, lo, hi, right), declaration in domains.items():
                if value < lo or value > hi or value == lo and left == '(' or value == hi and right == ')':
                    if len(domains) > 1:
                        raise InvalidInput(f'前文有多处不同的 {name} 取值范围，需确认适用条件')
                    raise InvalidInput(f'反例 {name}={raw} 超出原文范围 {declaration}')


def _check_inputs(source, target, proof, prefix):
    _check_intervals(prefix, target, proof)
    blocks = [b for b in python_blocks(source) if target.highlight_span in b]
    if not blocks or 'assert' not in blocks[0]:
        return
    # A different function's preconditions or an assert inside an if are not global bounds.
    code = blocks[0]
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise InvalidInput('Cannot verify source assertions') from exc
    scope = next((fn for fn in tree.body if isinstance(fn, ast.FunctionDef)
                  and target.highlight_span.strip() in ast.get_source_segment(code, fn)), tree)
    assertions = [s.test for s in scope.body if isinstance(s, ast.Assert)]
    for row in proof['checks']:
        params = dict(row['case_params'])
        for name, value in params.items():
            if isinstance(value, str) and (number := _fraction(value)) is not None:
                params[name] = number
        try:
            allowed = all(_value(test, params) for test in assertions)
        except (ValueError, TypeError, ArithmeticError, RecursionError) as exc:
            raise InvalidInput('Cannot verify source assertions on the recorded inputs') from exc
        if not allowed:
            raise InvalidInput('Test input violates an explicit source assert')


def _rebuild(client, local, target, kind, feedback, events, cid):
    source = local['paragraphs'][target.pid]
    if kind == 'DOMAIN_GUARD' and (not any(target.highlight_span in b for b in python_blocks(source))
                                   or evidence.execution_target(target).highlight_span == target.highlight_span):
        raise UnsupportedDomain('Cannot relax a bound outside an anchored Python branch')
    if kind != 'EVIDENCE_CONTRACT':
        probe = evidence.gradient_evidence if kind == 'EXECUTION' else evidence.division_evidence
        try:
            record, proof = probe(client.plan, target, source)
        except (evidence.UnsupportedScript, NoDivision) as exc:
            if kind == 'DIVISION':
                raise
            events.append(dict(event='local_probe_unresolved', claim_id=cid, reason=str(exc)))
        else:
            status = recovery.evidence_status(proof)
            events.append(dict(event='local_probe', claim_id=cid, method=proof['verification_kind'], status=status))
            if status not in {'UNDEFINED', 'VALUE_MISMATCH'}:
                raise UnsupportedDomain('A single matching sample cannot establish a formula')
            return record, proof
    record, proof = recovery.repair(client, local, target, kind, feedback)
    if not engine.proof_checks(proof)[0] and not proof['symbolic_equivalence']:
        raise UnsupportedDomain('Repaired samples alone cannot establish a formula')
    return record, proof


def _recover(client, local, target, cid, events, result, prefix):
    failure = events[-1]
    if (failure['event'] != 'sandbox_error' or failure['claim_id'] != cid or failure['reverify']
            or client.plan is None or failure['code'] != client.plan.code_or_query):
        return result
    error = failure['stderr']
    try:
        kind, action = recovery.executor_feedback(error)
    except ValueError:
        return dict(result, evidence_summary='沙箱重试失败。' + error)
    cfg = load_config()
    previous = result['ledger_rounds']
    if len(previous) >= cfg.max_audit_rounds or failure['micro_attempt'] >= cfg.model.code_error_retries:
        return result
    events.append(dict(event='recovery_start', claim_id=cid, reason=kind))
    feedback = dict(error=error, previous_code=failure['code'], action=action)
    try:
        record, proof = _rebuild(client, local, target, kind, feedback, events, cid)
        _check_inputs(local['paragraphs'][target.pid], target, proof, prefix)
    except (StructuredOutputError, ValueError, SyntaxError, ArithmeticError, TypeError, RecursionError) as exc:
        status = recovery.failure_status(exc)
        events.append(dict(event='recovery_failed', claim_id=cid, status=status, reason=str(exc)[:900]))
        return dict(result, evidence_summary=f'{status} {str(exc)[:900]}')
    # Re-use the same evidence gate. Never substitute another experiment for this witness.
    audit_events = []
    updated = engine.research(recovery.AuditOnly(client), local, target, cid, audit_events,
                          initial=(record, proof, False))
    for event in audit_events:
        if 'round_id' in event:
            event['round_id'] += len(previous)
    events.extend(audit_events)
    updated['ledger_rounds'] = previous + [r.model_copy(update={'round_id': len(previous) + r.round_id})
                                           for r in updated['ledger_rounds']]
    return updated


def _filter(client, context, claim, events):
    checked = engine.post_error_filter(client, context, claim, events)
    if events[-1].get('finding') != 'UNRESOLVED' or not client.issues:
        return checked
    feedback = dict(issues=client.issues)
    events.append(dict(event='recovery_start', claim_id=claim.claim_id, reason='AUDITOR_FORMAT', **feedback))
    return engine.post_error_filter(recovery.FilterRetry(client, feedback), context, claim, events)


class BalancedClient(ClaimClient):
    last = None

    def complete(self, node, system, payload, schema, **kwargs):
        if system != p.AUDITOR:
            return super().complete(node, system, payload, schema, **kwargs)
        answer = super().complete(node, system, payload, p.Balanced, **kwargs)
        proof = json.loads(payload["experiment"]["tool_output_summary"])["result"]
        conflict = (answer.verdict == "VERIFIED" and engine.proof_checks(proof)[0]
                    or answer.verdict == "ERROR" and not engine.proof_checks(proof)[0])
        if conflict:
            retry = dict(payload, previous_review=answer.model_dump(),
                         discrepancy="判定和程序比较结果不一致。核对原句、比较方向与精度，独立重新裁决。")
            answer = super().complete(node, system, retry, p.Balanced, **kwargs)
        self.last = answer
        self.route = payload["target"]["route"]
        self.conflict = conflict
        return answer


def simple(client):
    answer = client.last
    return bool(answer and not client.conflict and answer.risk == "SIMPLE"
                and client.route in {"RECOMPUTE", "DOMAIN_WELL_DEFINEDNESS"}
                and answer.object_check == "NOT_APPLICABLE"
                and answer.provenance and answer.provenance.finding == "KEEP"
                and not answer.provenance.heterogeneous_metric_injected
                and answer.provenance.rhs_definition_quote == "SAME_TARGET_RECOMPUTATION")


def conditional(client, context, claim, events):
    direct = simple(client)
    events.append(dict(event="review_mode", claim_id=claim.claim_id,
                       mode="combined" if direct else "second"))
    if not direct:
        return _filter(client, context, claim, events)

    class SameCall:
        def complete(self, *args):
            return client.last.provenance

    return engine.post_error_filter(SameCall(), context, claim, events)


def signature(code):
    try:
        return ast.dump(ast.parse(code))
    except SyntaxError:
        return code.strip()


def recover(client, local, target, cid, events, result, prefix):
    last = events[-1]
    prior = _recover(client, local, target, cid, events, result, prefix)
    if (events[-1] is not last or last['event'] != 'sandbox_error'
            or last['claim_id'] != cid or last['reverify'] or client.plan is None
            or last['code'] != client.plan.code_or_query):
        return prior
    cfg = load_config()
    previous = prior['ledger_rounds']
    if len(previous) >= cfg.max_audit_rounds:
        return prior
    failures = [dict(code=e['code'], error=e['stderr']) for e in events
                if e['event']=='sandbox_error' and e['claim_id']==cid and not e['reverify']]
    request = dict(local, target=target.model_dump(), failures=failures,
                   allowed={k: sorted(v) for k,v in box._EXPORTS.items()},
                   tested_params=client.plan.tested_params)
    diagnose = cfg.model.debug_strategy == '审计器诊断后修复'
    events.append(dict(event='recovery_start', claim_id=cid, reason='DEBUG_REVIEW' if diagnose else 'EXECUTOR_DEBUG'))
    try:
        if diagnose:
            request['diagnosis'] = client.complete('auditor', p.DEBUG, request, p.Advice).model_dump()
        for step in range(cfg.model.code_error_retries):
            prompt = dict(request,
                          strategy='改用另一等价算法' if step else '修复原计算')
            plan = client.complete('executor', p.FIX if diagnose else p.SELF_FIX, prompt, p.Plan)
            try:
                if any(signature(f['code']) == signature(plan.code_or_query) for f in failures):
                    raise ValueError('重复失败脚本，请改用独立等价算法')
                record, proof = engine.execute(plan, target)
                _check_inputs(local['paragraphs'][target.pid], target, proof, prefix)
            except (ValueError, SyntaxError, ArithmeticError, TypeError, RecursionError) as exc:
                failures.append(dict(code=plan.code_or_query, error=str(exc)[:900]))
                events.append(dict(event='debug_failed', claim_id=cid, attempt=step+1, **failures[-1]))
                continue
            events.append(dict(event='debug_valid', claim_id=cid, attempt=step+1))
            extra = []
            updated = engine.research(recovery.AuditOnly(client), local, target, cid,
                                        extra, initial=(record, proof, False))
            for event in extra:
                if 'round_id' in event:
                    event['round_id'] += len(previous)
            events.extend(extra)
            updated['ledger_rounds'] = previous + [
                row.model_copy(update={'round_id':len(previous)+row.round_id})
                for row in updated['ledger_rounds']]
            return updated
        return dict(prior, evidence_summary='调试后仍失败。'+failures[-1]['error'])
    except StructuredOutputError as exc:
        events.append(dict(event='debug_format_error', claim_id=cid, error=str(exc)[:900]))
        return prior


def _audit(client, local, texts, target, cid, events, initial, preceding):
    session = BalancedClient(client)
    start = len(events)
    pos = texts[target.pid].index(target.highlight_span)
    earlier = list(texts.values())[:list(texts).index(target.pid)]
    prefix = '\n'.join([preceding, *earlier, texts[target.pid][:pos + len(target.highlight_span)]])
    result = engine.research(session, local, target, cid, events, initial=initial)
    if result['final_verdict'] == 'NEEDS_HUMAN':
        result = recover(session, local, target, cid, events, result, prefix)
    elif result['ledger_rounds']:
        proof = json.loads(result['ledger_rounds'][-1].tool_output_summary)['result']
        try:
            _check_inputs(texts[target.pid], target, proof, prefix)
        except InvalidInput as exc:
            events.append(dict(event='domain_rejected', claim_id=cid, reason=str(exc)))
            result.update(final_verdict='NEEDS_HUMAN', evidence_summary=str(exc))
    claim = ClaimAudit(claim_id=cid, claim_start=pos, claim_end=pos+len(target.highlight_span),
                       **target.model_dump(exclude={'route', 'priority', 'suspicion_hypothesis'}), **result)
    if claim.final_verdict == 'ERROR':
        claim = conditional(session, dict(local, paragraphs=texts), claim, events)
    stages = [e['reason'] for e in events[start:] if e['event'] == 'recovery_start']
    if stages:
        events.append(dict(event='recovery_result', claim_id=cid, stages=stages,
                           before='NEEDS_HUMAN', after=claim.final_verdict))
    return claim


def audit_section(client, key, row, state, verify_patches=False):
    """Run automatically from anonymous Markdown. No old trace, label or claim ID is required."""
    paragraphs = engine.chunk_markdown(row['section_text'])
    texts = {x.pid: x.text for x in paragraphs}
    context = dict(paragraphs=texts, preceding='')
    anchors = []
    if row['preceding_text'].strip():
        index = engine.BM25Indexer.from_markdown({'source.md': row['preceding_text']})
        hits = index.search(row['heading']+' '+row['section_text'])
        anchors = [ContextAnchor(pid='CONTEXT_' + h.pid, text=h.text, chapter_file=h.chapter_file,
                                 line_start=h.line_start, line_end=h.line_end) for h in hits]
        context['preceding'] = '\n'.join(h.text for h in sorted(hits, key=lambda h: h.line_start))[
            :load_config().model.context_max_chars]
    claims, events, patches, fast = [], [], {}, {}
    state.update(events=events, patch_rechecks=patches)
    for i, target in enumerate(engine.select(client, context, events, fast), 1):
        cid = f'C{i:02}'
        events.append(dict(event='selection', claim_id=cid, route=target.route))
        local = recovery.local_context(row, texts, target)
        initial = fast.get((target.pid, target.highlight_span))
        claim = _audit(client, local, texts, target, cid, events, initial, row['preceding_text'])
        if claim.final_verdict == 'ERROR':
            patches[cid] = 'DEFERRED'
            if verify_patches:
                patch = engine.reverify(client, local, target, claim, events)
                patches[cid] = patch.reverify_status if patch else 'NEEDS_MANUAL_PATCH'
                claim = claim.model_copy(update={'patch': patch})
        claims.append(claim)
    return SectionAuditTrace(section_id=key, chapter_title=row['heading'], paragraphs=paragraphs, claims=claims, context_anchors=anchors)
