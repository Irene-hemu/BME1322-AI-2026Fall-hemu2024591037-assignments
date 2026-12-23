"""四层循证审校引擎按小节选题、实算、核验证据并按需复验补丁。"""
import ast
import json
import re

from .proof import (align_span, counterexample_inputs, _case_inputs,
    proof_checks, render_execution, self_comparison_error, validate_numeric_proof)
from .grounding import fixed_premise_error, patch_clause_error
from .llm_client import LLMClient, StructuredOutputError, canonical
from ..config import load_config
from contextlib import contextmanager
from .proof import valid_evidence
from ..schemas import LedgerRound, PatchSuggestion
from ..tools.markdown_chunker import chunk_markdown
from ..tools.bm25_indexer import BM25Indexer
from . import prompts as p
from .sandbox_ext import exact_plan, run_math_sandbox

@contextmanager
def _request_settings(client, **changes):
    """Validate temporary overrides and restore the original even on replay failure."""
    original = client.settings
    client.settings = type(original).model_validate({**original.model_dump(), **changes})
    try:
        yield
    finally:
        client.settings = original

class Client(LLMClient):
    def complete(self, node, system, payload, *args, **kwargs):
        """Use the configured role profile even on a truncated response."""
        cfg = self.settings
        if node == "baseline":
            with _request_settings(self, deepseek_thinking_nodes=[], deepseek_completion_tokens=cfg.baseline_completion_tokens):
                return super().complete(node, system, payload, *args, **kwargs)
        for retry in (False, True):
            thinking = node in cfg.deepseek_thinking_nodes
            limit = cfg.reasoning_completion_tokens if retry or thinking else cfg.max_completion_tokens
            with _request_settings(self,
                                   max_completion_tokens=limit, deepseek_completion_tokens=limit,
                                   deepseek_executor_tokens=limit):
                try:
                    return super().complete(node, system, payload, *args, max_attempts=1 if retry or node=="decomposer" or "sanity" in payload else cfg.json_retries, **kwargs)
                except StructuredOutputError as exc:
                    if retry or "truncated" not in str(exc):
                        raise
                    self.metrics[-1]["truncated"] = True

def proposals(texts):
    """跳过围栏和表头，保留行内代码与表格数据行。"""
    for pid, text in texts.items():
        if text.lstrip().startswith(("\x60\x60\x60", "~~~")):
            continue
        lines = text.splitlines()
        if len(lines) > 1 and "|" in lines[1] and re.fullmatch(r"[\s|:-]+", lines[1]):
            lines = lines[2:]
        for line in lines:
            for span in re.findall(r"\$\$?[^$\n]+?\$\$?|[^$。；\n]+", line):
                if exact_plan(span):
                    route, category = "RECOMPUTE", "A"
                elif re.search(r"\\begin\{cases\}|分母|定义域", span):
                    route, category = "DOMAIN_WELL_DEFINEDNESS", "D"
                elif re.search(r"所有|任意|一定|必然|保证|当且仅当|总是|\\sum|\\prod|\\lim|奇偶|不变量|可达性", span):
                    route, category = "SYMBOLIC_OR_COUNTEREXAMPLE", "B"
                elif re.search(r"定义为|集合|记为|索引|不重复|终止时|\\\{.+(?:\||\\mid)", span):
                    route, category = "TYPE_AND_CONSISTENCY", "C"
                else:
                    continue
                if text.count(span) == 1:
                    yield p.Target(pid=pid, highlight_span=span, suspected_category=category,
                                   priority="MEDIUM", suspicion_hypothesis=f"检查 {route} 中是否遗漏输入限制或计算步骤",
                                   route=route, falsifiable_question="依照原文前提和定义，这一陈述成立吗？")

def shortlist(candidates, limit, fast):
    """缓存常数实算，先审不成立的等式，再按风险和未覆盖段落择优。"""
    verified, pending, selected = [], [], []
    for t in candidates:
        key = t.pid, t.highlight_span
        if plan := exact_plan(t.highlight_span):
            try:
                record, proof = execute(plan, t)
                fast[key] = record, proof, True
                if proof_checks(proof)[1]:
                    verified.append(t)
                    continue
            except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError):
                pass  # 交给常规取证流程，记录错误并允许修复。
        pending.append(t)
    while pending and len(selected) < limit:
        seen = {t.pid for t in selected}
        best = min(pending, key=lambda t: ((t.pid,t.highlight_span) not in fast, t.priority!="HIGH", t.pid in seen))
        selected.append(best)
        pending.remove(best)
    return selected + verified

def select(client, context, events, fast=None):
    """逐条对齐，局部定位失败不丢弃其余候选。"""
    texts, limit = context["paragraphs"], load_config().model.max_claims_per_section
    try:
        picked = client.complete("decomposer", p.DECOMPOSER, dict(context, max_claims=2*limit), p.Selection).claims
        math_text = r"\$[^$]+\$|\\[\[(]|分段|递推|伪代码|算法步骤|步骤\s*\d|(?:\w|\))\s*[=←]|(?:for|while)\s+.+:"
        if not picked and any(re.search(math_text, text) for text in texts.values()):
            events.append(dict(event="empty_rescan"))
            retry = dict(context, max_claims=1, rescan=True)
            picked = client.complete("decomposer", p.DECOMPOSER+p.RESCAN, retry, p.Selection).claims[:1]
    except StructuredOutputError as exc:
        events.append(dict(event="invalid_decomposition", error=str(exc)))
        picked = []
    result = []
    for target in picked:
        try:
            text = texts[target.pid]
            span = align_span(text, target.highlight_span)
            if text.count(span) != 1 or any(c.pid == target.pid and c.highlight_span == span for c in result):
                raise ValueError
            anchor = target.context_anchor_pid if target.context_anchor_pid in texts else None
            result.append(target.model_copy(update=dict(highlight_span=span, context_anchor_pid=anchor)))
        except (KeyError, ValueError):
            events.append(dict(event="alignment_failure", pid=target.pid))
    # 仅补高风险结构，常规候选只在拆解失败时兜底。
    fallback = not result and any(e["event"] in {"invalid_decomposition","alignment_failure"} for e in events)
    for target in proposals(texts):
        span = target.highlight_span
        strong = re.search(r"\\(?:lim|sum|prod).*?(?:\\infty|∞).*?=|奇偶|不变量|可达性|\\\{.+(?:\||\\mid)", span)
        if len(result) >= 2*limit:
            break
        if not strong and (result or not fallback):
            continue
        if all(c.pid != target.pid or (strong and span not in c.highlight_span and c.highlight_span not in span)
               for c in result):
            result.append(target)
            events.append(dict(event="coverage_added", pid=target.pid))
    pool = result[:2*limit]
    events.append(dict(event="candidates", proposals=[t.model_dump() for t in pool]))
    return shortlist(pool, limit, fast if fast is not None else {})

def hardcoded_pair(script):
    """拦截直接把两个独立常量当作实测结果的比较行。"""
    tree = ast.parse(script)
    literals = {t.id for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                for t in n.targets if isinstance(t, ast.Name) and
                sum(isinstance(x,ast.Name) and x.id==t.id and isinstance(x.ctx,ast.Store) for x in ast.walk(tree))==1}
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            row = {k.value:v for k,v in zip(n.keys,n.values) if isinstance(k,ast.Constant)}
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id=="dict":
            row = {k.arg:k.value for k in n.keywords}
        else:
            continue
        if all(isinstance(v, ast.Constant) or isinstance(v, ast.Name) and v.id in literals
               for v in (row.get("lhs"),row.get("rhs"))):
            return "两侧均硬填常量，须从原始对象独立实算。"

def bind_condition(plan, inputs):
    """在沙箱内独立调用字面谓词，按原始参数名绑定，避免只声明函数却不执行。"""
    funcs = [n for n in ast.parse(plan.code_or_query).body
             if isinstance(n, ast.FunctionDef) and n.name == "patch_condition_holds"]
    if len(funcs)!=1:
        raise ValueError("DOMAIN 需唯一定义 patch_condition_holds")
    names = [a.arg for a in funcs[0].args.args]
    if not names or len(names)<min(2,len(inputs[0])) or any(not set(names)<=x.keys() for x in inputs):
        raise ValueError("谓词形参须对应原始独立输入字段，多变量须逐个列出")
    args = ",".join(f"probe_row['case_params'][{k!r}]" for k in names)
    extra = f"\nfor probe_row in result['checks']:\n    probe_row['allowed']=patch_condition_holds({args})"
    used = {n.id for n in ast.walk(funcs[0]) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return plan.model_copy(update=dict(code_or_query=plan.code_or_query+extra)), [k for k in names if k in used]

def execute(plan, target, *, patch=False):
    """运行代码、验证有限数值与固定前提，返回可写入账本的原始证据。"""
    script = render_execution(plan).code_or_query
    if patch and re.search(r"\b(?:permutations|bfs|dfs|deque|heappop)\b", script, re.I):
        raise ValueError("禁枚举与搜索，请直接复用原实例与单步验证")
    budget = load_config().sandbox_timeout_sec
    symbolic = re.search(r"\b(?:from|import)\s+sympy\b", script)
    out = run_math_sandbox(script, timeout_sec=budget * 0.4 if patch and not symbolic else budget)
    if out.exit_code:
        raise ValueError(out.stderr[-900:])
    proof = json.loads(out.result_block)
    if not isinstance(proof, dict):
        raise ValueError("result must be an object")
    for row in proof.get("checks") or []:
        p.Check.model_validate(row)
    validate_numeric_proof(proof, target=target.highlight_span)
    flagged = any(proof.get(k) is True for k in ("violation_expected","has_violation","counterexample")) or re.search(
        r"反例成立|构成反例|存在反例|最小反例|出现违例|已证伪|未定义|无定义|无上界|contradiction found",
        re.sub(r"(?:未发现|不存在|不构成|没有|无)(?:反例|违例|未定义|无定义)", "", str(proof.get("notes",""))), re.I)
    if not patch and flagged and proof.get("has_violation") is not True and not proof_checks(proof)[0]:
        raise ValueError("自述异常但没有合法违例。按原命题编码关系，保留实测值。若实际无违例请澄清 notes。")
    error = self_comparison_error(script) or hardcoded_pair(script)
    for check in proof["checks"]:
        params = check.get("case_params") or {}
        error = error or fixed_premise_error(target.highlight_span, params, script)
    if error:
        raise ValueError(error)
    output = dict(exit_code=0, timed_out=False, result=proof, var_map=out.var_map_block)
    return dict(code_or_query=script, tested_params=plan.tested_params, tool_output_summary=canonical(output)), proof

def experiment(client, payload, target, events, cid, number):
    """常数先走本地，其他脚本出错只允许一次修复。"""
    patch = "winning_code" in payload
    constant = None if patch else exact_plan(target.highlight_span)
    request = dict(payload)
    for attempt in (0, 1):
        plan = constant or client.complete("executor", p.RETEST if patch else p.EXECUTOR, request, p.Plan)
        try:
            body = plan.code_or_query
            if patch and payload["mode"]=="DOMAIN":
                plan, fields = bind_condition(plan, payload["original_inputs"])
                payload["condition_fields"] = fields
            record, proof = execute(plan, target, patch=patch)
            if patch and not covered(proof, payload):
                bad = next((r for r in proof["checks"] if not proof_checks({"checks":[r]})[1]
                            or r.get("allowed") is bool(r.get("excluded_by"))), None)
                detail = bad or [r["case_params"] for r in proof["checks"]]
                raise ValueError(f"重测全部原字典及两个同字段新输入。域补丁须含常规点、各单边退化点，谓词须与排除标记一致。失败行或覆盖输入 {detail}")
            return record, proof, bool(constant)
        except (ValueError, SyntaxError, TypeError, OverflowError, RecursionError) as exc:
            error = str(exc)[:900]
            events.append(dict(event="sandbox_error", claim_id=cid, round_id=number, micro_attempt=attempt,
                               code=plan.code_or_query, stderr=error, reverify="original_inputs" in payload))
            if attempt or "alignment" in payload or any(e.get("event")=="sandbox_error" and e["claim_id"]==cid and e["reverify"]==patch
                              and e["round_id"]<number for e in events):
                return None
            request.update(previous_code=body, error=error)
            constant = None

def inconsistent(proof, note):
    """只追查明确冲突，忽略否定、假设和无反例的表述。"""
    return proof.get("has_violation") is True or any(
        re.search(r"原(?:文|式|命题|结论)(?:确实|确有|存在|明显|是|有)?(?:错误|有误|不成立|错了)|反例成立|构成反例", part)
        and not re.search(r"未|没有|并非|不能|不构成|无法|若|假设|是否|并不|不足", part)
        for part in re.split(r"[，。；\n]", note))

def research(client, context, target, cid, events, *, recheck=False, initial=None):
    """复算与审计意见必须一致，未决才进入第二轮。"""
    payload = dict(context, target=target.model_dump())
    ledger, verdict, note = [], "NEEDS_HUMAN", "未获得有效证据"
    rounds = 1 if recheck else min(2, load_config().max_audit_rounds)
    for number in range(1, load_config().max_audit_rounds+1):
        try:
            item = initial or experiment(client, payload, target, events, cid, number)
            initial = None
            if not item:
                note = "沙箱修复后仍失败"
                break
            record, proof, constant = item
            contradiction, passed, _ = proof_checks(proof)
            if constant and passed:
                decision = p.Decision(verdict="VERIFIED", basis="DIRECT", var_map_check="PASS",
                                      object_check="NOT_APPLICABLE", reason="逐项按精确有理数复算，等式成立。")
            else:
                review = dict(payload, experiment=record)
                decision = client.complete("auditor", p.PATCH_AUDIT if recheck else p.AUDITOR, review, p.Decision)
        except StructuredOutputError as exc:
            note = str(exc)
            events.append(dict(event="structured_output_failure", claim_id=cid, error=note, reverify=recheck))
            break
        note = decision.reason
        mapping = "FAIL" if decision.object_check == "UNSUPPORTED" else decision.var_map_check
        faithful = mapping == "PASS" and decision.basis == "DIRECT"
        ledger.append(LedgerRound(round_id=number, action_type="PYTHON_SANDBOX", **record,
                                  var_map_check=mapping, auditor_note=note))
        supported = valid_evidence(dict(claim_id=cid, ledger_rounds=[ledger[-1].model_dump()]), dict(events=[]))
        if faithful and supported and decision.verdict == "ERROR":
            verdict = "ERROR"
        elif faithful and passed and decision.verdict == "VERIFIED":
            verdict = "VERIFIED"
        events.append(dict(event="audit_decision", claim_id=cid, round_id=number, reverify=recheck,
                           model_decision=decision.verdict, gated_decision=verdict, basis=decision.basis, object_check=decision.object_check))
        conflict = decision.verdict=="VERIFIED" and faithful and inconsistent(proof,note)
        if recheck or "alignment" in payload:
            if conflict:
                verdict = "NEEDS_HUMAN"
            break
        if conflict or (decision.verdict=="ERROR" and mapping=="PASS" and not supported and not constant):
            verdict = "NEEDS_HUMAN"
            if conflict:
                note = "评注或违例标志与通过结论冲突，核对原命题并重新对齐 checks。" + note
            events.append(dict(event="proof_alignment", claim_id=cid, round_id=number))
            payload.update(previous=record, alignment=note)
            continue
        if number >= rounds:
            break
        if decision.verdict != "RETRY" or (faithful and (contradiction or passed and proof["symbolic_equivalence"])):
            break
        payload.update(previous=record, feedback=note)
    return dict(final_verdict=verdict, evidence_summary=note, ledger_rounds=ledger)

def post_error_filter(client, context, claim, events):
    """发现结束后单独核查前提，原始审计和证据完整保留。"""
    payload = dict(context, sanity=True, highlight_span=claim.highlight_span, evidence_summary=claim.evidence_summary,
                   experiment=claim.ledger_rounds[-1].model_dump())
    try:
        check = client.complete("auditor", p.FILTER, payload, p.Sanity)
        finding, reason = check.finding, check.reason
        events.append(dict(event="metric_provenance", claim_id=claim.claim_id, **check.model_dump()))
        def normalize(text):
            return "".join(text.split()).replace("$","")
        quote = normalize(check.rhs_definition_quote)
        sources = [*context["paragraphs"].values(), context["preceding"]]
        # 定义式和右侧说明中的直接引语都须有出处，不能只引用相关公式。
        citations = re.findall(r'“([^”]+)”|「([^」]+)」|"([^"]+)"', check.rhs_measured_quantity)
        required = [normalize("".join(parts)) for parts in citations]
        if check.rhs_definition_quote!="SAME_TARGET_RECOMPUTATION":
            required.append(quote)
        if check.heterogeneous_metric_injected or any(not q or q=="MISSING" or not any(
                q in normalize(text) for text in sources) for q in required):
            finding, reason = "SWAPPED_OBJECTIVE", "异质度量或定义引文无法定位。" + reason
    except StructuredOutputError as exc:
        finding, reason = "UNRESOLVED", str(exc)
    events.append(dict(event="post_error_filter", claim_id=claim.claim_id, finding=finding, reason=reason))
    if finding == "KEEP":
        return claim
    return claim.model_copy(update=dict(final_verdict="NEEDS_HUMAN", evidence_summary=reason))

def covered(proof, payload):
    """按原输入字段投影去重，新增观测量不计入覆盖数。"""
    def key(params):
        return canonical(_case_inputs(params))
    required = {key(x) for x in payload["original_inputs"]}
    fields = sorted({frozenset(x) for x in payload["original_inputs"]}, key=len, reverse=True)
    seen, excluded, fresh = set(), set(), []
    domain = payload["mode"]=="DOMAIN"
    for row in proof["checks"]:
        params = row["case_params"]
        matches = [{k:params[k] for k in keys} for keys in fields if keys <= params.keys()]
        if row["relation"]!="eq" or not matches:
            return False
        params = next((x for x in matches if key(x) in required), matches[0])
        if domain and not payload["condition_fields"]:
            return False
        if domain and row.get("allowed") is not (not bool(row.get("excluded_by"))):
            return False
        if row.get("excluded_by"):
            if payload["mode"]!="DOMAIN" or row["nondegenerate"] or key(params) not in required or str(row["rhs"])!="0":
                return False
            excluded.add(key(params))
        elif not row["nondegenerate"] or payload["mode"]=="DOMAIN" and key(params) in required:
            return False
        if key(params) not in required:
            fresh.append(params)
        seen.add(key(params))
    if domain:
        names = set(payload["condition_fields"])
        if any(not names <= y.keys() for y in fresh):
            return False
        for x in payload["original_inputs"]:
            unchanged = [{k for k in names if key({k:x[k]})==key({k:y[k]})} for y in fresh]
            if set() not in unchanged or len(names)>1 and any({k} not in unchanged for k in names):
                return False
    return (proof_checks(proof)[1] and required <= seen and len(seen-required)>=2
            and (payload["mode"]!="DOMAIN" or excluded==required))

def reverify(client, context, target, claim, events):
    """只在内存替换唯一原句，重验原错点及新增输入。"""
    old, pid = target.highlight_span, target.pid
    text = context["paragraphs"][pid]
    if patch_clause_error(text, old, ""):
        start = text.index(old)
        left = max(text.rfind(m,0,start) for m in "。！？\n")+1
        ends = [text.find(m,start+len(old)) for m in "。！？\n"]
        old = text[left:min([n for n in ends if n>=0]+[len(text)])]
    original = claim.ledger_rounds[-1].model_dump()
    proof = json.loads(original["tool_output_summary"])["result"]
    def validate(revision):
        """校验原文位置及实质改动，错误信息交给客户端重试。"""
        new = revision.new_text
        if revision.old_text!=old or text.count(old)!=1 or not new.strip() or new.strip()==old.strip():
            raise ValueError("old_text 必须逐字复制 old，new_text 必须修改原错误，不得照抄或留空")
        if patch_clause_error(text,old,new) or any(old.count(f)>1 and f in new for f in re.findall(r"\$[^$]+\$",old)):
            raise ValueError("同一句内重复出现的错误公式需全部改写")
        return revision
    request = dict(context, old=old, reason=claim.evidence_summary)
    code = re.split(r"""(?m)^print\(['"]=== VAR_MAP ===['"]\)""", original["code_or_query"])[0].strip()
    if "json." not in code:
        code = code.removeprefix("import json\n")
    patch = None
    for attempt in (0, 1):
        try:
            revision = client.complete("auditor", p.PATCH, request, p.Revision, validator=validate)
        except StructuredOutputError as exc:
            events.append(dict(event="patch_recheck_failure", claim_id=claim.claim_id, error=str(exc)))
            break
        new = revision.new_text
        updated = dict(context, paragraphs={**context["paragraphs"], pid:text.replace(old,new)},
                       original_inputs=counterexample_inputs(proof), winning_code=code, mode=revision.mode)
        revised = target.model_copy(update=dict(highlight_span=new, suspicion_hypothesis="重验原反例", falsifiable_question="复验改写后的命题。"))
        result = research(client, updated, revised, claim.claim_id, events, recheck=True)
        feedback = events[-1].get("stderr", result["evidence_summary"])
        ok = result["final_verdict"]=="VERIFIED"
        patch = PatchSuggestion(old_text=old, new_text=new, reverify_status="VERIFIED" if ok else "FAILED")
        events.append(dict(event="patch_result", claim_id=claim.claim_id, attempt=attempt, patch=patch.model_dump(),
                           feedback=feedback, ledger=[r.model_dump() for r in result["ledger_rounds"]]))
        if ok or attempt:
            break
        request.update(failed_patch=new, feedback=feedback)
    return patch
