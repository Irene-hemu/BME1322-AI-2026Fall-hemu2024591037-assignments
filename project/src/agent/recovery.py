import re
from pydantic import ValidationError

from .llm_client import StructuredOutputError, parse_json_object
from ..config import load_config
from . import engine, prompts, evidence
from .guards import InvalidInput, UnsupportedDomain, explicit_domain_error, python_blocks


def executor_feedback(error):
    """Turn known failure signatures into repair instructions, without a gold answer."""
    if "justified rhs_error_bound" in error:
        return ("EVIDENCE_CONTRACT", "每条比较都需显式填写 rhs_error_bound。用独立方法求参考值，"
                "精确推导填 0 并说明推导，近似计算须证明误差上界。lhs 填原式声称值。")
    if "First variable cannot be a number" in error:
        return ("EXECUTION", "用独立符号建立待求导表达式，先对符号求导，再代入具体输入。"
                "检查 diff 的变量仍是符号，比较双方分别在相同输入求得的值。")
    if re.search(r"(?m)^ZeroDivisionError:", error):
        return ("DIVISION", "只核验原文在合法输入下实际执行的分母。验证脚本异常不能作为原文证据。")
    if error.startswith("Source domain bound"):
        return ("DOMAIN_GUARD", None)
    raise ValueError("Unclassified executor failure")


def schema_issues(records, cache):
    """Diagnose a single cached failure without echoing its invalid output."""
    failures = [m for j in records if j["node"] == "auditor" and "failure" in j for m in j["metrics"]]
    if len(failures) != 1:
        return ["结构化返回无效，无法唯一定位原始响应。"]
    m = failures[0]
    row = cache.rows.get((m["model"], m["prompt_hash"]))
    if row is None:
        return ["结构化返回无效，响应缓存缺失。"]
    try:
        content = row["response"]["choices"][0]["message"]["content"]
        prompts.Sanity.model_validate(parse_json_object(content))
    except ValidationError as exc:
        return [dict(field=".".join(str(k) for k in e["loc"]), kind=e["type"])
                for e in exc.errors(include_input=False)]
    except (KeyError, IndexError, SyntaxError, TypeError, ValueError) as exc:
        return ["JSON 解析失败 " + type(exc).__name__]
    return ["原记录为结构化失败，未能重现具体字段错误。"]


def local_context(row, paragraphs, target):
    keys = list(paragraphs)
    pos = keys.index(target.pid)
    nearby = set(keys[max(0, pos - 1):pos + 2]) | {target.context_anchor_pid}
    hits = []
    if row["preceding_text"].strip():
        index = engine.BM25Indexer.from_markdown({"source.md": row["preceding_text"]})
        hits = index.search(target.highlight_span + " " + target.falsifiable_question, top_k=3)
    return dict(paragraphs={k: v for k, v in paragraphs.items() if k in nearby},
                preceding="\n".join(h.text for h in hits)[:load_config().model.context_max_chars])


class FilterRetry:
    def __init__(self, client, feedback):
        self.client, self.feedback = client, feedback

    def complete(self, node, system, payload, schema):
        return self.client.complete(node, system + "\n按 recovery_feedback 修复结构，仍需独立复核证据。",
                                    dict(payload, recovery_feedback=self.feedback), schema)


class AuditOnly:
    def __init__(self, client):
        self.client = client

    def complete(self, node, system, payload, schema):
        if node != "auditor":
            raise StructuredOutputError("Recovery stage ended without sufficient audited evidence")
        return self.client.complete(node, system, payload, schema)


def evidence_status(proof):
    contradiction, passed, _ = engine.proof_checks(proof)
    if contradiction:
        return 'UNDEFINED' if proof.get('verification_kind') == 'UNDEFINED_ON_VALID_INPUT' else 'VALUE_MISMATCH'
    return 'VALUE_MATCH' if passed else 'INCONCLUSIVE'


def failure_status(exc):
    if isinstance(exc, InvalidInput):
        return 'INVALID_INPUT'
    return 'INCONCLUSIVE' if isinstance(exc, UnsupportedDomain) else 'EXECUTION_FAILED'


def repair(client, context, target, kind, feedback):
    source = context['paragraphs'][target.pid]
    domain = kind == 'DOMAIN_GUARD' and any(target.highlight_span in b for b in python_blocks(source))
    instruction = ('核对输入域和可达性，if/elif/else 仅表达分支，显式 assert 约束输入。' if domain
                   else '只修复 recovery_feedback 指出的验证失败。保留原命题及原输入名称。')
    plan = client.complete('executor', prompts.EXECUTOR + '\n' + instruction,
                           dict(context, target=target.model_dump(), recovery_feedback=feedback), prompts.Plan)
    record, proof = engine.execute(plan, evidence.execution_target(target) if domain else target)
    if domain:
        for check in proof['checks']:
            if error := explicit_domain_error(source, check['case_params']):
                raise InvalidInput(error)
    return record, proof
