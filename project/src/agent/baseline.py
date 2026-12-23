"""One model response, no tools/context/ledger: Single-LLM."""

from ..config import load_config
from ..schemas import ClaimAudit, SectionAuditTrace
from ..tools.markdown_chunker import chunk_markdown
from .proof import align_span
from .contracts import DecomposedClaim, NodeContract
from .llm_client import StructuredOutputError
from typing import Literal


class BaselineClaim(DecomposedClaim):
    final_verdict: Literal["ERROR", "VERIFIED", "NEEDS_HUMAN"]
    evidence_summary: str


class BaselineOutput(NodeContract):
    claims: list[BaselineClaim]


BASELINE_PROMPT = """你只进行一次无工具教材审读。只返回符合给定 schema 的 JSON。
只核查数学公式、定理前提、推导符号、定义口径与数值算例，分类 A/B/C/D。
优先核查影响结论的命题，最多{max_claims}条，不必填满。每条用一两句概括证据。
不调用工具、不检索、不看历史修订、不假装执行代码。根据本次给出的正文独立判断，
能确定硬错标 ERROR，确认正确标 VERIFIED，证据不足标 NEEDS_HUMAN。
highlight_span 必须是对应 pid 原文的精确连续子串。正常舍入、修辞和合理教学简化不报错。
只能输出 schema.properties 对应字段，不要复制 type/title/properties 元字段。
"""


def run_baseline(sample, client):
    paragraphs = chunk_markdown(sample.section_text)
    mapping = {p.pid: p for p in paragraphs}
    def validate(output):
        updated = []
        skipped = []
        for claim in output.claims:
            if claim.pid not in mapping:
                skipped.append({"pid": claim.pid, "reason": "unknown_pid"})
                continue
            try:
                span = align_span(mapping[claim.pid].text, claim.highlight_span)
            except ValueError:
                skipped.append({"pid": claim.pid, "reason": "span_alignment_failed"})
                continue
            anchor = claim.context_anchor_pid if claim.context_anchor_pid in mapping else None
            updated.append(claim.model_copy(update={"highlight_span": span, "context_anchor_pid": anchor}))
        if skipped and getattr(client, "metrics", None):
            client.metrics[-1]["baseline_span_failures"] = skipped
            if not updated:
                client.metrics[-1]["baseline_abstention_reason"] = "SPAN_ALIGNMENT_FAILURE: no valid claim spans"
        return output.model_copy(update={"claims": updated})
    try:
        prompt = BASELINE_PROMPT.format(max_claims=load_config().model.max_claims_per_section)
        output = client.complete("baseline", prompt,
                                 {"paragraphs": [p.model_dump() for p in paragraphs]}, BaselineOutput, validator=validate)
    except StructuredOutputError:
        # A single-response baseline cannot spend a second call repairing JSON.
        # Preserve explicit system abstention instead of inventing a model verdict.
        if getattr(client, "metrics", None):
            client.metrics[-1]["baseline_abstention_reason"] = "STRUCTURED_OUTPUT_FAILURE: single response invalid or truncated"
        return SectionAuditTrace(section_id=sample.sample_id, chapter_title=sample.heading,
                                 paragraphs=paragraphs, claims=[])
    claims = [ClaimAudit(claim_id=f"B{i:02d}", **claim.model_dump(), ledger_rounds=[])
              for i, claim in enumerate(output.claims, 1)]
    return SectionAuditTrace(section_id=sample.sample_id, chapter_title=sample.heading, paragraphs=paragraphs, claims=claims)
