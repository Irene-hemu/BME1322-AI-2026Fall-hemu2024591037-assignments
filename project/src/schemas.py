"""Frozen Pydantic v2 contracts. No agent or presentation implementation."""
from fractions import Fraction
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)


class ParagraphChunk(Contract):
    pid: str = Field(pattern=r"^P[0-9]{2,}$")
    text: str = Field(min_length=1)
    has_math: bool
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)

    @model_validator(mode="after")
    def validate_lines(self):
        if self.line_end < self.line_start:
            raise ValueError("line_end precedes line_start")
        return self


class SandboxResult(Contract):
    exit_code: int
    timed_out: bool
    var_map_block: str | None = None
    result_block: str | None = None
    plot_data: dict | None = None
    raw_stdout: str
    stderr: str
    duration_ms: float = Field(ge=0)


class ChartSpec(Contract):
    template: Literal["bar_comparison", "curve_deviation", "grid_counterexample"]
    title: str
    data: dict


class LedgerRound(Contract):
    round_id: int = Field(ge=1, le=3)
    action_type: Literal["PYTHON_SANDBOX", "CROSS_SECTION_SEARCH", "AUTHORITY_SEARCH"]
    tested_params: dict
    code_or_query: str
    var_map_check: Literal["PASS", "FAIL", "N/A"]
    tool_output_summary: str
    auditor_note: str
    experiment_summary: str = ""
    outcome_summary: str = ""


class PatchSuggestion(Contract):
    old_text: str
    new_text: str
    reverify_status: Literal["PENDING", "VERIFIED", "FAILED", "NEEDS_MANUAL_PATCH"] = "PENDING"


class BindingAmbiguity(Contract):
    round_id: int = Field(ge=1, le=3)
    check_index: int = Field(ge=0)
    identities: int = Field(ge=2)
    distinct_values: int = Field(ge=1)
    conflicting_outputs: bool


class ModelingAmbiguity(Contract):
    state: str = Field(min_length=1)
    reward: str
    discount: str
    continuation: str
    discount_pid: str
    reward_quote: str = Field(min_length=1)
    discount_quote: str = Field(min_length=1)
    reason: str = Field(min_length=1)

    @property
    def stated_return(self):
        return Fraction(self.reward) + Fraction(self.discount) * Fraction(self.continuation)

    @model_validator(mode="after")
    def validate_contrast(self):
        for literal in (self.reward, self.discount, self.continuation):
            if len(literal) > 40 or not re.fullmatch(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", literal):
                raise ValueError("Boundary inputs must be decimal literals")
        if not 0 < Fraction(self.discount) <= 1 or self.stated_return == Fraction(self.reward):
            raise ValueError("A boundary comparison needs a nonzero discounted continuation")
        return self


class ClaimAudit(Contract):
    claim_id: str
    pid: str = Field(pattern=r"^P[0-9]{2,}$")
    highlight_span: str = Field(min_length=1)
    claim_start: int | None = Field(default=None, ge=0)
    claim_end: int | None = Field(default=None, ge=0)
    answer_start: int | None = Field(default=None, ge=0)
    suspected_category: Literal["A", "B", "C", "D"]
    context_anchor_pid: str | None = None
    falsifiable_question: str
    ledger_rounds: list[LedgerRound] = Field(max_length=3)
    final_verdict: Literal["ERROR", "VERIFIED", "NEEDS_HUMAN"]
    evidence_summary: str
    plain_summary: str = Field(default="", max_length=45)
    short_label: str = Field(default="", max_length=12)
    chart_spec: ChartSpec | None = None
    patch: PatchSuggestion | None = None
    binding_ambiguity: BindingAmbiguity | None = None
    modeling_ambiguity: ModelingAmbiguity | None = None

    @model_validator(mode="after")
    def validate_round_order(self):
        ids = [item.round_id for item in self.ledger_rounds]
        if ids != list(range(1, len(ids) + 1)):
            raise ValueError("Ledger rounds must be ordered consecutively from 1")
        if self.modeling_ambiguity is not None:
            if self.final_verdict != "NEEDS_HUMAN" or self.patch or self.binding_ambiguity:
                raise ValueError("A conditional modeling comparison requires review without a patch")
        if self.binding_ambiguity is not None:
            finding = self.binding_ambiguity
            if self.final_verdict != "NEEDS_HUMAN" or self.patch is not None:
                raise ValueError("An unresolved binding requires human review without a patch")
            if finding.round_id not in ids or finding.distinct_values >= finding.identities:
                raise ValueError("Binding ambiguity needs a recorded round with different counts")
        return self


class ContextAnchor(Contract):
    chapter_file: str
    pid: str = Field(pattern=r"^CONTEXT_P[0-9]{2,}$")
    text: str = Field(min_length=1)
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    cited_by: list[str] = Field(default_factory=list)
    section_heading: str | None = None


class SectionAuditTrace(Contract):
    section_id: str
    chapter_title: str
    paragraphs: list[ParagraphChunk]
    claims: list[ClaimAudit]
    context_anchors: list[ContextAnchor] = Field(default_factory=list)
    manual_context_hits: list[ContextAnchor] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_exact_spans(self):
        paragraphs = {chunk.pid: chunk.text for chunk in self.paragraphs}
        if len(paragraphs) != len(self.paragraphs):
            raise ValueError("Duplicate paragraph pid")
        anchors = {item.pid for item in self.context_anchors}
        if len(anchors) != len(self.context_anchors):
            raise ValueError("Duplicate context anchor pid")
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(set(claim_ids)) != len(claim_ids):
            raise ValueError("Duplicate claim_id")
        for claim in self.claims:
            if claim.pid not in paragraphs:
                raise ValueError(f"Unknown claim pid: {claim.pid}")
            if claim.highlight_span not in paragraphs[claim.pid]:
                raise ValueError(f"highlight_span is not an exact substring of {claim.pid}")
            model = claim.modeling_ambiguity
            if model and (model.reward_quote not in paragraphs.get(claim.context_anchor_pid, "")
                          or model.discount_quote not in paragraphs.get(model.discount_pid, "")
                          or model.state not in model.reward_quote or model.state not in claim.highlight_span
                          or any(re.split("[=＝]", quote)[-1].strip() != literal for quote, literal in (
                              (model.reward_quote, model.reward), (model.discount_quote, model.discount),
                              (claim.highlight_span, model.continuation)))):
                raise ValueError("Modeling comparison needs original reward and discount assignments")
            if (claim.claim_start is None) != (claim.claim_end is None):
                raise ValueError("Claim offsets must be both present or both absent")
            if claim.claim_start is not None:
                if paragraphs[claim.pid][claim.claim_start:claim.claim_end] != claim.highlight_span:
                    raise ValueError("Claim offsets do not identify the exact highlight_span")
                if claim.answer_start is not None and not claim.claim_start <= claim.answer_start < claim.claim_end:
                    raise ValueError("Answer offset must lie inside the claim")
            elif claim.answer_start is not None:
                raise ValueError("Answer offset requires exact claim offsets")
            if claim.context_anchor_pid is not None and claim.context_anchor_pid not in paragraphs and claim.context_anchor_pid not in anchors:
                raise ValueError(f"Unknown context_anchor_pid: {claim.context_anchor_pid}")
        return self
