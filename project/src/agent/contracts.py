from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class NodeContract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class DecomposedClaim(NodeContract):
    pid: str
    highlight_span: str = Field(min_length=1)
    suspected_category: Literal["A", "B", "C", "D"]
    context_anchor_pid: str | None = None
    falsifiable_question: str


class ExecutionPlan(NodeContract):
    action_type: Literal["PYTHON_SANDBOX", "CROSS_SECTION_SEARCH", "AUTHORITY_SEARCH"]
    tested_params: dict
    code_or_query: str = Field(min_length=1)
    rationale: str
    var_map: str = ""
    result_variable: str | None = Field(default=None, pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
