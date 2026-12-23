"""Single validated configuration source; no environment overrides."""
from pathlib import Path
import re
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "audit.yaml"


class UniqueKeyLoader(yaml.SafeLoader):
    """Reject ambiguous YAML instead of silently keeping the last value."""


def _unique_mapping(loader, node):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = loader.construct_object(value_node)
    return result


UniqueKeyLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    temperature: Literal[0.0]
    code_error_retries: Literal[2]
    json_retries: Literal[2]
    api_timeout_sec: float = Field(gt=0)
    probe_timeout_sec: float = Field(gt=0)
    probe_max_tokens: int = Field(gt=0)
    endpoint_failure_threshold: int = Field(gt=0)
    endpoint_cooldown_sec: float = Field(gt=0)
    slow_endpoint_sec: float = Field(gt=0)
    slow_endpoint_prefixes: list[str]
    debug_strategy: Literal["审计器诊断后修复", "执行器自行修复"]
    primary_model: str = Field(min_length=1)
    pool_health_file: str
    standard_endpoints: dict[str, str]
    stream_responses: bool
    max_response_bytes: int = Field(gt=0)
    max_stream_response_bytes: int = Field(gt=0)
    max_completion_tokens: int = Field(gt=0)
    baseline_completion_tokens: int = Field(gt=0)
    reasoning_completion_tokens: int = Field(gt=0)
    deepseek_completion_tokens: int = Field(gt=0)
    deepseek_executor_tokens: int = Field(gt=0)
    deepseek_thinking_nodes: list[Literal["decomposer", "executor", "executor_repair", "executor_recheck", "auditor"]]
    deepseek_reasoning_effort: Literal["low", "high", "max"]
    max_claims_per_section: int = Field(ge=1, le=10)
    grok_reasoning_models: list[str] = Field(min_length=1)
    grok_reasoning_effort_by_node: dict[Literal["decomposer", "executor", "auditor"], Literal["low", "medium", "high", "xhigh"]]
    artifact_path: Literal["_readonly_cache/audit"]
    llm_cache_file: Literal["llm_cache.jsonl"]
    gemini_base_url: str
    gemini_model: str
    deepseek_base_url: str
    deepseek_model: str
    node_routes: dict[Literal["decomposer", "executor", "auditor"], Literal["gemini", "deepseek", "generic"]]
    generic_env_prefixes: list[str] = Field(min_length=1)
    context_max_chars: int = Field(gt=0)
    alignment_min_ratio: float = Field(gt=0.5, le=1)
    proof_rel_tol: float = Field(ge=0)
    proof_abs_tol: float = Field(ge=0)
    max_consecutive_network_failures: Literal[5]
    network_retry_attempts: Literal[4]
    network_public_retry_attempts: Literal[1]
    network_backoff_schedule_sec: list[float] = Field(min_length=3, max_length=3)
    budget_lock_timeout_sec: float = Field(gt=0)
    budget_state_path: Literal["_readonly_cache/audit/api_budget.json"]

    @model_validator(mode="after")
    def validate_routes(self):
        if self.network_backoff_schedule_sec != [2.0, 5.0, 10.0]:
            raise ValueError("Network backoff must be 2/5/10 seconds")
        if set(self.grok_reasoning_effort_by_node) != {"decomposer", "executor", "auditor"}:
            raise ValueError("Grok reasoning profiles require all three nodes")
        if len(set(self.generic_env_prefixes)) != len(self.generic_env_prefixes):
            raise ValueError("Generic environment prefixes must be unique")
        if any(not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", prefix) for prefix in self.generic_env_prefixes):
            raise ValueError("Invalid generic environment prefix")
        if set(self.node_routes) != {"decomposer", "executor", "auditor"}:
            raise ValueError("Three node routes are required")
        return self


class WebConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    host: Literal["127.0.0.1"]
    port: int = Field(ge=1024, le=65535)
    max_request_bytes: int = Field(gt=0)
    probe_max_request_bytes: int = Field(gt=0)
    probe_max_concurrent: int = Field(gt=0)
    manual_search_top_k: int = Field(gt=0)
    manual_query_max_chars: int = Field(gt=0)


class AuditConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)
    seed: Literal[42]
    sandbox_timeout_sec: float = Field(gt=0, le=5.0)
    max_audit_rounds: Literal[3]
    manual_repo_url: Literal["https://github.com/BME1322-2026-ShanghaiTech/BME1322-2026F-ShanghaiTech.git"]
    manual_repo_path: Literal["_readonly_cache/BME1322-2026F-ShanghaiTech"]
    manual_chapters_dir: Literal["chapters"]
    disabled_push_url: Literal["DISABLED_READ_ONLY"]
    runtime_cache_path: Literal["_readonly_cache/runtime"]
    retrieval_top_k: int = Field(gt=0, le=100)
    bm25_k1: float = Field(gt=0)
    bm25_b: float = Field(ge=0, le=1)
    sandbox_max_code_chars: int = Field(gt=0)
    sandbox_max_output_chars: int = Field(gt=0)
    model: ModelConfig
    web: WebConfig

    @field_validator("seed", "max_audit_rounds", mode="before")
    @classmethod
    def check_literal_types(cls, value):
        # Reject bool before Literal validation normalizes True to integer 1.
        if type(value) is not int:
            raise ValueError("seed and max_audit_rounds must be integers")
        return value

    @property
    def manual_path(self) -> Path:
        return WORKSPACE_ROOT / self.manual_repo_path

    @property
    def runtime_path(self) -> Path:
        return WORKSPACE_ROOT / self.runtime_cache_path

    @property
    def artifact_path(self) -> Path:
        return WORKSPACE_ROOT / self.model.artifact_path


def load_config(path: Path = CONFIG_PATH) -> AuditConfig:
    with Path(path).open(encoding="utf-8") as stream:
        payload = yaml.load(stream, Loader=UniqueKeyLoader)
    return AuditConfig.model_validate(payload)
