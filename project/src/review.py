"""Review one Markdown section with the final agent and single-call baseline."""
import os
from time import perf_counter
from types import SimpleNamespace

from . import example
from .agent.api_pool import EndpointPool, discover_endpoints, metered_once
from .agent.audit import audit_section
from .agent.baseline import run_baseline
from .agent.engine import Client
from .agent.llm_client import ClientError, read_env
from .agent.lock import run_lock
from .config import load_config

DATASETS = ("课程手册开发集", "课程手册泛化测试集", "跨教材迁移测试集（D2L）")


def verdict(trace):
    outcomes = {claim.final_verdict for claim in trace.claims}
    if "ERROR" in outcomes:
        return "ERROR"
    return "VERIFIED" if outcomes == {"VERIFIED"} else "NEEDS_HUMAN"


def compare(client, key, title, text, preceding, model):
    started = perf_counter()
    row = dict(heading=title, section_text=text, preceding_text=preceding)
    sample = SimpleNamespace(**row, sample_id=key)
    baseline = run_baseline(sample, client)
    state = {}
    trace = audit_section(client, key, row, state, verify_patches=True)
    metadata = dict(sample_id=key, title=title, model=model, actual_models=[model],
                    baseline_models=[model], baseline_verdict=verdict(baseline),
                    verdict=verdict(trace), claim_count=len(trace.claims),
                    duration_sec=perf_counter()-started, source_revision="自写算例" if key=="example" else "本次输入")
    scripts = {e["claim_id"]: e["ledger"][-1]["code_or_query"] for e in state["events"]
               if e["event"] == "patch_result" and e["ledger"] and e["patch"]["reverify_status"] == "VERIFIED"}
    return dict(metadata=metadata, agent=trace.model_dump(), baseline=baseline.model_dump(),
                reverify_available=list(scripts)), scripts


def offline_example():
    return compare(example.TeachingExample(), "example", example.TITLE, example.SECTION,
                   example.CONDITION, "离线教学示例（模拟角色）")


def live_review(key, title, text, preceding):
    if os.environ.get("BME_AUDIT_OFFLINE") == "1":
        raise ClientError("离线模式已开启。")
    cfg = load_config()
    routes = [r for r in discover_endpoints(read_env()) if r.model == cfg.model.primary_model]
    if not routes:
        raise ClientError("请在 project/.env 配置与主模型匹配的接口。")

    def checked_transport(url, **options):
        if "thinking" not in options["body"]:
            raise ClientError("接口不支持指定思考配置，已停止。")
        return metered_once(url, **options)

    with run_lock(cfg.artifact_path):
        client = Client("live", pool=EndpointPool(routes), transport=checked_transport)
        return compare(client, key, title, text, preceding, cfg.model.primary_model)
