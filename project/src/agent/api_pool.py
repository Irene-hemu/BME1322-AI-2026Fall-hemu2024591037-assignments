"""Endpoint discovery, one-attempt metered probes, and in-memory cooling."""
import hashlib
import json
import re
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic, perf_counter

from ..config import load_config
from .llm_client import (CircuitOpen, ClientError, ConnectionFailure, Route, Secrets, SAFE_WORKER_ERRORS,
                         _endpoint, canonical, global_budget,
                         parse_chat_response)


def discover_endpoints(env):
    cfg = load_config().model
    routes = []
    for name, key in env.items():
        if not key or not (name == "API_KEY" or name.endswith("_API_KEY")):
            continue
        prefix = name[:-8] if name != "API_KEY" else ""
        # Search-only keys do not identify chat providers.
        if prefix.upper() == "TAVILY":
            continue
        stem = re.sub(r"_(?:VLM|LM)$", "", prefix, flags=re.I)
        aliases = list(dict.fromkeys([prefix, stem + "_VLM", stem + "_LM", stem])) if stem else [""]
        def field(suffix):
            found = {env[(p + "_" if p else "") + suffix] for p in aliases
                     if env.get((p + "_" if p else "") + suffix)}
            if len(found) > 1:
                raise ClientError(f"Ambiguous {prefix or 'GENERIC'} {suffix}; values suppressed")
            return next(iter(found), "")
        base, model = field("BASE_URL"), field("MODEL")
        standard = cfg.standard_endpoints.get(stem.upper())
        if not base and standard:
            base = standard
        if not model and stem.upper() in {"DEEPSEEK", "GEMINI"}:
            model = getattr(cfg, stem.lower() + "_model")
        if not base or not model:
            raise ClientError(f"{prefix or 'GENERIC'} API_KEY requires BASE_URL and MODEL; values suppressed")
        _endpoint(base)
        if not re.fullmatch(r"[A-Za-z0-9_.:/-]+", model):
            raise ClientError("Invalid model identifier; value suppressed")
        route = Route(prefix or "GENERIC", model, base, key)
        if not any((r.base_url, r.model, r.api_key) == (base, model, key) for r in routes):
            routes.append(route)
    return routes


def endpoint_identity(route):
    # Never persist an endpoint URL or key in the probe report.
    return hashlib.sha256(canonical([route.provider, route.model, route.base_url, route.api_key]).encode()).hexdigest()


def metered_once(url, **kwargs):
    from time import sleep
    cfg, meter = load_config().model, global_budget()
    for attempt in range(cfg.network_retry_attempts):
        number = meter.begin("authenticated_api")
        try:
            result = bounded_http_once(url, **kwargs)
        except ConnectionFailure as exc:
            stopped = meter.finish(number, success=False, status=str(exc))
            if stopped:
                raise CircuitOpen(f"{cfg.max_consecutive_network_failures} consecutive network failures; checkpoint saved") from None
            retryable = bool(re.search(r"HTTP (?:401|403|429|5\d\d)|Network connection failed", str(exc)))
            if not retryable or attempt == cfg.network_retry_attempts - 1:
                raise
            sleep(cfg.network_backoff_schedule_sec[min(attempt, len(cfg.network_backoff_schedule_sec) - 1)])
        else:
            meter.finish(number, success=True, status="ok")
            return result


def bounded_http_once(url, *, body, headers, timeout, max_bytes, secrets):
    """Hard wall deadline, including DNS/TLS/stream reads; kill and reap on expiry.

    Credentials travel through an anonymous stdin pipe, never argv, environment,
    temporary files, or diagnostic output. The worker performs no metering.
    """
    if os.environ.get("BME_AUDIT_OFFLINE") == "1":
        raise ConnectionFailure("Network disabled during offline verification")
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
    payload = canonical({"url": url, "body": body, "headers": headers,
                         "timeout": timeout, "max_bytes": max_bytes})
    try:
        output = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("http_worker.py"))],
            input=payload.encode(), capture_output=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        raise ConnectionFailure("Network connection failed (hard deadline); details suppressed") from None
    if output.returncode:
        # Worker emits only our fixed diagnostic vocabulary.
        message = output.stdout.decode("utf-8", errors="replace")
        if message not in SAFE_WORKER_ERRORS and not re.fullmatch(
                r"HTTP \d{3}: rejected request; parameter hints=[a-z_,]*; details suppressed", message):
            message = "Network connection failed (isolated worker); details suppressed"
        raise ConnectionFailure(message)
    return output.stdout


def economical_body(route, body):
    """Protocol controls depend only on the model family, never sample content."""
    model = route.model.lower()
    body.pop("max_completion_tokens", None)
    if model.startswith(("deepseek", "glm")):
        body["thinking"] = {"type": "disabled"}
    elif model.startswith("gemini"):
        body["reasoning_effort"] = "low"
    elif model.startswith(("grok", "gpt-5", "o1", "o3", "o4")):
        body["reasoning_effort"] = "low"
    return body


def standard_body(body):
    """One compatibility retry retains only standard chat request fields."""
    return {key: value for key, value in body.items() if key in {"model", "messages", "max_tokens"}}


def compatible_request(transport, url, *, max_bytes, max_stream_bytes=None, **kwargs):
    limit = max_stream_bytes if kwargs["body"].get("stream") and max_stream_bytes is not None else max_bytes
    try:
        return transport(url, max_bytes=limit, **kwargs), False
    except ConnectionFailure as exc:
        if not re.search(r"HTTP 400\b", str(exc)):
            raise
        return transport(url, max_bytes=max_bytes, **{**kwargs, "body": standard_body(kwargs["body"])}), True


def probe_endpoints(env, *, transport=metered_once):
    config = load_config()
    cfg, secrets = config.model, Secrets(env)
    routes = discover_endpoints(env)
    if not routes:
        raise ConnectionFailure("No configured chat endpoints")
    rows = []
    for route in routes:
        body = economical_body(route, {"model": route.model, "max_tokens": cfg.probe_max_tokens,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": 'Return only this JSON object: {"ok": true}.'}]})
        started = perf_counter()
        row = {"endpoint": route.provider, "model": route.model, "identity": endpoint_identity(route),
               "http_status": None, "json_valid": False, "healthy": False}
        try:
            raw, compatibility = compatible_request(transport, _endpoint(route.base_url), body=body,
                            headers={"Authorization": "Bearer " + route.api_key},
                            timeout=cfg.probe_timeout_sec, max_bytes=cfg.max_response_bytes, secrets=secrets)
            row["http_status"] = 200
            row["standard_only"] = compatibility
            content = parse_chat_response(raw)["choices"][0]["message"]["content"]
            row["json_valid"] = json.loads(content) == {"ok": True}
            row["healthy"] = row["json_valid"]
            if not row["healthy"]:
                row["reason"] = "unexpected_json"
        except CircuitOpen:
            raise
        except (ConnectionFailure, KeyError, IndexError, ValueError, TypeError) as exc:
            status = re.search(r"HTTP (\d{3})", str(exc))
            row["http_status"] = int(status[1]) if status else row["http_status"]
            row["reason"] = str(exc) if status else type(exc).__name__
        row["latency_sec"] = round(perf_counter() - started, 3)
        rows.append(row)
        print(f"PROBE endpoint={row['endpoint']} model={row['model']} http={row['http_status']} json={row['json_valid']} seconds={row['latency_sec']} pool={row['healthy']}", flush=True)
    # Prior 524s are provider-specific history, configured as safe prefix metadata below.
    rows.sort(key=lambda r: (not r["healthy"], r["model"] != cfg.primary_model, r["latency_sec"] > cfg.slow_endpoint_sec
                             or r["endpoint"] in cfg.slow_endpoint_prefixes, r["latency_sec"]))
    path = config.artifact_path / cfg.pool_health_file
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(".tmp")
    pending.write_text(canonical({"endpoints": rows}), encoding="utf-8")
    pending.replace(path)
    return rows


class EndpointPool:
    def __init__(self, routes, *, standard_only=()):
        self.routes = routes
        self.standard_only = set(standard_only)
        self.failures = {r.provider: 0 for r in routes}
        self.cool_until = {r.provider: 0.0 for r in routes}
        self.settings = load_config().model

    def available(self):
        return [r for r in self.routes if self.cool_until[r.provider] <= monotonic()]

    def failed(self, route):
        self.failures[route.provider] += 1
        if self.failures[route.provider] >= self.settings.endpoint_failure_threshold:
            self.cool_until[route.provider] = monotonic() + self.settings.endpoint_cooldown_sec

    def succeeded(self, route):
        self.failures[route.provider] = 0


def load_healthy_pool(env):
    config = load_config()
    path = config.artifact_path / config.model.pool_health_file
    if not path.exists():
        return None
    routes = {endpoint_identity(r): r for r in discover_endpoints(env)}
    if not routes:
        return None  # Keyless replay can recover route identities from the cache.
    report = json.loads(path.read_text(encoding="utf-8"))
    healthy = [routes[r["identity"]] for r in report["endpoints"]
               if r["healthy"] and r["identity"] in routes]
    if not healthy:
        raise ConnectionFailure("No healthy endpoints match current .env; run probe_apis first")
    return EndpointPool(healthy, standard_only=[r["endpoint"] for r in report["endpoints"] if r.get("standard_only")])
