"""OpenAI-compatible JSON client with redacted, deterministic live/replay cache."""
import ast
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
from http.client import HTTPException, IncompleteRead, RemoteDisconnected
import json
import os
from pathlib import Path
import re
import shlex
from socket import gaierror
from ssl import SSLCertVerificationError, SSLError
import threading
from time import perf_counter, sleep
from urllib import error, parse, request

from pydantic import BaseModel, ValidationError

from ..config import WORKSPACE_ROOT, load_config


class ClientError(RuntimeError):
    pass


class ConnectionFailure(ClientError):
    """Sanitized transport or endpoint failure."""


class CircuitOpen(ConnectionFailure):
    """Persistent network failure or metering error. Caller must stop all further live work."""


class RequestBudget:
    def __init__(self, path=None, *, initial_count=0):
        cfg = load_config()
        self.settings = cfg.model
        self.path = Path(path) if path is not None else WORKSPACE_ROOT / self.settings.budget_state_path
        self.initial_count = initial_count

    @contextmanager
    def _transaction(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_suffix(".lock")
        started = perf_counter()
        while True:
            try:
                descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if perf_counter() - started > self.settings.budget_lock_timeout_sec:
                    raise CircuitOpen("Budget lock unavailable; refusing an unmetered live request") from None
                sleep(0.05)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {
                "calls_started": self.initial_count, "successful_responses": self.initial_count,
                "consecutive_failures": 0, "circuit_open": False, "stop_reason": None,
                "bootstrap_count": self.initial_count, "history": [],
            }
            # Migrate old counters without discarding history or network stops.
            data.pop("active_session", None)
            if data["circuit_open"] and re.fullmatch(r"\d+-request budget reached", str(data.get("stop_reason"))):
                failures = self.settings.max_consecutive_network_failures
                if data["consecutive_failures"] >= failures:
                    data["stop_reason"] = f"{failures} consecutive network failures"
                else:
                    data.update(circuit_open=False, stop_reason=None)
            try:
                yield data
            finally:
                pending = self.path.with_suffix(".tmp")
                pending.write_text(canonical(data), encoding="utf-8")
                pending.replace(self.path)
        finally:
            os.close(descriptor)
            lock.unlink(missing_ok=True)

    def begin(self, kind):
        with self._transaction() as data:
            if data["circuit_open"]:
                raise CircuitOpen("API circuit already open: " + str(data["stop_reason"]))
            data["calls_started"] += 1
            number = data["calls_started"]
            data["history"].append({"number": number, "kind": kind, "status": "started"})
            return number

    def start_session(self):
        with self._transaction() as data:
            # A higher configured failure threshold may resume a saved run.
            if (data.get("circuit_open") and "consecutive" in str(data.get("stop_reason"))
                    and data["consecutive_failures"] < self.settings.max_consecutive_network_failures):
                data.update(circuit_open=False, stop_reason=None)
            return {"start_count": data["calls_started"]}

    def finish(self, number, *, success, status):
        with self._transaction() as data:
            if success:
                data["successful_responses"] += 1
                data["consecutive_failures"] = 0
            elif re.search(r"HTTP (?:401|403|429|5\d\d)|Network connection failed", status):
                data["consecutive_failures"] += 1
            for item in data["history"]:
                if item["number"] == number:
                    item["status"] = status
            if data["consecutive_failures"] >= self.settings.max_consecutive_network_failures:
                data.update(circuit_open=True, stop_reason=f"{self.settings.max_consecutive_network_failures} consecutive network failures")
            return data["circuit_open"]


_BUDGET = None


def global_budget():
    global _BUDGET
    if _BUDGET is None:
        cfg = load_config()
        path = cfg.artifact_path / cfg.model.llm_cache_file
        # Seed a missing meter from the response cache created before metering.
        count = len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0
        _BUDGET = RequestBudget(initial_count=count)
    return _BUDGET


class ReplayMiss(ClientError):
    pass


class StructuredOutputError(ClientError):
    pass


def read_env(path: Path | None = None) -> dict[str, str]:
    """Read values in memory only; never export credentials into subprocess env."""
    path = WORKSPACE_ROOT / ".env" if path is None else Path(path)
    values = {}
    if path.exists():
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.fullmatch(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)", line)
            if not match:
                raise ClientError(f"Invalid .env assignment at line {number}; value suppressed")
            try:
                tokens = shlex.split(match[2], comments=True, posix=True)
            except ValueError:
                raise ClientError(f"Invalid .env quoting at line {number}; value suppressed") from None
            if match[1] in values:
                raise ClientError(f"Duplicate .env variable at line {number}; value suppressed")
            values[match[1]] = " ".join(tokens)
    return values


class Secrets:
    def __init__(self, env: dict[str, str]):
        self.values = tuple(sorted({v for k, v in env.items() if v and re.search(r"KEY|TOKEN|SECRET", k)}, key=len, reverse=True))

    def text(self, value: str) -> str:
        for secret in self.values:
            value = value.replace(secret, "[REDACTED]")
        value = re.sub(r"(?i)Bearer\s+[A-Za-z0-9._~-]+", "Bearer [REDACTED]", value)
        return value

    def clean(self, value):
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {self.text(str(key)): self.clean(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.clean(item) for item in value]
        return value


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class JsonlCache:
    """Atomic JSONL snapshots: a process interruption leaves the previous file valid."""
    def __init__(self, path: Path, secrets: Secrets):
        self.path, self.secrets = Path(path), secrets
        self.lock = threading.Lock()
        self.rows = self._read_rows()

    def _read_rows(self):
        rows = {}
        if self.path.exists():
            for number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
                try:
                    row = json.loads(line)
                    key = (row["model"], row["prompt_hash"])
                    if hashlib.sha256(canonical(row["request"]).encode()).hexdigest() != row["prompt_hash"]:
                        raise ValueError("hash mismatch")
                    rows[key] = row
                except (KeyError, TypeError, ValueError):
                    raise ClientError(f"Invalid cache record {number}; refusing silent recovery") from None
        return rows

    @contextmanager
    def _writer_lock(self):
        """Protect read/merge/replace across independently initialized processes."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        started = perf_counter()
        while True:
            try:
                descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                break
            except FileExistsError:
                if perf_counter() - started > load_config().model.budget_lock_timeout_sec:
                    raise ClientError("Cache writer lock unavailable; refusing to overwrite cache") from None
                sleep(0.05)
        try:
            yield
        finally:
            os.close(descriptor)
            lock_path.unlink(missing_ok=True)

    def get(self, model: str, payload: dict):
        digest = hashlib.sha256(canonical(payload).encode()).hexdigest()
        return self.rows.get((model, digest)), digest

    def put(self, model: str, payload: dict, response: dict, metadata: dict):
        cleaned = self.secrets.clean(payload)
        # A secret inside a prompt is a caller error; redacting it would alter the hash.
        if cleaned != payload:
            raise ClientError("Credential-like content in request; refused cache write")
        _, digest = self.get(model, payload)
        row = self.secrets.clean({"model": model, "prompt_hash": digest, "request": payload,
                                  "response": response, "metadata": metadata})
        with self.lock, self._writer_lock():
            # Another client may have added rows since this object was created.
            self.rows.update(self._read_rows())
            self.rows[(model, digest)] = row
            pending = self.path.with_suffix(self.path.suffix + ".tmp")
            with pending.open("w", encoding="utf-8", newline="\n") as stream:
                for item in self.rows.values():
                    stream.write(canonical(item) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(self.path)


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward Authorization to another endpoint.


# Only these fixed messages may cross the worker boundary into the budget log.
_NETWORK_CAUSES = (TimeoutError, gaierror, SSLCertVerificationError, SSLError,
                   RemoteDisconnected, ConnectionResetError, ConnectionAbortedError,
                   ConnectionRefusedError, IncompleteRead, HTTPException, error.URLError, OSError)
_NETWORK_MESSAGES = {
    (stage, cause): f"Network connection failed ({stage}: {cause.__name__}); details suppressed"
    for stage in ("open", "read") for cause in _NETWORK_CAUSES
}
_RESPONSE_TOO_LARGE = "Response exceeds configured byte limit"
SAFE_WORKER_ERRORS = frozenset(_NETWORK_MESSAGES.values()) | {_RESPONSE_TOO_LARGE}


def _http_once(url: str, *, body: dict | None = None, headers: dict | None = None,
               timeout: float, max_bytes: int, secrets: Secrets) -> bytes:
    if os.environ.get("BME_AUDIT_OFFLINE") == "1":
        raise ConnectionFailure("Network disabled during offline verification")
    payload = None if body is None else canonical(body).encode("utf-8")
    outbound_headers = {"User-Agent": "BME1322-Review-Agent", **(headers or {})}
    if payload is not None:
        outbound_headers["Content-Type"] = "application/json"
    req = request.Request(url, data=payload, headers=outbound_headers)
    deadline = perf_counter() + timeout
    stage = "open"
    try:
        with request.build_opener(_NoRedirect()).open(req, timeout=timeout) as response:
            stage = "read"
            chunks, size = [], 0
            while True:
                if response.fp is None:
                    break
                remaining = deadline - perf_counter()
                if remaining <= 0:
                    raise TimeoutError()
                response.fp.raw._sock.settimeout(remaining)
                chunk = response.read1(min(65536, max_bytes + 1 - size))
                if not chunk:
                    break
                chunks.append(chunk)
                size += len(chunk)
                if size > max_bytes:
                    raise ConnectionFailure(_RESPONSE_TOO_LARGE)
            # read1() can return EOF without raising on a short Content-Length body.
            if response.length:
                raise IncompleteRead(b"", response.length)
            return b"".join(chunks)
    except error.HTTPError as exc:
        # Read a small diagnostic only; suppress headers and sanitize echoed credentials.
        message = ""
        try:
            raw = exc.read(min(max_bytes, 4096)).decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            detail = parsed.get("error", parsed)
            if isinstance(detail, dict):
                message = str(detail.get("message", detail.get("code", "")))[:400]
        except (ValueError, AttributeError, HTTPException, OSError):
            pass
        fields = [name for name in ("max_tokens", "max_completion_tokens", "reasoning_effort", "thinking", "response_format", "messages", "temperature", "stream") if name in message]
        raise ConnectionFailure(f"HTTP {exc.code}: rejected request; parameter hints={','.join(fields)}; details suppressed") from None
    except (HTTPException, OSError) as exc:
        if isinstance(exc, error.URLError) and isinstance(exc.reason, OSError):
            exc = exc.reason
        cause = next(cls for cls in _NETWORK_CAUSES if isinstance(exc, cls))
        raise ConnectionFailure(_NETWORK_MESSAGES[stage, cause]) from None


def http_bytes(url: str, *, body: dict | None = None, headers: dict | None = None,
               timeout: float, max_bytes: int, secrets: Secrets) -> bytes:
    if os.environ.get("BME_AUDIT_OFFLINE") == "1":
        raise ConnectionFailure("Network disabled during offline verification")
    cfg, meter = load_config().model, global_budget()
    kind = "authenticated_api" if (headers or {}).get("Authorization") else "public_authority_api"
    attempts = cfg.network_retry_attempts if kind == "authenticated_api" else cfg.network_public_retry_attempts
    for attempt in range(attempts):
        number = meter.begin(kind)
        try:
            result = _http_once(url, body=body, headers=headers, timeout=timeout,
                                max_bytes=max_bytes, secrets=secrets)
        except CircuitOpen:
            raise
        except ConnectionFailure as exc:
            stopped = meter.finish(number, success=False, status=secrets.text(str(exc)))
            retryable = bool(re.search(r"HTTP (?:401|403|429|5\d\d)|Network connection failed", str(exc)))
            if stopped:
                raise CircuitOpen(f"{cfg.max_consecutive_network_failures} consecutive real network requests failed; circuit opened and checkpoint saved") from None
            if not retryable or attempt == attempts - 1:
                raise
            sleep(cfg.network_backoff_schedule_sec[min(attempt, len(cfg.network_backoff_schedule_sec) - 1)])
        else:
            meter.finish(number, success=True, status="ok")
            return result
    raise CircuitOpen("Network retry budget exhausted")


@dataclass(frozen=True)
class Route:
    provider: str
    model: str
    base_url: str
    api_key: str = field(default="", repr=False, compare=False)


def _endpoint(base_url: str) -> str:
    url = parse.urlsplit(base_url.rstrip("/"))
    if url.scheme not in {"https", "http"} or not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ClientError("Base URL must not contain credentials, query parameters or fragments")
    path = url.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return parse.urlunsplit((url.scheme, url.netloc, path, "", ""))


def _strip_trailing_commas(text: str) -> str:
    output, quoted, escaped = [], False, False
    for index, char in enumerate(text):
        if quoted:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == "," and text[index + 1:].lstrip().startswith(("}", "]")):
            continue
        output.append(char)
    return "".join(output)


def _literal_invalid_escapes(text: str) -> str:
    """Preserve literal LaTeX backslashes where JSON has no defined escape.

    Valid JSON escapes (notably newlines in executable code) remain unchanged.
    This repairs encoding only; it never changes fields or model judgments.
    """
    output, quoted, index = [], False, 0
    while index < len(text):
        char = text[index]
        if char == '"':
            quoted = not quoted
        if quoted and char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            valid = following in '"\\/bfnrt' or (following == "u" and
                    re.fullmatch(r"[0-9a-fA-F]{4}", text[index + 2:index + 6]) is not None)
            if not valid:
                output.append("\\\\")
                index += 1
                continue
            output.extend((char, following))
            index += 2
            continue
        output.append(char)
        index += 1
    return "".join(output)


def parse_json_object(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
        if not match:
            raise ValueError("Unclosed JSON code fence")
        text = match[1]
    try:
        obj = json.loads(_strip_trailing_commas(text))
    except ValueError:
        try:
            obj = json.loads(_literal_invalid_escapes(_strip_trailing_commas(text)))
        except ValueError:
            # Mild single-quote/Python literal output only; never executes code.
            obj = ast.literal_eval(text)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    canonical(obj)  # Reject NaN/Infinity and non-JSON Python literals.
    return obj


def parse_chat_response(raw: bytes) -> dict:
    """Normalize complete Chat Completions JSON/SSE; never accept a partial stream."""
    try:
        text = raw.decode("utf-8-sig")
        if not text.lstrip().startswith(("data:", "event:", ":")):
            obj = json.loads(text)
            if not isinstance(obj, dict):
                raise ValueError("Expected object")
            return obj
        answer, reasoning, usage, metadata = [], [], {}, {}
        finished, finish_reason = False, None
        # SSE permits CRLF and multi-line data fields. Comments are keepalives.
        for frame in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
            parts = [line[5:].lstrip(" ") for line in frame.splitlines() if line.startswith("data:")]
            if not parts:
                continue
            data = "\n".join(parts)
            if finished:
                raise ValueError("Data after stream terminator")
            if data.strip() == "[DONE]":
                finished = True
                continue
            chunk = json.loads(data)
            if not isinstance(chunk, dict) or "error" in chunk:
                raise ValueError("Invalid/error stream event")
            for key in ("id", "model", "created", "system_fingerprint"):
                if key in chunk:
                    metadata[key] = chunk[key]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            choices = chunk.get("choices", [])
            if not isinstance(choices, list):
                raise ValueError("Invalid choices")
            for choice in choices:
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta", {})
                for key, target in (("content", answer), ("reasoning_content", reasoning)):
                    value = delta.get(key)
                    if value is not None:
                        if not isinstance(value, str):
                            raise ValueError("Invalid text delta")
                        target.append(value)
                if choice.get("finish_reason") is not None:
                    finish_reason = choice["finish_reason"]
        if not finished:
            raise ValueError("Missing stream terminator")
        message = {"role": "assistant", "content": "".join(answer)}
        if reasoning:
            message["reasoning_content"] = "".join(reasoning)
        return {**metadata, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]}
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError):
        raise ConnectionFailure("Provider returned invalid or incomplete JSON/SSE; partial output not cached") from None


def patch_inputs(payload):
    """Keep old comparisons in the local ledger, send only their inputs for replay."""
    if not payload.get("reverify"):
        return payload
    payload = dict(payload)
    for location in (payload, payload.get("auditor_feedback") or {}):
        if "patch_reverification" not in location:
            continue
        if location is not payload:
            location = payload["auditor_feedback"] = dict(location)
        info = location["patch_reverification"]
        inputs = info.get("original_inputs")
        if inputs is None:  # Legacy callers provide only the full ledger entry.
            entry = info.get("original_faithful_experiment") or {}
            proof = json.loads(entry.get("tool_output_summary", "{}")).get("result") or {}
            inputs = [row["case_params"] for row in proof.get("checks", []) if row.get("case_params")]
        location["patch_reverification"] = {
            "replacement_text": info["replacement_text"],
            "original_inputs": inputs,
            **({"original_tested_params": info["original_tested_params"]} if info.get("original_tested_params") else {}),
            "instruction": "Compare ONLY the replacement against independent truth. Reuse input names and values exactly."}
    return payload


class LLMClient:
    def __init__(self, mode: str = "replay", *, env: dict | None = None,
                 cache_path: Path | None = None, transport=None, progress=None, pool=None):
        if mode not in {"live", "replay"}:
            raise ValueError("mode must be live or replay")
        self.mode, self.config = mode, load_config()
        self.settings = self.config.model
        self._uses_root_env = env is None
        self.env = read_env() if self._uses_root_env else dict(env)
        self.secrets = Secrets(self.env)
        self.cache = JsonlCache(cache_path or self.config.artifact_path / self.settings.llm_cache_file, self.secrets)
        self.transport = transport or http_bytes
        self.metrics = []
        self._output_overrun = None
        self.progress = progress
        self.pool = pool
        if self.pool is None and self._uses_root_env and transport is None:
            from .api_pool import load_healthy_pool
            self.pool = load_healthy_pool(self.env)
        self.endpoint_events = []
        if self.pool is not None:
            self.routes = {node: self.pool.routes[0] for node in self.settings.node_routes}
        else:
            self.routes = self._routes()

    def _routes(self):
        available = {}
        cfg = self.settings
        for provider in ("gemini", "deepseek"):
            prefix = provider.upper()
            key = self.env.get(prefix + "_API_KEY", "")
            if key:
                available[provider] = Route(provider, self.env.get(prefix + "_MODEL") or getattr(cfg, provider + "_model"),
                                            self.env.get(prefix + "_BASE_URL") or getattr(cfg, provider + "_base_url"), key)
        for prefix in cfg.generic_env_prefixes:
            if self.env.get(prefix + "_API_KEY"):
                if not self.env.get(prefix + "_BASE_URL") or not self.env.get(prefix + "_MODEL"):
                    raise ClientError(f"{prefix}_API_KEY requires {prefix}_BASE_URL and {prefix}_MODEL; values suppressed")
                available["generic"] = Route("generic", self.env[prefix + "_MODEL"], self.env[prefix + "_BASE_URL"], self.env[prefix + "_API_KEY"])
                break
        if not available and self.mode == "replay":
            # Recover safe route identities from genuine cached requests; no key needed.
            for row in self.cache.rows.values():
                payload = row["request"]
                provider = payload.get("provider")
                if provider:
                    available[provider] = Route(provider, row["model"], payload["base_url"])
        if not available:
            raise ConnectionFailure("No nonempty model API key configured; expected GEMINI_*, DEEPSEEK_* or a configured generic prefix: "
                                    + ", ".join(cfg.generic_env_prefixes))
        routes = {}
        for node, preferred in cfg.node_routes.items():
            selected = available.get(preferred) or available.get("generic") or next(iter(available.values()))
            _endpoint(selected.base_url)
            if not re.fullmatch(r"[A-Za-z0-9_.:/-]+", selected.model):
                raise ClientError("Invalid model identifier; value suppressed")
            routes[node] = selected
        return routes

    def route_summary(self):
        return self.secrets.clean({node: {"provider": route.provider, "model": route.model} for node, route in self.routes.items()})

    def complete(self, node: str, system: str, payload: dict, output_model: type[BaseModel], *, validator=None, max_attempts=None):
        correction = None
        retries = 0 if node == "baseline" else self.settings.json_retries
        if max_attempts is not None:
            if type(max_attempts) is not int or max_attempts < 1:
                raise ValueError("max_attempts must be a positive integer")
            retries = min(retries, max_attempts - 1)
        attempt = 0
        remaining = None
        route = self.routes["auditor" if node == "baseline" else node]
        while attempt <= retries:
            if self.pool is not None:
                if remaining is None:
                    remaining = self.pool.available()
                    # A single configured route already binds every role to
                    # the same model. Never fall back when a mixed pool cools.
                    if node == "baseline" and len(self.pool.routes) > 1:
                        remaining = [r for r in remaining if r.model == self.settings.primary_model]
                if not remaining:
                    if self.mode == "replay":
                        raise ReplayMiss(f"LLM replay cache missing across pool: node={node}")
                    raise ConnectionFailure("No healthy endpoint remaining for this request; checkpoint saved")
                route = remaining.pop(0)
            if self.mode == "live" and self._uses_root_env and read_env() != self.env:
                raise ConnectionFailure("Root .env changed after client initialization; stop and restart with the current model configuration")
            user_payload = {"input": patch_inputs(payload), "output_schema": output_model.model_json_schema(), "retry_attempt": attempt}
            if correction:
                user_payload["validation_feedback"] = correction
            body = {"model": route.model, "temperature": self.settings.temperature,
                    "max_tokens": self.settings.baseline_completion_tokens if node == "baseline" else self.settings.max_completion_tokens,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": system},
                                 {"role": "user", "content": canonical(user_payload)}]}
            if self.settings.stream_responses:
                body["stream"] = True
            if route.model in self.settings.grok_reasoning_models:
                reasoning_node = "auditor" if node == "baseline" else node
                body["reasoning_effort"] = self.settings.grok_reasoning_effort_by_node[reasoning_node]
                body["max_completion_tokens"] = body.pop("max_tokens")
            # Documented DeepSeek Flash/V4 controls, not problem-specific routing.
            if route.model == "deepseek-flash" or route.model.startswith("deepseek-v4"):
                profile = "auditor" if node == "baseline" else node
                if (node == "executor" and payload.get("reverify")
                        and (payload.get("auditor_feedback") or {}).get("patch_test")):
                    attempt = payload.get("repair_attempt", 0)
                    if not attempt or attempt < self.settings.code_error_retries:
                        profile = "executor_recheck"
                elif node == "executor" and "repair_code" in payload and payload.get("repair_attempt", 1) == 1:
                    profile = "executor_repair"
                thinking = profile in self.settings.deepseek_thinking_nodes
                body["thinking"] = {"type": "enabled" if thinking else "disabled"}
                if thinking:
                    body["reasoning_effort"] = self.settings.deepseek_reasoning_effort
                    body["max_tokens"] = self.settings.reasoning_completion_tokens
                else:
                    cap = (self.settings.deepseek_executor_tokens if node == "executor"
                           else self.settings.deepseek_completion_tokens)
                    body["max_tokens"] = min(body["max_tokens"], cap)
            elif self.pool is not None:
                from .api_pool import economical_body
                body["max_tokens"] = self.settings.baseline_completion_tokens if node == "baseline" else self.settings.max_completion_tokens
                body = economical_body(route, body)
            if self.pool is not None:
                if route.provider in self.pool.standard_only:
                    from .api_pool import standard_body
                    body = standard_body(body)
            envelope = {"provider": route.provider, "base_url": route.base_url, "body": body}
            if self.secrets.clean(envelope) != envelope:
                raise ClientError("Credential detected in prompt; request blocked")
            row, digest = self.cache.get(route.model, envelope)
            if row is None and self.pool is not None:
                from .api_pool import standard_body
                standard_envelope = {**envelope, "body": standard_body(body)}
                standard_row, standard_digest = self.cache.get(route.model, standard_envelope)
                if standard_row is not None:
                    row, digest, envelope, body = standard_row, standard_digest, standard_envelope, standard_envelope["body"]
            started = perf_counter()
            hit = row is not None
            if hit:
                response = row["response"]
            elif self.mode == "replay":
                if self.pool is not None:
                    continue
                raise ReplayMiss(f"LLM replay cache missing: node={node} model={route.model} prompt_hash={digest}")
            else:
                if self._output_overrun:
                    raise ClientError(self._output_overrun)
                try:
                    transport = self.transport
                    if self.pool is not None and transport is http_bytes:
                        from .api_pool import metered_once
                        transport = metered_once
                    from .api_pool import compatible_request, standard_body
                    raw, compatibility_retry = compatible_request(transport, _endpoint(route.base_url), body=body,
                                    headers={"Authorization": "Bearer " + route.api_key},
                                    timeout=self.settings.api_timeout_sec,
                                    max_stream_bytes=self.settings.max_stream_response_bytes,
                                    max_bytes=self.settings.max_response_bytes, secrets=self.secrets)
                    if compatibility_retry:
                        if self.pool is not None:
                            self.pool.standard_only.add(route.provider)
                        body = standard_body(body)
                        envelope = {**envelope, "body": body}
                        _, digest = self.cache.get(route.model, envelope)
                    response = parse_chat_response(raw)
                    limit = body.get("max_tokens", body.get("max_completion_tokens"))
                    output = (response.get("usage") or {}).get("completion_tokens")
                    if isinstance(output, int) and isinstance(limit, int) and output > limit:
                        # Preserve a valid answer but stop before any new paid request.
                        self._output_overrun = (f"{node}: provider reported {output} completion tokens "
                                                f"above requested {limit}; further live model calls stopped")
                    choice = response.get("choices", [{}])[0]
                    if choice.get("finish_reason") != "length" and not choice.get("message", {}).get("content"):
                        if self._output_overrun:
                            raise ClientError(self._output_overrun)
                        raise ConnectionFailure("Empty assistant content; reasoning-only response rejected")
                except CircuitOpen:
                    raise
                except (ConnectionFailure, TimeoutError, OSError) as exc:
                    if self.pool is None:
                        raise
                    self.pool.failed(route)
                    self.endpoint_events.append({"endpoint": route.provider, "model": route.model,
                        "status": "failed", "reason": type(exc).__name__,
                        "duration_ms": (perf_counter() - started) * 1000})
                    continue
                if self.pool is not None:
                    self.pool.succeeded(route)
                response = self.secrets.clean(response)
                self.cache.put(route.model, envelope, response, {"node": node, "attempt": attempt})
            usage = response.get("usage") or {}
            limit = body.get("max_tokens", body.get("max_completion_tokens"))
            self.metrics.append({"node": node, "model": route.model, "endpoint": route.provider, "prompt_hash": digest,
                                 "cache_hit": hit, "duration_ms": (perf_counter() - started) * 1000,
                                 "usage": usage, "output_limit": limit})
            if self.progress is not None:
                self.progress(self.secrets.clean(self.metrics[-1]))
            if response["choices"][0].get("finish_reason") == "length":
                raise StructuredOutputError(f"{node}: output token limit reached; response truncated")
            try:
                stage = "parse"
                content = response["choices"][0]["message"]["content"]
                obj = parse_json_object(content)
                stage = "schema"
                parsed = output_model.model_validate(obj)
                if validator is not None:
                    stage = "semantic"
                    parsed = validator(parsed)
                return parsed
            except (KeyError, IndexError, TypeError, ValueError, SyntaxError, ValidationError) as exc:
                # Do not echo invalid model output or input into logs/errors.
                if isinstance(exc, ValidationError):
                    correction = canonical([{"loc": list(item["loc"]), "type": item["type"]} for item in exc.errors(include_input=False)])
                    correction += " Allowed top-level keys: " + canonical(list(output_model.model_fields)) + "; remove all other keys."
                elif stage == "parse":
                    correction = f"Invalid JSON response ({type(exc).__name__}); return a JSON object only"
                else:
                    correction = re.sub(r"0x[0-9a-fA-F]+", "0xADDRESS", self.secrets.text(str(exc)))[:1000]
                correction = "Previous response failed validation. Return corrected JSON only. " + correction
                attempt += 1
                remaining = None
        raise StructuredOutputError(f"{node}: structured output invalid after {retries + 1} attempts")
