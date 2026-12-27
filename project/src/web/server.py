"""Loopback review desk. Model calls require explicit opt-in."""
import argparse
import gzip
import hashlib
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from subprocess import CalledProcessError
from pathlib import Path
from urllib.parse import unquote, urlsplit, parse_qs
from threading import Lock, BoundedSemaphore
from time import perf_counter

from ..agent.proof import proof_checks, validate_numeric_proof
from ..agent.llm_client import ClientError, canonical, parse_json_object
from ..config import WORKSPACE_ROOT, load_config
from ..schemas import ChartSpec
from ..tools.bm25_indexer import BM25Indexer
from ..data_loader.fetch_readonly_manual import assert_repo_untouched, read_file_at_commit
from ..agent.sandbox_ext import run_math_sandbox
from .study import LESSONS, explain
from ..review import live_review
from uuid import uuid4


ROOT = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def sandbox_proof(output):
    proof = parse_json_object(output.result_block or "")
    validate_numeric_proof(proof)
    return proof


class ReviewDesk:
    def __init__(self, *, live=False, sandbox=run_math_sandbox):
        self.config = load_config()
        self.live = live and os.environ.get("BME_AUDIT_OFFLINE") != "1"
        # Only the records rendered by the UI. No dependency on the development repository.
        with gzip.open(WORKSPACE_ROOT / "results" / "web_replay.json.gz", "rt", encoding="utf-8") as stream:
            replay = json.load(stream)
        self._samples = replay["samples"]
        self._experiments = replay["experiments"]
        self._recipes = replay["recipes"]
        self._reviews = {}
        self._review_lock = Lock()
        self.sandbox = sandbox
        self._manual_index = None
        self._manual_lock = Lock()
        self._probe_slots = BoundedSemaphore(self.config.web.probe_max_concurrent)
        self._manual_revision = None

    def samples(self):
        return [data["metadata"] for data in self._samples.values()] + [
            data["metadata"] for data, _ in self._reviews.copy().values()]

    def sample(self, sample_id):
        if sample_id in self._samples:
            return self._samples[sample_id]
        return self._reviews[sample_id][0]

    def review(self, request):
        if set(request) != {"text", "preceding"} or not request["text"].strip():
            return 400, {"error": "请填写待审小节。"}
        if not self._review_lock.acquire(blocking=False):
            return 429, {"error": "已有审校任务正在运行。"}
        try:
            key = "live-" + uuid4().hex
            title = request["text"].strip().splitlines()[0].lstrip("# ")[:80] or "待审小节"
            data, scripts = live_review(key, title, request["text"], request["preceding"])
            data["metadata"]["live"] = True
            data["preceding"] = request["preceding"]
            self._reviews[key] = data, scripts
            return 200, self.sample(key)["metadata"]
        except (ClientError, RuntimeError, ValueError, OSError):
            return 503, {"error": "审校未完成，请检查 project/.env、模型配置和网络。"}
        finally:
            self._review_lock.release()

    def edition(self, sample_id):
        """Only expand exported samples at their recorded revision. Never mix in HEAD."""
        data = self.sample(sample_id)
        row = data["metadata"]
        if row.get("live") or row.get("section_only"):
            return dict(data, chapter=None)
        try:
            chapter = read_file_at_commit(self.config.manual_path, row["source_revision"],
                                          row["chapter_file"]).lstrip("\ufeff")
        except (FileNotFoundError, CalledProcessError, UnicodeError):
            return dict(data, chapter=None)
        lines = chapter.splitlines()
        start, end = row["source_line_start"] - 1, row["source_line_end"]
        if not 0 <= start < end <= len(lines):
            return dict(data, chapter=None)
        for p in data["agent"]["paragraphs"]:
            a, b = start + p["line_start"] - 1, start + p["line_end"]
            if not start <= a < b <= end or "\n".join(lines[a:b]).strip() != p["text"].strip():
                return dict(data, chapter=None)
        return dict(data, chapter=chapter)

    def reverify(self, sample_id, claim_id):
        if sample_id in self._samples:
            return self._replay_patch(sample_id, claim_id)
        data, scripts = self._reviews[sample_id]
        claim = next((c for c in data["agent"]["claims"] if c["claim_id"] == claim_id), None)
        if not claim or not claim["patch"] or claim_id not in scripts:
            return 409, {"error": "当前修订没有通过复验的脚本。"}
        status, response = self.probe(sample_id, claim_id, scripts[claim_id])
        if status != 200:
            return status, response
        result = response["result"] or {}
        contradiction, passed, count = proof_checks(result)
        verified = response["status"] == "COMPLETED" and passed and not contradiction and count >= 3
        response.update(status="VERIFIED" if verified else "FAILED", coverage=count)
        return 200, response

    def _replay_patch(self, sample_id, claim_id):
        data = self.sample(sample_id)
        claim = next((c for c in data["agent"]["claims"] if c["claim_id"] == claim_id), None)
        if claim is None or claim["patch"] is None:
            raise KeyError("Claim with patch not found")
        recipe = self._recipes.get(sample_id + ":" + claim_id)
        if not recipe:
            return 409, {"status": "UNAVAILABLE", "message": "This patch has no independently verified sandbox recipe."}
        if (recipe.get("trace_sha256") != digest(data["agent"])
                or recipe.get("patch_sha256") != digest(claim["patch"])
                or recipe.get("code_sha256") != hashlib.sha256(recipe["code"].encode()).hexdigest()):
            return 409, {"status": "FAILED", "message": "Verification recipe integrity mismatch."}
        # Rerun only the bound script, without invoking a model.
        output = self.sandbox(recipe["code"])
        passed, coverage, symbolic = False, 0, False
        try:
            proof = sandbox_proof(output)
            contradiction, checks_passed, coverage = proof_checks(proof)
            symbolic = proof.get("symbolic_equivalence") is True or proof.get("symbolic_applicable") is False
            passed = (output.exit_code == 0 and not output.timed_out and bool(output.var_map_block)
                      and checks_passed and not contradiction and coverage >= 3
                      and digest(proof) == recipe.get("result_sha256"))
        except (ValueError, TypeError):
            proof = None
        paragraph = next(p for p in data["agent"]["paragraphs"] if p["pid"] == claim["pid"])
        patch = claim["patch"]
        passed = passed and paragraph["text"].count(patch["old_text"]) == 1
        return 200, {"status": "VERIFIED" if passed else "FAILED", "sample_id": sample_id,
            "claim_id": claim_id, "duration_ms": output.duration_ms, "exit_code": output.exit_code,
            "timed_out": output.timed_out, "stdout": output.raw_stdout, "stderr": output.stderr,
            "coverage": coverage, "symbolic_check": symbolic, "result": proof,
            "recipe_origin": recipe.get("origin", "agent_patch_recheck"),
            "patched_paragraph": paragraph["text"].replace(patch["old_text"], patch["new_text"], 1) if passed else None}

    def manual_index(self):
        """HEAD browsing is isolated from the Agent's parent-version context."""
        with self._manual_lock:
            if self._manual_index is None:
                snapshot = assert_repo_untouched(self.config.manual_path)
                self._manual_index = BM25Indexer(self.config.manual_path / self.config.manual_chapters_dir)
                self._manual_revision = snapshot["head"]
        return self._manual_index

    def manual_chapters(self):
        index = self.manual_index()
        chapters = {}
        for filename, chunk in index.documents:
            key = filename.split("/")[0]
            row = chapters.setdefault(key, {"id": key, "title": key, "files": [], "paragraph_count": 0})
            if filename not in row["files"]:
                row["files"].append(filename)
            row["paragraph_count"] += 1
            if row["title"] == key and chunk.text.startswith("#"):
                row["title"] = chunk.text.splitlines()[0].lstrip("# ")
        return {"chapters": list(chapters.values()), "index": {
            "chapter_count": index.chapter_count, "paragraph_count": index.paragraph_count,
            "markdown_files": len(index.files), "revision": self._manual_revision,
            "scope": "HEAD_READ_ONLY_VIEWER"}}

    def manual_search(self, query):
        if not isinstance(query, str) or not query.strip() or len(query) > self.config.web.manual_query_max_chars:
            raise ValueError("Invalid search query")
        started = perf_counter()
        hits = self.manual_index().search(query, top_k=self.config.web.manual_search_top_k)
        return {"query": query, "hits": [vars(hit) for hit in hits],
                "duration_ms": (perf_counter() - started)*1000, "scope": "HEAD_READ_ONLY_VIEWER", "llm_calls": 0}

    def manual_chapter(self, filename):
        index = self.manual_index()
        chunks = [chunk.model_dump() for name, chunk in index.documents if name == filename]
        if not chunks:
            raise KeyError("Unknown chapter file")
        return {"chapter_file": filename, "paragraphs": chunks,
                "revision": self._manual_revision, "scope": "HEAD_READ_ONLY_VIEWER"}

    def probe(self, sample_id, claim_id, code):
        data = self.sample(sample_id)
        if not any(c["claim_id"] == claim_id for c in data["agent"]["claims"]):
            raise KeyError("Unknown claim")
        if not isinstance(code, str) or not code.strip() or len(code) > self.config.sandbox_max_code_chars:
            raise ValueError("Invalid probe code")
        if not self._probe_slots.acquire(blocking=False):
            return 429, {"status": "BUSY", "message": "本地沙箱正在运行，请稍后重试。"}
        try:
            output = self.sandbox(code)
        finally:
            self._probe_slots.release()
        proof = plot = None
        error = output.stderr
        try:
            if output.exit_code == 0:
                proof = sandbox_proof(output)
                plot = ChartSpec.model_validate(output.plot_data).model_dump() if output.plot_data else None
        except (ValueError, TypeError):
            proof = None
            error += "\nRESULT 或图表格式无效，请保留标准输出标记与数值 checks。"
        return 200, {"status": "COMPLETED" if output.exit_code == 0 and proof else "FAILED",
            "sample_id": sample_id, "claim_id": claim_id, "duration_ms": output.duration_ms,
            "exit_code": output.exit_code, "timed_out": output.timed_out, "result": proof,
            "plot_data": plot, "var_map_block": output.var_map_block,
            "stdout": output.raw_stdout, "stderr": error, "llm_calls": 0,
            "notice": "现场实验仅展示本次计算，不改写原审计结论或补丁复验状态。"}

    def request_limit(self, path):
        web = self.config.web
        return web.probe_max_request_bytes if path in {"/api/sandbox/probe", "/api/review"} else web.max_request_bytes

    def dispatch(self, method, path, body=b"", *, origin=None, host=None):
        """Pure routing entry point also exercised by offline API tests."""
        try:
            parsed_url = urlsplit(path)
            query = parse_qs(parsed_url.query, keep_blank_values=True, errors="strict")
            path = unquote(parsed_url.path)
            if method == "POST":
                if origin and (not host or urlsplit(origin).netloc != host):
                    return self.json_response(403, {"error": "Origin rejected"})
                if path not in {"/api/reverify_patch", "/api/sandbox/probe", "/api/study/ask", "/api/review"}:
                    return self.json_response(404, {"error": "Route not found"})
                if len(body) > self.request_limit(path):
                    return self.json_response(413, {"error": "Request too large"})
                request = json.loads(body)
                if not isinstance(request, dict) or any(not isinstance(v, str) for v in request.values()):
                    return self.json_response(400, {"error": "请检查输入格式。"})
                if path in {"/api/study/ask", "/api/review"}:
                    if not self.live:
                        return self.json_response(403, {"error": "当前为离线模式。使用 --live 启用模型请求。"})
                    allowed = {f"{name}:{self.config.web.port}" for name in (self.config.web.host, "localhost")}
                    if host not in allowed or origin != "http://" + host or query:
                        return self.json_response(403, {"error": "请从本地学习页发送。"})
                    if path == "/api/review":
                        return self.json_response(*self.review(request))
                    if (set(request) != {"lesson", "question", "previous"}
                            or any(not isinstance(s, str) for s in request.values())
                            or request["lesson"] not in LESSONS or not request["question"].strip()
                            or max(len(request[k]) for k in ("question", "previous")) > self.config.web.manual_query_max_chars):
                        return self.json_response(400, {"error": "请检查所选课程和问题长度。"})
                    return self.json_response(*explain(self.config, request["lesson"],
                                                       request["question"].strip(), request["previous"].strip()))
                keys = {"sample_id", "claim_id", "code"} if path == "/api/sandbox/probe" else {"sample_id", "claim_id"}
                if not isinstance(request, dict) or set(request) != keys:
                    return self.json_response(400, {"error": "Expected sample_id and claim_id only"})
                if any(not isinstance(value, str) for value in request.values()):
                    return self.json_response(400, {"error": "IDs must be strings"})
                execute = self.probe if path == "/api/sandbox/probe" else self.reverify
                return self.json_response(*execute(**request))
            if method != "GET":
                return self.json_response(405, {"error": "Method not allowed"})
            if path == "/api/study":
                return self.json_response(200, {"lessons": LESSONS, "limit": self.config.web.manual_query_max_chars,
                                                "model": self.config.model.primary_model})
            if path == "/api/manual/chapters":
                return self.json_response(200, self.manual_chapters())
            if path in {"/api/manual/search", "/api/manual/chapter"}:
                key = "q" if path.endswith("search") else "path"
                if set(query) != {key} or len(query[key]) != 1:
                    raise ValueError("Expected one query parameter")
                value = self.manual_search(query[key][0]) if key == "q" else self.manual_chapter(query[key][0])
                return self.json_response(200, value)
            if path == "/api/samples":
                return self.json_response(200, self.samples())
            if path == "/api/settings":
                return self.json_response(200, dict(live=self.live, model=self.config.model.primary_model))
            if path == "/api/experiments":
                return self.json_response(200, [r["metadata"] for r in self._experiments.values()])
            if path.startswith("/api/experiments/"):
                record = self._experiments.get(path.removeprefix("/api/experiments/"))
                if record is None:
                    return self.json_response(404, {"error": "没有这份实验记录。"})
                return self.json_response(200, record)
            if path.startswith("/api/edition/"):
                return self.json_response(200, self.edition(path.removeprefix("/api/edition/")))
            if path.startswith("/api/trace/"):
                return self.json_response(200, self.sample(path.removeprefix("/api/trace/")))
            if path.startswith("/api/"):
                return self.json_response(404, {"error": "Route not found"})
            static = ROOT / "static"
            target = (static / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
            if not target.is_relative_to(static.resolve()) or not target.is_file():
                return self.json_response(404, {"error": "File not found"})
            kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            return 200, kind + ("; charset=utf-8" if kind.startswith("text/") or kind.endswith("javascript") else ""), target.read_bytes()
        except (CalledProcessError, RuntimeError, FileNotFoundError):
            return self.json_response(404, {"error": "本机未配置只读手册。"})
        except KeyError:
            return self.json_response(404, {"error": "Sample not found"})
        except (ValueError, TypeError, UnicodeError):
            return self.json_response(400, {"error": "Invalid request or trace data"})

    @staticmethod
    def json_response(status, value):
        return status, "application/json; charset=utf-8", canonical(value).encode("utf-8")


def create_server(desk=None, *, port=None):
    desk = desk or ReviewDesk()
    class Handler(BaseHTTPRequestHandler):
        def process(self):
            try:
                size = int(self.headers.get("Content-Length", "0"))
                limit = desk.request_limit(urlsplit(self.path).path)
                if size < 0 or size > limit:
                    status, kind, output = desk.json_response(413, {"error": "Request too large"})
                else:
                    status, kind, output = desk.dispatch(self.command, self.path,
                        self.rfile.read(size) if self.command == "POST" else b"",
                        origin=self.headers.get("Origin"), host=self.headers.get("Host"))
            except ValueError:
                status, kind, output = desk.json_response(400, {"error": "Invalid content length"})
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(output)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; font-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(output)
        do_GET = do_POST = do_PUT = do_DELETE = process
        def log_message(self, *args):
            pass
    class LocalServer(ThreadingHTTPServer):
        # A single page loads the stylesheets, scripts and KaTeX fonts together.
        request_queue_size = 64

    return LocalServer((desk.config.web.host, desk.config.web.port if port is None else port), Handler)


def main():
    parser = argparse.ArgumentParser(description="Review Agent 本地工作台")
    parser.add_argument("--live", action="store_true", help="允许用户主动发送审校与学习问答请求")
    config = load_config()
    desk = ReviewDesk(live=parser.parse_args().live)
    server = create_server(desk)
    print(f"REVIEW_DESK http://{config.web.host}:{config.web.port} live={desk.live}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
