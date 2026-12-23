"""Exercise the application without a model account or external textbooks."""
import json

from ..agent.api_pool import EndpointPool
from ..agent.engine import Client
from ..agent.llm_client import Route
from ..agent.prompts import Selection
from ..config import load_config
from ..web.server import ReviewDesk


def test_offline_workbench(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BME_AUDIT_OFFLINE", "1")
    desk = ReviewDesk()
    for url in ["/", "/learn.html", "/review-room.html", "/api/study", "/api/samples"]:
        assert desk.dispatch("GET", url)[0] == 200
    assert desk.dispatch("POST", "/api/review", b"{}")[0] == 403
    data = desk.sample("example")
    claim, = data["agent"]["claims"]
    assert claim["final_verdict"] == "ERROR"
    assert claim["patch"]["reverify_status"] == "VERIFIED"
    assert data["baseline"]["claims"][0]["final_verdict"] == "NEEDS_HUMAN"
    status, result = desk.reverify("example", claim["claim_id"])
    assert status == 200 and result["status"] == "VERIFIED" and result["coverage"] == 3


def test_role_settings(tmp_path):
    bodies = []

    def transport(url, *, body, **kwargs):
        bodies.append(body)
        return json.dumps({"choices": [{"message": {"content": '{"claims":[]}'}}]}).encode()

    route = Route("test", load_config().model.primary_model, "https://example.invalid")
    client = Client("live", env={}, cache_path=tmp_path / "cache.jsonl",
                    pool=EndpointPool([route]), transport=transport)
    for node in ("baseline", "decomposer", "executor", "auditor"):
        client.complete(node, node, {}, Selection)
    assert [b["thinking"]["type"] for b in bodies] == ["disabled", "enabled", "enabled", "disabled"]
    assert all(b["temperature"] == 0 and b["model"] == route.model for b in bodies)
