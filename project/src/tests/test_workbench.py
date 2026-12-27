"""Exercise the application without a model account or external textbooks."""
import json

from ..agent.api_pool import EndpointPool
from ..agent.engine import Client
from ..agent.llm_client import Route
from ..agent.prompts import Selection
from ..config import load_config
from ..web.server import ReviewDesk
from ..review import offline_example


def test_offline_workbench(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BME_AUDIT_OFFLINE", "1")
    desk = ReviewDesk()
    for url in ["/", "/chapter.html", "/replay.html", "/learn.html", "/review-room.html",
                "/api/study", "/api/samples"]:
        assert desk.dispatch("GET", url)[0] == 200
    assert desk.dispatch("POST", "/api/review", b"{}")[0] == 403
    assert desk.dispatch("POST", "/api/study/ask", b"{}")[0] == 403
    data, scripts = offline_example()
    claim, = data["agent"]["claims"]
    assert claim["final_verdict"] == "ERROR"
    assert claim["patch"]["reverify_status"] == "VERIFIED"
    assert data["baseline"]["claims"][0]["final_verdict"] == "NEEDS_HUMAN"
    assert claim["claim_id"] in scripts
    for key, cid, coverage in [("dev_pos_05_c376ac7", "C04", 4), ("demo_bme_011", "C01", 3)]:
        status, result = desk.reverify(key, cid)
        assert status == 200 and result["status"] == "VERIFIED" and result["coverage"] == coverage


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


def test_offline_replay(monkeypatch):
    monkeypatch.setenv("BME_AUDIT_OFFLINE", "1")
    desk = ReviewDesk(live=True)
    assert not desk.live

    def get(path):
        status, _, body = desk.dispatch("GET", "/api/" + path)
        assert status == 200
        return json.loads(body)

    lessons = get("study")["lessons"]
    assert len(lessons) == 8
    assert {row["sample_id"] for row in get("samples")} == set(lessons)
    for key, lesson in lessons.items():
        data = get("trace/" + key)
        assert data["metadata"]["sample_id"] == data["agent"]["section_id"] == key
        assert lesson["focus"] in {p["pid"] for p in data["agent"]["paragraphs"]}
    assert get("edition/demo_bme_011")["chapter"] is None
    for key, cid, expected, rounds in [("dev_pos_05_c376ac7", "C04", "ERROR", 1),
                                        ("dev_neg_01", "C03", "VERIFIED", 2)]:
        trace = get("trace/" + key)["agent"]
        claim = next(c for c in trace["claims"] if c["claim_id"] == cid)
        assert claim["final_verdict"] == expected and len(claim["ledger_rounds"]) == rounds

    runs = {r["id"]: r for r in get("experiments")}
    assert len(runs) == 77
    assert runs["bme-section_043"]["pair"] == "bme-section_044"
    for key, meta in runs.items():
        record = get("experiments/" + key)
        assert record["metadata"] == meta
        assert len(record["trace"]["claims"]) == meta["count"]
        if meta["pair"]:
            assert runs[meta["pair"]]["pair"] == key
    assert desk.dispatch("GET", "/api/experiments/unknown")[0] == 404
