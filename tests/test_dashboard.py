import json
import sys
import threading
import time
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path

import pytest

from enricher.dashboard import Dashboard, make_server

FAKE_RUN = """
import json, sys
out = sys.argv[sys.argv.index("--out") + 1]
domains = sys.argv[1:sys.argv.index("--out")]
print("Enriching", *domains, flush=True)
json.dump([{"domain": d, "status": "ok"} for d in domains], open(out, "w"))
"""


@pytest.fixture
def app(tmp_path: Path) -> Dashboard:
    (tmp_path / "output.json").write_text(json.dumps([{"domain": "old.co", "status": "ok"}]))
    script = tmp_path / "fake.py"
    script.write_text(FAKE_RUN)
    return Dashboard(tmp_path, command=[sys.executable, str(script)])


@pytest.fixture
def port(app: Dashboard) -> Iterator[int]:
    server = make_server(app, 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_port
    server.shutdown()


def call(port: int, method: str, path: str, body: str = "", **headers: str) -> tuple[int, str]:
    connection = HTTPConnection("127.0.0.1", port, timeout=10)
    connection.request(method, path, body or None, headers)
    response = connection.getresponse()
    return response.status, response.read().decode()


def post(port: int, domains: list[str], **extra: str) -> tuple[int, dict]:
    headers = {"Content-Type": "application/json", "X-Dashboard": "1"} | extra
    status, body = call(port, "POST", "/api/run", json.dumps({"domains": domains}), **headers)
    return status, json.loads(body)


def wait(app: Dashboard) -> None:
    for _ in range(100):
        if not app.running():
            return
        time.sleep(0.05)
    raise AssertionError("run did not finish")


def test_page_and_state_are_served(port: int) -> None:
    status, page = call(port, "GET", "/")
    assert status == 200 and "<html" in page
    state = json.loads(call(port, "GET", "/api/state")[1])
    assert [r["domain"] for r in state["records"]] == ["old.co"]
    assert state["running"] is False


def test_run_adds_results_and_keeps_earlier_ones(app: Dashboard, port: int) -> None:
    assert post(port, ["https://www.New.com/x"])[0] == 202
    wait(app)
    state = app.state()
    assert [r["domain"] for r in state["records"]] == ["old.co", "new.com"]
    assert any("Enriching new.com" in line for line in state["log"])
    assert json.loads((app.root / "output.json").read_text())[0]["domain"] == "old.co"
    post(port, ["two.com"])
    wait(app)
    assert [r["domain"] for r in app.state()["records"]] == ["old.co", "new.com", "two.com"]


def test_bad_domains_are_refused(port: int) -> None:
    status, body = post(port, ["--out", "not a domain"])
    assert status == 400 and "domain" in body["error"]


def test_other_websites_cannot_start_a_run(app: Dashboard, port: int) -> None:
    assert post(port, ["a.com"], Origin="https://evil.example")[0] == 403
    assert post(port, ["a.com"], Host="evil.example")[0] == 403
    assert call(port, "POST", "/api/run", '{"domains":["a.com"]}')[0] == 403
    assert app.state()["log"] == []


def test_keys_are_never_in_the_state(app: Dashboard) -> None:
    (app.root / ".env").write_text("GROQ_API_KEY=gsk_secret123\n")
    state = json.dumps(app.state())
    assert "gsk_secret123" not in state and app.state()["keys"]["groq"] is True
