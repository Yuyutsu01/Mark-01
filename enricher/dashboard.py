"""A local, terminal-style dashboard over the results, with live runs.

  python -m enricher.dashboard          # then open http://127.0.0.1:8765

It listens on this computer only and never sends the API keys to the page.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from dotenv import dotenv_values

from enricher.cli import parse_domains
from enricher.metrics import read_jsonl
from enricher.rules import current_version, load_version

PAGE = Path(__file__).with_name("dashboard.html")
MAX_LOG_LINES = 500
MAX_DOMAINS = 10
MAX_BODY = 10_000


def _records(path: Path) -> list[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


class Dashboard:
    def __init__(self, root: Path, command: list[str] | None = None) -> None:
        self.root = root
        self.command = command or [sys.executable, "-m", "enricher", "--verbose"]
        self.output = root / "output.json"
        self.store = root / "metrics" / "dashboard_records.json"
        self.current = root / "metrics" / "dashboard_run.json"
        self.log: list[str] = []
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def records(self) -> list[dict]:
        """One record per domain: the newest file wins, the order stays stable."""
        files = [p for p in (self.output, self.store, self.current) if p.exists()]
        loaded = {path: _records(path) for path in files}
        order = dict.fromkeys(r["domain"] for path in files for r in loaded[path])
        newest: dict[str, dict] = {}
        for path in sorted(files, key=lambda p: p.stat().st_mtime_ns):
            newest.update({r["domain"]: r for r in loaded[path]})
        return [newest[domain] for domain in order]

    def _keys(self) -> dict[str, bool]:
        saved = dotenv_values(self.root / ".env")
        return {name: bool(os.getenv(f"{name.upper()}_API_KEY") or saved.get(f"{name.upper()}_API_KEY"))
                for name in ("groq", "tavily")}

    def state(self) -> dict[str, Any]:
        try:
            version = current_version(self.root / "prompts")
            rules = load_version(version, self.root / "prompts").rules
        except (OSError, ValueError, KeyError):
            version, rules = "v001", []
        metrics = self.root / "metrics"
        return {
            "records": self.records(), "running": self.running(), "log": list(self.log),
            "keys": self._keys(), "version": version, "rules": rules,
            "runs": read_jsonl(metrics / "runs.jsonl")[-50:],
            "evals": read_jsonl(metrics / "evals.jsonl")[-50:],
        }

    def start(self, raw: list[str]) -> tuple[int, dict]:
        domains = parse_domains(raw)[:MAX_DOMAINS]  # also rejects option-like input
        if not domains:
            return 400, {"error": "no valid domain given"}
        with self._lock:
            if self.running():
                return 409, {"error": "a run is already in progress"}
            self.current.parent.mkdir(parents=True, exist_ok=True)
            self.current.unlink(missing_ok=True)
            self.log = [f"$ enricher {' '.join(domains)}"]
            self._thread = threading.Thread(target=self._run, args=(domains,), daemon=True)
            self._thread.start()
        return 202, {"started": domains}

    def _run(self, domains: list[str]) -> None:
        try:
            self._process = subprocess.Popen(
                [*self.command, *domains, "--out", str(self.current)], cwd=self.root,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", env={**os.environ, "PYTHONUNBUFFERED": "1",
                                       "PYTHONIOENCODING": "utf-8"})
            assert self._process.stdout is not None
            for line in self._process.stdout:
                self.log = [*self.log, line.rstrip()][-MAX_LOG_LINES:]
            code = self._process.wait()
            self.log = [*self.log, f"[run finished, exit {code}]"]
        except OSError as exc:
            self.log = [*self.log, f"[could not start the run: {exc}]"]
        records = self.records()
        if records:
            self.store.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")

    def stop(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.terminate()


def make_server(app: Dashboard, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, data: dict) -> None:
            self._send(status, json.dumps(data).encode())

        def _local(self) -> bool:
            """Refuse requests aimed here by another website (rebinding, forged posts)."""
            host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
            origin = self.headers.get("Origin")
            own = f"http://{self.headers.get('Host')}"
            return host in ("127.0.0.1", "localhost") and (origin is None or origin == own)

        def do_GET(self) -> None:
            if not self._local():
                return self._json(403, {"error": "local requests only"})
            if self.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html")
            if self.path == "/api/state":
                return self._json(200, app.state())
            self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(length, MAX_BODY))
            if not self._local() or self.headers.get("X-Dashboard") != "1":
                return self._json(403, {"error": "local requests only"})
            if self.path == "/api/stop":
                app.stop()
                return self._json(200, {"stopped": True})
            if self.path != "/api/run":
                return self._json(404, {"error": "not found"})
            try:
                domains = [str(d) for d in json.loads(body)["domains"]]
            except (ValueError, KeyError, TypeError):
                return self._json(400, {"error": "expected a list of domains"})
            self._json(*app.start(domains))

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="enricher.dashboard")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    app = Dashboard(Path.cwd())
    server = make_server(app, args.port)
    print(f"Dashboard on http://127.0.0.1:{server.server_port}  (Ctrl+C to quit)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
