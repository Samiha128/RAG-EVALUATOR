"""The whole program on the demo data, with a local HTTP server instead of a provider."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from ragscope.cli import main
from ragscope.embeddings import FakeEmbedder

DEMO = Path(__file__).parents[3] / "data" / "demo"


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.endswith("/embeddings"):
            vectors = FakeEmbedder().embed_documents(request["input"])
            data = [{"index": i, "embedding": v} for i, v in enumerate(vectors)]
            body = {"data": data, "usage": {"total_tokens": 7}}
        else:
            prompt = request["messages"][1]["content"]
            if '"claims"' in prompt:
                text = '{"claims": [{"claim": "c", "supported": true}]}'
            elif '"verdict"' in prompt:
                text = '{"reason": "r", "verdict": "partial"}'
            else:
                text = "an answer"
            body = {
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            }
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def provider_url(monkeypatch):
    for name in ("OPENAI_API_KEY", "DATABASE_URL"):
        monkeypatch.setenv(name, "")  # an empty value also stops .env from filling it
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1"
    server.shutdown()
    server.server_close()


def run(config, tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return main(
        ["run", str(path), "--documents", str(DEMO / "documents")]
        + ["--test-set", str(DEMO / "test_set.json"), "--output", str(tmp_path / "out")]
    )


@pytest.mark.parametrize("mode", ["sparse", "dense", "hybrid"])
def test_demo_run(mode, provider_url, tmp_path, capsys):
    config = json.loads((DEMO / f"config.{mode}.json").read_text(encoding="utf-8"))
    config["generation"]["base_url"] = config["judge"]["base_url"] = provider_url
    if mode != "sparse":
        config["embedding"] = {"base_url": provider_url}

    assert run(config, tmp_path) == 0
    [report_file] = (tmp_path / "out").glob("*.json")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    summary, performance = report["summary"], report["performance"]
    assert summary["faithfulness"] == {"average": 1, "scored": 10, "errors": 0}
    assert summary["correctness"] == {"average": 0.5, "scored": 10, "errors": 0}
    assert summary["answer_relevancy"]["scored"] == 9
    assert summary["context_recall"]["scored"] == 9
    assert summary["context_recall"]["average"] > 0
    assert performance["total_seconds"]["average"] > 0
    query_cost = 0 if mode == "sparse" else 7 * 0.02
    expected = (100 * 0.10 + 10 * 0.50 + query_cost) / 1e6
    assert performance["cost_per_question"] == pytest.approx(expected)
    output = capsys.readouterr().out
    assert "context_recall" in output and "unknown" not in output


@pytest.mark.parametrize("mode", ["sparse", "dense", "hybrid"])
def test_mock_run_needs_no_key_and_no_server(mode, monkeypatch, tmp_path, capsys):
    for name in ("OPENAI_API_KEY", "DATABASE_URL"):
        monkeypatch.setenv(name, "")
    config = json.loads((DEMO / f"config.mock-{mode}.json").read_text(encoding="utf-8"))
    assert run(config, tmp_path) == 0
    output = capsys.readouterr().out
    assert "MOCK RUN" in output and "unknown" not in output


def test_missing_key_is_a_clear_error(provider_url, tmp_path, capsys):
    config = json.loads((DEMO / "config.sparse.json").read_text(encoding="utf-8"))
    assert run(config, tmp_path) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err
