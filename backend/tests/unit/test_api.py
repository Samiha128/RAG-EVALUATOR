import time

import pytest
from fastapi.testclient import TestClient

from ragscope.api import app as api
from ragscope.api import jobs as jobs_module
from ragscope.api.jobs import Jobs
from ragscope.api.store import ReportStore

client = TestClient(api.app)

MOCK = {"provider": "mock", "model": "mock"}
CONFIG = {
    "name": "from the api",
    "retrieval": {"mode": "sparse"},
    "generation": MOCK,
    "judge": MOCK,
}


@pytest.fixture(autouse=True)
def reports(tmp_path, monkeypatch):
    """Never the real reports folder, never the real database."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(api, "jobs", Jobs(ReportStore(tmp_path)))
    return tmp_path


def start(**changes):
    body = {**client.get("/api/demo-dataset").json(), "config": CONFIG, **changes}
    return client.post("/api/runs", json=body)


def wait(run_id: str) -> dict:
    for _ in range(500):
        run = client.get(f"/api/runs/{run_id}").json()
        if run["status"] != "running":
            return run
        time.sleep(0.01)
    raise AssertionError("the run never finished")


def preview(chunking: dict):
    documents = client.get("/api/demo-dataset").json()["documents"]
    return client.post("/api/chunks/preview", json={"documents": documents, "chunking": chunking})


def test_demo_dataset():
    data = client.get("/api/demo-dataset").json()
    assert [d["source"] for d in data["documents"]] == [
        "customer_support.txt",
        "hr_guide.txt",
        "it_security_policy.txt",
    ]
    assert len(data["test_set"]["test_cases"]) == 10


def test_preview_cuts_every_document():
    response = preview({"size": 500, "overlap": 50})
    assert response.status_code == 200
    assert len(response.json()) == 12


def test_a_wrong_config_is_refused_with_the_reason():
    response = preview({"size": 100, "overlap": 100})
    assert response.status_code == 422
    assert "overlap must be >= 0 and < size" in response.text


def test_a_run_goes_from_started_to_saved(reports):
    response = start()
    assert response.status_code == 202
    assert response.json()["status"] == "running"

    run = wait(response.json()["id"])
    assert run["status"] == "done"
    assert run["report"]["summary"]["context_recall"]["average"] == pytest.approx(8 / 9)
    assert [p.stem for p in reports.iterdir()] == [run["id"]]

    # After a restart only the files are left.
    api.jobs = Jobs(ReportStore(reports))
    assert client.get("/api/runs").json() == [run]


def test_progress_is_visible_while_running(monkeypatch):
    def slow(*args, on_progress):
        on_progress("answering 4/10")
        time.sleep(0.3)
        raise ValueError("stopped")

    monkeypatch.setattr(jobs_module, "run_evaluation", slow)
    run_id = start().json()["id"]
    time.sleep(0.1)
    assert client.get(f"/api/runs/{run_id}").json()["progress"] == "answering 4/10"
    assert client.get("/api/runs").json()[0]["id"] == run_id
    wait(run_id)


def test_the_index_is_kept_for_the_next_run():
    graph = {**CONFIG, "embedding": MOCK, "extraction": MOCK, "retrieval": {"mode": "graph"}}
    first, second = (wait(start(config=graph).json()["id"]) for _ in range(2))
    assert not first["report"]["index"]["reused"]
    assert second["report"]["index"]["reused"]  # the graph model is not paid twice


def test_a_failed_run_says_why():
    documents = [{"source": "other.txt", "text": "Nothing about the questions."}]
    run = wait(start(documents=documents).json()["id"])
    assert run["status"] == "failed"
    assert "not found in the documents" in run["error"]


def test_a_bug_does_not_leave_the_run_running(monkeypatch):
    def broken(*args, **kwargs):
        raise KeyError("secret detail")

    monkeypatch.setattr(jobs_module, "run_evaluation", broken)
    run = wait(start().json()["id"])
    assert run["status"] == "failed"
    assert "secret detail" not in run["error"]


def test_an_api_key_in_the_config_is_refused():
    response = start(config={**CONFIG, "generation": {**MOCK, "api_key": "x"}})
    assert response.status_code == 422


def test_unknown_and_dangerous_ids(reports):
    (reports.parent / "outside.json").write_text("{}")
    assert client.get("/api/runs/unknown").status_code == 404
    assert client.get("/api/runs/..%5Coutside").status_code == 422


def test_a_damaged_file_does_not_hide_the_other_runs(reports):
    run = wait(start().json()["id"])
    (reports / "damaged.json").write_text("{")
    assert [r["id"] for r in client.get("/api/runs").json()] == [run["id"]]
