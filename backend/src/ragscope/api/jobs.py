import logging
import os
from datetime import UTC, datetime
from threading import Lock, Thread
from uuid import uuid4

import psycopg

from ..evaluation import EvalReport, run_evaluation
from ..provider_api import ProviderError
from ..retrieval import VectorStore, open_store
from .schemas import NewRun, Run
from .store import ReportStore

log = logging.getLogger(__name__)


def _finished(run_id: str, report: EvalReport) -> Run:
    return Run(id=run_id, name=report.config.name, status="done", report=report)


class Jobs:
    """Runs evaluations in the background, because they last longer than a request can wait.

    Runs that are not finished, or that failed, live in memory: a restart forgets them.
    """

    def __init__(self, reports: ReportStore):
        self._reports = reports
        self._store: VectorStore | None = None
        self._runs: dict[str, Run] = {}
        self._lock = Lock()  # protects _runs, used by several threads
        self._turn = Lock()  # one evaluation at a time: two together would distort the latency

    def start(self, new: NewRun) -> Run:
        """Returns immediately. The work continues in a thread."""
        run_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S-%f}-{uuid4().hex[:8]}"
        run = Run(id=run_id, name=new.config.name, status="running", progress="waiting")
        self._update(run)
        Thread(target=self._work, args=(run, new), daemon=True).start()
        return run

    def get(self, run_id: str) -> Run | None:
        with self._lock:
            run = self._runs.get(run_id)
        if run:
            return run
        report = self._reports.load(run_id)
        return _finished(run_id, report) if report else None

    def list_all(self) -> list[Run]:
        """Newest first: ids start with the date."""
        with self._lock:
            runs = dict(self._runs)
        # Read after, so that a run finishing right now is in one of the two.
        runs |= {i: _finished(i, report) for i, report in self._reports.load_all().items()}
        return sorted(runs.values(), key=lambda run: run.id, reverse=True)

    def _update(self, run: Run) -> None:
        with self._lock:
            self._runs[run.id] = run

    def _work(self, run: Run, new: NewRun) -> None:
        def progress(message: str) -> None:
            self._update(run.model_copy(update={"progress": message}))

        try:
            with self._turn:
                report = run_evaluation(
                    new.config,
                    new.documents,
                    new.test_set,
                    self._indexes(),
                    on_progress=progress,
                )
            self._reports.save(run.id, report)
        except (ValueError, OSError, ProviderError, psycopg.Error) as e:
            self._fail(run, str(e))
        except Exception:  # a bug: without this, the run would stay "running" forever
            log.exception("run %s failed", run.id)
            self._fail(run, "Unexpected error. The details are in the server log.")
        else:
            with self._lock:
                del self._runs[run.id]  # from now on it is read from the reports

    def _indexes(self) -> VectorStore:
        """The same store for every run, so that an index is built only once even when
        there is no database."""
        if self._store is None:
            self._store = open_store(os.environ.get("DATABASE_URL"))
        return self._store

    def _fail(self, run: Run, error: str) -> None:
        self._update(run.model_copy(update={"status": "failed", "progress": "", "error": error}))
