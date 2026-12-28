import logging
from pathlib import Path

from ..evaluation import EvalReport

log = logging.getLogger(__name__)


class ReportStore:
    """One JSON file per finished run, in the same folder and format as the CLI.

    The only class to replace when the reports move to Postgres.
    """

    def __init__(self, folder: Path):
        self._folder = folder

    def save(self, run_id: str, report: EvalReport) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        # Written under another name first, so nobody can read half a report.
        temporary = self._folder / f"{run_id}.tmp"
        temporary.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(self._folder / f"{run_id}.json")

    def load(self, run_id: str) -> EvalReport | None:
        path = self._folder / f"{run_id}.json"
        if not path.is_file():
            return None
        return EvalReport.model_validate_json(path.read_text(encoding="utf-8"))

    def load_all(self) -> dict[str, EvalReport]:
        reports = {}
        for path in self._folder.glob("*.json"):
            try:
                reports[path.stem] = self.load(path.stem)
            except ValueError:  # one damaged file must not hide all the others
                log.warning("not a report, ignored: %s", path)
        return reports
