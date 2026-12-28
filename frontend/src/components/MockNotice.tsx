import type { FinishedRun } from "../api/types";
import { usesMock } from "../domain/format";

export function MockNotice({ runs }: { runs: FinishedRun[] }) {
  if (!runs.some((r) => usesMock(r.report.config))) return null;
  return (
    <p className="notice" role="note">
      <strong>Mock scores.</strong> They prove that the program works. They say nothing about the
      real quality of a model.
    </p>
  );
}
