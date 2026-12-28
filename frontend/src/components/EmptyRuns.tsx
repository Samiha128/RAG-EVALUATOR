import { Link } from "react-router";

export function EmptyRuns() {
  return (
    <div className="empty">
      <h2>No finished run yet</h2>
      <p>The demo documents and questions are ready. Mock mode needs no API key.</p>
      <Link className="button primary" to="/new">
        Start a run
      </Link>
    </div>
  );
}
