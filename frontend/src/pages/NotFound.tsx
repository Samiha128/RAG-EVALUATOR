import { Link } from "react-router";

export function NotFound() {
  return (
    <main className="page">
      <h1>This run is not here</h1>
      <p>The address is wrong, or its file was removed from the reports folder.</p>
      <p>
        <Link to="/runs">See all runs</Link>
      </p>
    </main>
  );
}
