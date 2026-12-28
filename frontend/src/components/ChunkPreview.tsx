import { useMemo } from "react";
import type { Chunk, TextDocument } from "../api/types";

const MAX_CHARS = 20_000; // a very long document would make the slider slow

/** The document with its chunks coloured. Text that belongs to two chunks is the overlap. */
export function ChunkPreview({ document, chunks }: { document: TextDocument; chunks: Chunk[] }) {
  const segments = useMemo(() => {
    const end = Math.min(document.text.length, MAX_CHARS);
    const visible = chunks.filter((c) => c.start < end);
    const cuts = new Set([0, end]);
    for (const c of visible) {
      cuts.add(c.start);
      cuts.add(Math.min(c.end, end));
    }
    const sorted = [...cuts].sort((a, b) => a - b);
    return sorted.slice(0, -1).map((start, i) => {
      const stop = sorted[i + 1]!;
      const owners = visible.filter((c) => c.start <= start && c.end >= stop);
      return {
        start,
        text: document.text.slice(start, stop),
        starting: visible.filter((c) => c.start === start),
        kind:
          owners.length > 1 ? "overlap" : owners[0] ? `chunk-${owners[0].index % 2}` : undefined,
      };
    });
  }, [document, chunks]);

  return (
    <div className="paper" tabIndex={0} aria-label={`${document.source}, cut in chunks`}>
      {segments.map((s) => (
        <span key={s.start}>
          {s.starting.map((c) => (
            <b key={c.index} className="chunk-tag">
              Chunk {c.index + 1}
            </b>
          ))}
          <span className={s.kind}>{s.text}</span>
        </span>
      ))}
      {document.text.length > MAX_CHARS && (
        <p className="muted">Only the first {MAX_CHARS.toLocaleString("en")} characters are shown.</p>
      )}
    </div>
  );
}
