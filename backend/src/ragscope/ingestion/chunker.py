import hashlib

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .models import Chunk, Document

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " "]

# A piece is (start_offset_in_document, text). Pieces are contiguous slices of the
# original text (separators are kept), so offsets stay exact.
_Piece = tuple[int, str]


class ChunkConfig(BaseModel):
    """Build-time config: changing any field requires rebuilding the index."""

    model_config = ConfigDict(extra="forbid")  # typos / unknown fields fail loudly

    size: int = 500  # max characters per chunk
    overlap: int = 50  # max characters shared between consecutive chunks
    separators: list[str] = Field(default_factory=lambda: list(DEFAULT_SEPARATORS))
    min_chunk_size: int = 0  # drop chunks shorter than this (after strip); 0 = keep all

    @model_validator(mode="after")
    def _check(self):
        if self.size <= 0:
            raise ValueError("size must be > 0")
        if not 0 <= self.overlap < self.size:
            raise ValueError("overlap must be >= 0 and < size")
        if self.min_chunk_size < 0:
            raise ValueError("min_chunk_size must be >= 0")
        return self


def _chunk_id(source: str, index: int, text: str) -> str:
    return hashlib.sha1(f"{source}:{index}:{text}".encode()).hexdigest()[:12]


def _split(text: str, offset: int, seps: list[str], size: int) -> list[_Piece]:
    """Recursively split `text` into pieces <= size, using the biggest separator first."""
    if len(text) <= size:
        return [(offset, text)]
    sep = next((s for s in seps if s and s in text), None)
    if sep is None:  # nothing left to split on: hard cut (never fails)
        return [(offset + i, text[i : i + size]) for i in range(0, len(text), size)]
    rest = seps[seps.index(sep) + 1 :]
    parts = text.split(sep)
    out: list[_Piece] = []
    pos = 0
    for i, part in enumerate(parts):
        piece = part + sep if i < len(parts) - 1 else part  # keep the separator
        if piece:
            out.extend(_split(piece, offset + pos, rest, size))
        pos += len(piece)
    return out


def _merge(pieces: list[_Piece], size: int, overlap: int) -> list[tuple[int, int, str]]:
    """Greedily pack pieces into chunks <= size, carrying whole pieces as overlap."""
    spans: list[tuple[int, int, str]] = []
    cur: list[_Piece] = []
    cur_len = 0
    fresh = 0  # pieces added since the last emit (avoid emitting overlap-only chunks)

    def emit() -> None:
        start = cur[0][0]
        end = cur[-1][0] + len(cur[-1][1])
        spans.append((start, end, "".join(t for _, t in cur)))

    for p in pieces:
        if cur and cur_len + len(p[1]) > size:
            emit()
            fresh = 0
            while cur and (cur_len > overlap or cur_len + len(p[1]) > size):
                cur_len -= len(cur.pop(0)[1])
        cur.append(p)
        cur_len += len(p[1])
        fresh += 1
    if cur and fresh:
        emit()
    return spans


def chunk_document(doc: Document, cfg: ChunkConfig | None = None) -> list[Chunk]:
    """Recursive chunking: split on paragraphs, then lines, then sentences, then
    words (configurable), and merge small pieces up to `size`."""
    cfg = cfg or ChunkConfig()
    pieces = _split(doc.text, 0, cfg.separators, cfg.size)
    chunks: list[Chunk] = []
    for start, end, raw in _merge(pieces, cfg.size, cfg.overlap):
        text = raw.strip()
        if not text or len(text) < cfg.min_chunk_size:
            continue
        i = len(chunks)
        chunks.append(
            Chunk(
                id=_chunk_id(doc.source, i, text),
                text=text,
                source=doc.source,
                index=i,
                start=start,
                end=end,
            )
        )
    return chunks
