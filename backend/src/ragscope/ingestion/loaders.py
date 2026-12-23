from pathlib import Path

from .models import Document


def load_txt(path: str | Path) -> Document:
    """Load a UTF-8 text file. Fails loudly on bad encoding instead of
    silently corrupting text (garbage in => garbage metrics)."""
    p = Path(path)
    if p.suffix.lower() != ".txt":
        raise ValueError(f"unsupported file type: {p.suffix!r} (v1 supports .txt only)")
    return Document(text=p.read_text(encoding="utf-8"), source=p.name)
