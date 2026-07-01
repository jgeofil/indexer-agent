"""Document parsers for common text formats."""

from pathlib import Path
from typing import BinaryIO


class DocumentParser:
    """Parse common document formats into plain text."""

    SUPPORTED = {".txt", ".md", ".markdown", ".pdf", ".docx", ".html", ".htm"}

    def parse(self, file_path: Path | BinaryIO, mime_type: str | None = None) -> str:
        """Parse a file path or binary stream into plain text."""
        path = Path(file_path) if isinstance(file_path, (str, Path)) else None
        suffix = path.suffix.lower() if path else ""

        if suffix == ".pdf":
            return self._parse_pdf(file_path)
        if suffix == ".docx":
            return self._parse_docx(file_path)
        if suffix in (".html", ".htm"):
            return self._parse_html(file_path)

        # Default: treat as plain text / markdown
        if hasattr(file_path, "read"):
            data = file_path.read()
            if isinstance(data, bytes):
                return data.decode("utf-8", errors="ignore")
            return data
        return Path(file_path).read_text(encoding="utf-8", errors="ignore")

    def _parse_pdf(self, path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    def _parse_docx(self, path: Path) -> str:
        import docx2txt

        return docx2txt.process(path)

    def _parse_html(self, path: Path) -> str:
        from bs4 import BeautifulSoup

        html = Path(path).read_text(encoding="utf-8", errors="ignore")
        return BeautifulSoup(html, "html.parser").get_text(separator="\n")
