"""Split policy documents into retrievable chunks.

Policies are Markdown with one ``#`` title and ``##`` sections. The section is
the retrieval unit: each answers one question, and a fixed-size split would cut
rules in half.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

TITLE_PREFIX = "# "
SECTION_PREFIX = "## "
# Section title for text before the first section heading.
INTRODUCTION_SECTION = "Overview"

# Fixed namespace: a chunk keeps its id across re-ingests.
_CHUNK_ID_NAMESPACE = uuid.UUID("6f1a1f0e-5b7c-4f0a-9a57-2c1d9c1f4b10")


@dataclass(frozen=True, slots=True)
class PolicyChunk:
    chunk_id: str
    tenant_id: str
    document_title: str
    section_title: str
    text: str
    # Path relative to the tenant's policy folder.
    source: str

    @property
    def embedding_text(self) -> str:
        """The section prefixed with its titles, so a body that says "it" names its subject."""
        return f"{self.document_title} - {self.section_title}\n{self.text}"


class PolicyDocumentError(ValueError):
    """A policy file does not follow the expected structure."""


def chunk_document(
    markdown: str, *, tenant_id: str, source: str, max_chars: int
) -> list[PolicyChunk]:
    """Split one policy document into chunks, one or more per section."""
    document_title, sections = _parse_sections(markdown, source)

    chunks: list[PolicyChunk] = []
    for section_title, body in sections:
        for part in _split_long_text(body, max_chars):
            index = len(chunks)
            chunks.append(
                PolicyChunk(
                    chunk_id=str(uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{tenant_id}/{source}#{index}")),
                    tenant_id=tenant_id,
                    document_title=document_title,
                    section_title=section_title,
                    text=part,
                    source=source,
                )
            )
    if not chunks:
        raise PolicyDocumentError(f"{source}: document has no content")
    return chunks


def load_tenant_chunks(policies_dir: Path, tenant_id: str, *, max_chars: int) -> list[PolicyChunk]:
    """Chunk every Markdown file in ``policies_dir/<tenant_id>``."""
    tenant_dir = policies_dir / tenant_id
    if not tenant_dir.is_dir():
        return []

    chunks: list[PolicyChunk] = []
    for path in sorted(tenant_dir.glob("*.md")):
        chunks.extend(
            chunk_document(
                path.read_text(encoding="utf-8"),
                tenant_id=tenant_id,
                source=path.name,
                max_chars=max_chars,
            )
        )
    return chunks


def _parse_sections(markdown: str, source: str) -> tuple[str, list[tuple[str, str]]]:
    document_title: str | None = None
    sections: list[tuple[str, list[str]]] = []
    current_lines: list[str] = []
    current_title = INTRODUCTION_SECTION

    def close_section() -> None:
        if any(line.strip() for line in current_lines):
            sections.append((current_title, list(current_lines)))
        current_lines.clear()

    for line in markdown.splitlines():
        if line.startswith(SECTION_PREFIX):
            close_section()
            current_title = line[len(SECTION_PREFIX) :].strip()
        elif line.startswith(TITLE_PREFIX) and document_title is None:
            document_title = line[len(TITLE_PREFIX) :].strip()
        else:
            current_lines.append(line)
    close_section()

    if not document_title:
        raise PolicyDocumentError(f"{source}: missing a '{TITLE_PREFIX.strip()}' title line")
    return document_title, [(title, "\n".join(lines).strip()) for title, lines in sections]


def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Pack whole paragraphs into parts of at most ``max_chars``.

    A paragraph longer than the limit is kept whole: cutting inside it could
    separate a rule from its exception.
    """
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    current: list[str] = []
    current_length = 0
    for paragraph in (p.strip() for p in text.split("\n\n") if p.strip()):
        separator = 2 if current else 0
        if current and current_length + separator + len(paragraph) > max_chars:
            parts.append("\n\n".join(current))
            current, current_length = [], 0
            separator = 0
        current.append(paragraph)
        current_length += separator + len(paragraph)
    if current:
        parts.append("\n\n".join(current))
    return parts
