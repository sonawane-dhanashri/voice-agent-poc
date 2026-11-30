from __future__ import annotations

from pathlib import Path

import pytest

from voice_agent.knowledge.chunking import (
    INTRODUCTION_SECTION,
    PolicyDocumentError,
    chunk_document,
    load_tenant_chunks,
)

DOCUMENT = """# Refund Policy

## Refundable rates

Free until two days before check-in.

## Non-refundable rates

No refund.

### Exceptions

Medical emergencies are reviewed by an agent.
"""


def _chunk(markdown: str, max_chars: int = 1000) -> list:  # type: ignore[type-arg]
    return chunk_document(markdown, tenant_id="acme", source="refund.md", max_chars=max_chars)


def test_each_section_becomes_one_chunk_with_its_titles() -> None:
    chunks = _chunk(DOCUMENT)

    assert [chunk.section_title for chunk in chunks] == [
        "Refundable rates",
        "Non-refundable rates",
    ]
    assert all(chunk.document_title == "Refund Policy" for chunk in chunks)
    assert all(chunk.tenant_id == "acme" and chunk.source == "refund.md" for chunk in chunks)


def test_subheadings_stay_inside_their_section() -> None:
    non_refundable = _chunk(DOCUMENT)[1]
    assert "### Exceptions" in non_refundable.text
    assert "Medical emergencies" in non_refundable.text


def test_embedding_text_carries_the_headings() -> None:
    chunk = _chunk(DOCUMENT)[0]
    assert chunk.embedding_text.startswith("Refund Policy - Refundable rates\n")
    assert chunk.text == "Free until two days before check-in."


def test_text_before_the_first_section_is_kept() -> None:
    chunks = _chunk("# Title\n\nApplies to all bookings.\n\n## Details\n\nMore.\n")
    assert chunks[0].section_title == INTRODUCTION_SECTION
    assert chunks[0].text == "Applies to all bookings."


def test_long_sections_split_on_paragraph_boundaries() -> None:
    paragraphs = ["A" * 40, "B" * 40, "C" * 40]
    markdown = "# Title\n\n## Long\n\n" + "\n\n".join(paragraphs) + "\n"

    chunks = _chunk(markdown, max_chars=90)

    assert [chunk.text for chunk in chunks] == ["A" * 40 + "\n\n" + "B" * 40, "C" * 40]
    assert all(chunk.section_title == "Long" for chunk in chunks)


def test_an_oversized_paragraph_is_never_cut() -> None:
    markdown = "# Title\n\n## Long\n\n" + "A" * 300 + "\n\nshort\n"
    chunks = _chunk(markdown, max_chars=100)
    assert chunks[0].text == "A" * 300


def test_chunk_ids_are_stable_and_unique() -> None:
    first, second = _chunk(DOCUMENT), _chunk(DOCUMENT)

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert len({chunk.chunk_id for chunk in first}) == len(first)


def test_same_document_under_another_tenant_gets_different_ids() -> None:
    acme = _chunk(DOCUMENT)
    other = chunk_document(DOCUMENT, tenant_id="other", source="refund.md", max_chars=1000)
    assert {chunk.chunk_id for chunk in acme}.isdisjoint(chunk.chunk_id for chunk in other)


@pytest.mark.parametrize("markdown", ["## Section\n\nNo title.\n", "# Title only\n", ""])
def test_malformed_documents_are_rejected(markdown: str) -> None:
    with pytest.raises(PolicyDocumentError):
        _chunk(markdown)


def test_load_tenant_chunks_reads_only_that_tenants_folder(tmp_path: Path) -> None:
    (tmp_path / "acme").mkdir()
    (tmp_path / "other").mkdir()
    (tmp_path / "acme" / "b.md").write_text("# B\n\n## S\n\nacme b\n", encoding="utf-8")
    (tmp_path / "acme" / "a.md").write_text("# A\n\n## S\n\nacme a\n", encoding="utf-8")
    (tmp_path / "acme" / "notes.txt").write_text("ignored", encoding="utf-8")
    (tmp_path / "other" / "a.md").write_text("# A\n\n## S\n\nother\n", encoding="utf-8")

    chunks = load_tenant_chunks(tmp_path, "acme", max_chars=1000)

    assert [chunk.source for chunk in chunks] == ["a.md", "b.md"]
    assert all(chunk.tenant_id == "acme" for chunk in chunks)


def test_load_tenant_chunks_for_a_tenant_without_a_folder_is_empty(tmp_path: Path) -> None:
    assert load_tenant_chunks(tmp_path, "acme", max_chars=1000) == []


def test_shipped_policy_documents_all_parse() -> None:
    policies_dir = Path("data/policies")
    for tenant_dir in policies_dir.iterdir():
        assert load_tenant_chunks(policies_dir, tenant_dir.name, max_chars=1200)
