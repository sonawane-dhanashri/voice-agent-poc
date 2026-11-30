from __future__ import annotations

from pathlib import Path

import pytest

from voice_agent.config import Settings, get_settings
from voice_agent.knowledge.ingest import IngestError, collect_chunks


def _settings_with_policies_dir(policies_dir: Path) -> Settings:
    get_settings.cache_clear()
    base = get_settings()
    knowledge = base.app.knowledge.model_copy(update={"policies_dir": policies_dir})
    return Settings(app=base.app.model_copy(update={"knowledge": knowledge}), secrets=base.secrets)


def _write_policy(folder: Path, name: str = "policy.md") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("# Policy\n\n## Section\n\nSome rule.\n", encoding="utf-8")


def test_shipped_policies_produce_chunks_for_every_tenant() -> None:
    get_settings.cache_clear()
    chunks = collect_chunks(get_settings())

    assert {chunk.tenant_id for chunk in chunks} == {"skyline-travels", "bluewave-holidays"}


def test_folder_for_an_unknown_tenant_stops_the_ingest(tmp_path: Path) -> None:
    _write_policy(tmp_path / "skyline-travels")
    _write_policy(tmp_path / "skyline-travles")  # typo

    with pytest.raises(IngestError, match="skyline-travles"):
        collect_chunks(_settings_with_policies_dir(tmp_path))


def test_missing_policies_directory_stops_the_ingest(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="not found"):
        collect_chunks(_settings_with_policies_dir(tmp_path / "missing"))


def test_no_documents_at_all_stops_the_ingest(tmp_path: Path) -> None:
    with pytest.raises(IngestError, match="No policy documents"):
        collect_chunks(_settings_with_policies_dir(tmp_path))


def test_a_tenant_without_documents_does_not_block_the_others(tmp_path: Path) -> None:
    _write_policy(tmp_path / "skyline-travels")

    chunks = collect_chunks(_settings_with_policies_dir(tmp_path))

    assert {chunk.tenant_id for chunk in chunks} == {"skyline-travels"}
