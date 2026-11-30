"""Rebuild the policy index: ``python -m voice_agent.knowledge.ingest``.

Chunks every tenant's policies and replaces the Qdrant collection. Idempotent:
the result depends only on the files on disk.
"""

from __future__ import annotations

import asyncio
import sys

from voice_agent.config import Settings, TenantRegistry, get_settings
from voice_agent.knowledge.chunking import PolicyChunk, load_tenant_chunks
from voice_agent.knowledge.factory import build_policy_index, build_qdrant_client
from voice_agent.logging_setup import configure_logging, get_logger

logger = get_logger(__name__)


class IngestError(RuntimeError):
    pass


def collect_chunks(settings: Settings) -> list[PolicyChunk]:
    knowledge = settings.app.knowledge
    registry = TenantRegistry.from_file(settings.app.tenancy.tenants_file)
    known_tenants = set(registry.ids())

    if not knowledge.policies_dir.is_dir():
        raise IngestError(f"Policies directory not found: {knowledge.policies_dir.resolve()}")

    # A folder matching no tenant is almost always a typo; refuse it instead
    # of indexing policies no call could read.
    unknown = sorted(
        path.name
        for path in knowledge.policies_dir.iterdir()
        if path.is_dir() and path.name not in known_tenants
    )
    if unknown:
        raise IngestError(f"Policy folders with no matching tenant: {', '.join(unknown)}")

    chunks: list[PolicyChunk] = []
    for tenant_id in sorted(known_tenants):
        tenant_chunks = load_tenant_chunks(
            knowledge.policies_dir, tenant_id, max_chars=knowledge.chunking.max_chars
        )
        if not tenant_chunks:
            logger.warning("tenant_has_no_policies", tenant_id=tenant_id)
        logger.info("tenant_policies_chunked", tenant_id=tenant_id, chunks=len(tenant_chunks))
        chunks.extend(tenant_chunks)

    if not chunks:
        raise IngestError("No policy documents found for any tenant")
    return chunks


async def run(settings: Settings) -> int:
    chunks = collect_chunks(settings)
    client = build_qdrant_client(settings.app.knowledge)
    try:
        index = build_policy_index(settings.app.knowledge, client)
        return await index.rebuild(chunks)
    finally:
        await client.close()


def main() -> None:
    settings = get_settings()
    configure_logging(settings.app.logging)
    try:
        count = asyncio.run(run(settings))
    except IngestError as exc:
        logger.error("ingest_failed", reason=str(exc))
        sys.exit(1)
    logger.info("ingest_complete", chunks=count)


if __name__ == "__main__":
    main()
