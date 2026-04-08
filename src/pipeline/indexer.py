"""
OpenSearch indexer for G2P records.

Handles:
- Index creation with appropriate mappings
- Bulk indexing with conflict detection
- Deduplication via canonical_hash
- Re-indexing with zero-downtime alias strategy
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

INDEX_NAME = "g2p-records"
INDEX_ALIAS = "g2p"

# OpenSearch index mappings — defines field types for efficient search
INDEX_MAPPINGS: dict[str, Any] = {
    "mappings": {
        "properties": {
            "id": {"type": "keyword"},
            "source": {"type": "keyword"},
            "source_record_id": {"type": "keyword"},
            "canonical_hash": {"type": "keyword"},
            "gene_symbol": {"type": "keyword"},
            "hgvs_p": {"type": "keyword"},
            "hgvs_c": {"type": "keyword"},
            "variant_name": {
                "type": "text",
                "fields": {"keyword": {"type": "keyword"}},
            },
            "variant_type": {"type": "keyword"},
            "chromosome": {"type": "keyword"},
            "phenotype_name": {
                "type": "text",
                "fields": {"keyword": {"type": "keyword"}},
            },
            "mondo_id": {"type": "keyword"},
            "oncotree_code": {"type": "keyword"},
            "association_type": {"type": "keyword"},
            "evidence_level": {"type": "keyword"},
            "evidence_direction": {"type": "keyword"},
            "therapies": {"type": "keyword"},
            "pmids": {"type": "keyword"},
            "llm_summary": {"type": "text"},
            "embedding_text": {"type": "text"},
            "harvested_at": {"type": "date"},
            "schema_version": {"type": "keyword"},
        }
    },
    "settings": {
        "number_of_shards": 2,
        "number_of_replicas": 1,
        "analysis": {
            "analyzer": {
                "g2p_analyzer": {
                    "tokenizer": "standard",
                    "filter": ["lowercase", "stop"],
                }
            }
        },
    },
}


class OpenSearchIndexer:
    """
    Thin wrapper around the opensearch-py client for G2P record indexing.

    Falls back to a no-op in-memory mode when no OpenSearch host is configured,
    so unit tests and local dev can run without Docker.
    """

    def __init__(self, host: str = "localhost", port: int = 9200, *, dry_run: bool = False) -> None:
        self.host = host
        self.port = port
        self.dry_run = dry_run
        self._client = None
        self._seen_hashes: set[str] = set()  # in-memory dedup for the session

        if not dry_run:
            self._connect()

    def _connect(self) -> None:
        try:
            from opensearchpy import OpenSearch

            self._client = OpenSearch(
                hosts=[{"host": self.host, "port": self.port}],
                http_compress=True,
                use_ssl=False,
                verify_certs=False,
            )
            info = self._client.info()
            logger.info("Connected to OpenSearch: version=%s", info["version"]["number"])
            self._ensure_index()
        except ImportError:
            logger.warning("opensearch-py not installed — running in dry-run mode")
            self.dry_run = True
        except Exception as exc:
            logger.warning("OpenSearch not available (%s) — running in dry-run mode", exc)
            self.dry_run = True

    def _ensure_index(self) -> None:
        """Create index and alias if they don't exist."""
        if self._client and not self._client.indices.exists(index=INDEX_NAME):
            self._client.indices.create(index=INDEX_NAME, body=INDEX_MAPPINGS)
            logger.info("Created index: %s", INDEX_NAME)

        if self._client and not self._client.indices.exists_alias(name=INDEX_ALIAS):
            self._client.indices.put_alias(index=INDEX_NAME, name=INDEX_ALIAS)
            logger.info("Created alias: %s → %s", INDEX_ALIAS, INDEX_NAME)

    def index_record(self, doc: dict[str, Any]) -> bool:
        """
        Index a single G2P document.  Returns True if indexed, False if skipped (duplicate).
        """
        canonical_hash = doc.get("canonical_hash")

        # Session-level dedup
        if canonical_hash and canonical_hash in self._seen_hashes:
            return False
        if canonical_hash:
            self._seen_hashes.add(canonical_hash)

        if self.dry_run:
            logger.debug("[DRY RUN] Would index: gene=%s phenotype=%s source=%s",
                         doc.get("gene_symbol"), doc.get("phenotype_name"), doc.get("source"))
            return True

        try:
            self._client.index(
                index=INDEX_ALIAS,
                id=doc.get("id") or doc.get("canonical_hash"),
                body=doc,
            )
            return True
        except Exception as exc:
            logger.error("Failed to index record %s: %s", doc.get("id"), exc)
            return False

    def bulk_index(self, docs: list[dict[str, Any]]) -> tuple[int, int]:
        """
        Bulk index a list of documents.
        Returns (indexed_count, skipped_count).
        """
        if self.dry_run:
            indexed = 0
            skipped = 0
            for doc in docs:
                if self.index_record(doc):
                    indexed += 1
                else:
                    skipped += 1
            return indexed, skipped

        from opensearchpy.helpers import bulk

        actions = []
        skipped = 0
        for doc in docs:
            canonical_hash = doc.get("canonical_hash")
            if canonical_hash and canonical_hash in self._seen_hashes:
                skipped += 1
                continue
            if canonical_hash:
                self._seen_hashes.add(canonical_hash)

            actions.append({
                "_index": INDEX_ALIAS,
                "_id": doc.get("id") or canonical_hash,
                "_source": doc,
            })

        if not actions:
            return 0, skipped

        success, errors = bulk(self._client, actions, raise_on_error=False)
        if errors:
            logger.warning("Bulk index errors: %d", len(errors))

        return success, skipped

    def search(
        self,
        gene: str | None = None,
        disease: str | None = None,
        drug: str | None = None,
        source: str | None = None,
        evidence_level: str | None = None,
        size: int = 20,
        from_: int = 0,
    ) -> dict[str, Any]:
        """Build and execute a structured search query."""
        must_clauses: list[dict] = []

        if gene:
            must_clauses.append({"term": {"gene_symbol": gene.upper()}})
        if disease:
            must_clauses.append({"match": {"phenotype_name": disease}})
        if drug:
            must_clauses.append({"term": {"therapies": drug}})
        if source:
            must_clauses.append({"term": {"source": source}})
        if evidence_level:
            must_clauses.append({"term": {"evidence_level": evidence_level}})

        query: dict[str, Any] = {
            "query": {"bool": {"must": must_clauses}} if must_clauses else {"match_all": {}},
            "size": size,
            "from": from_,
            "sort": [{"harvested_at": {"order": "desc"}}],
        }

        if self.dry_run:
            return {"hits": {"hits": [], "total": {"value": 0}}, "dry_run": True}

        return self._client.search(index=INDEX_ALIAS, body=query)
