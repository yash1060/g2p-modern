"""
FastAPI dependency injection: shared resources (indexer, RAG pipeline).

Using module-level singletons with lazy initialization keeps Lambda cold-starts fast
while ensuring connections are reused across requests in warm invocations.
"""
from __future__ import annotations

import os
from functools import lru_cache

from src.pipeline.indexer import OpenSearchIndexer
from src.ai.rag import G2PRagPipeline


@lru_cache(maxsize=1)
def get_indexer() -> OpenSearchIndexer:
    return OpenSearchIndexer(
        host=os.getenv("OPENSEARCH_HOST", "localhost"),
        port=int(os.getenv("OPENSEARCH_PORT", "9200")),
        dry_run=os.getenv("DRY_RUN", "false").lower() == "true",
    )


@lru_cache(maxsize=1)
def get_rag_pipeline() -> G2PRagPipeline:
    return G2PRagPipeline(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        api_key=os.getenv("OPENAI_API_KEY"),
        top_k=int(os.getenv("RAG_TOP_K", "5")),
    )
