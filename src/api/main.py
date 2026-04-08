"""
G2P-Modern FastAPI application.

Serves:
  - /variants   — structured search over the OpenSearch index
  - /genes       — gene-centric view
  - /ai/query    — RAG-powered natural language queries
  - /admin       — harvest management endpoints
  - /health      — health check
"""
from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from src.pipeline.indexer import OpenSearchIndexer
from src.ai.rag import G2PRagPipeline, RAGResponse
from .dependencies import get_indexer, get_rag_pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="G2P-Modern API",
    description=(
        "Genotype-to-Phenotype Aggregator — modern cloud & AI-enabled architecture. "
        "Aggregates variant-phenotype associations from CIViC, OncoKB, ClinVar, and more."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class VariantSearchResponse(BaseModel):
    total: int
    page: int
    page_size: int
    results: list[dict[str, Any]]


class NLQueryRequest(BaseModel):
    question: str
    top_k: int = 5


class NLQueryResponse(BaseModel):
    question: str
    answer: str
    records_used: list[str]
    confidence: str
    caveats: str
    retrieved_records: list[dict[str, Any]]


class HarvestTriggerRequest(BaseModel):
    source: str
    limit: int | None = None
    enable_ai: bool = False


class HarvestStatusResponse(BaseModel):
    source: str
    status: str
    records_indexed: int
    records_failed: int
    started_at: str
    finished_at: str | None


# In-memory harvest history for the POC (production: use PostgreSQL)
_harvest_history: list[dict] = []


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["System"])
def health_check() -> dict[str, Any]:
    """Returns service health and configuration summary."""
    indexer = get_indexer()
    return {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "opensearch": {
            "host": indexer.host,
            "port": indexer.port,
            "dry_run": indexer.dry_run,
        },
        "ai_enabled": bool(os.getenv("OPENAI_API_KEY")),
        "version": "1.0.0",
    }


@app.get("/variants", response_model=VariantSearchResponse, tags=["Variants"])
def search_variants(
    gene: str | None = Query(None, description="HGNC gene symbol, e.g. BRCA1"),
    disease: str | None = Query(None, description="Disease/phenotype name"),
    drug: str | None = Query(None, description="Drug/therapy name"),
    source: str | None = Query(None, description="Data source: civic|oncokb|clinvar"),
    evidence_level: str | None = Query(None, description="Evidence level: A|B|C|D|Pathogenic|VUS|Benign"),
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(20, ge=1, le=100, description="Results per page"),
    indexer: OpenSearchIndexer = Depends(get_indexer),
) -> VariantSearchResponse:
    """
    Search G2P associations with structured filters.

    Supports filtering by gene symbol, disease name, drug/therapy,
    data source, and evidence level.  Results are ordered by harvest date (newest first).
    """
    from_ = (page - 1) * page_size
    result = indexer.search(
        gene=gene,
        disease=disease,
        drug=drug,
        source=source,
        evidence_level=evidence_level,
        size=page_size,
        from_=from_,
    )

    hits = result.get("hits", {})
    total = hits.get("total", {}).get("value", 0)
    records = [h.get("_source", {}) for h in hits.get("hits", [])]

    return VariantSearchResponse(
        total=total,
        page=page,
        page_size=page_size,
        results=records,
    )


@app.get("/variants/{record_id}", tags=["Variants"])
def get_variant(
    record_id: str,
    indexer: OpenSearchIndexer = Depends(get_indexer),
) -> dict[str, Any]:
    """Get a single G2P record by its internal ID."""
    if indexer.dry_run:
        raise HTTPException(status_code=404, detail="Record not found (dry-run mode)")
    try:
        result = indexer._client.get(index="g2p", id=record_id)
        return result["_source"]
    except Exception:
        raise HTTPException(status_code=404, detail=f"Record {record_id} not found")


@app.get("/genes/{symbol}", tags=["Genes"])
def get_gene_associations(
    symbol: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    indexer: OpenSearchIndexer = Depends(get_indexer),
) -> VariantSearchResponse:
    """Get all G2P associations for a specific gene."""
    return search_variants(
        gene=symbol.upper(),
        disease=None,
        drug=None,
        source=None,
        evidence_level=None,
        page=page,
        page_size=page_size,
        indexer=indexer,
    )


@app.get("/sources", tags=["Sources"])
def list_sources() -> dict[str, Any]:
    """List all supported data sources with metadata."""
    return {
        "sources": [
            {
                "id": "civic",
                "name": "CIViC",
                "full_name": "Clinical Interpretation of Variants in Cancer",
                "url": "https://civicdb.org",
                "license": "CC0",
                "type": "somatic",
                "update_frequency": "continuous",
            },
            {
                "id": "oncokb",
                "name": "OncoKB",
                "full_name": "Oncology Knowledge Base (MSK)",
                "url": "https://oncokb.org",
                "license": "CC BY-NC 4.0 (academic)",
                "type": "somatic",
                "update_frequency": "weekly",
            },
            {
                "id": "clinvar",
                "name": "ClinVar",
                "full_name": "NCBI ClinVar",
                "url": "https://www.ncbi.nlm.nih.gov/clinvar/",
                "license": "Public Domain",
                "type": "germline",
                "update_frequency": "weekly",
            },
        ]
    }


# ---------------------------------------------------------------------------
# AI endpoints
# ---------------------------------------------------------------------------

@app.post("/ai/query", response_model=NLQueryResponse, tags=["AI"])
def natural_language_query(
    request: NLQueryRequest,
    indexer: OpenSearchIndexer = Depends(get_indexer),
    rag: G2PRagPipeline = Depends(get_rag_pipeline),
) -> NLQueryResponse:
    """
    Answer a natural language question about G2P associations using RAG.

    Example questions:
    - "What EGFR variants predict resistance to erlotinib in NSCLC?"
    - "Are there BRCA1 variants associated with ovarian cancer risk?"
    - "Which BRAF mutations have FDA-approved therapies?"
    """
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="AI query unavailable: OPENAI_API_KEY not configured",
        )

    # Seed the RAG index with records from OpenSearch for this session
    if not rag._documents:
        _seed_rag_from_opensearch(rag, indexer, max_docs=500)

    rag.top_k = request.top_k
    response: RAGResponse = rag.query(request.question)

    return NLQueryResponse(
        question=request.question,
        answer=response.answer,
        records_used=response.records_used,
        confidence=response.confidence,
        caveats=response.caveats,
        retrieved_records=response.raw_records,
    )


@app.post("/ai/summarize", tags=["AI"])
def summarize_record(
    record: dict[str, Any],
) -> dict[str, str]:
    """
    Generate a plain-English LLM summary for a provided G2P record dict.
    Useful for on-demand enrichment of records that lack llm_summary.
    """
    from src.ai.extractor import LLMEnricher
    enricher = LLMEnricher()
    text = record.get("embedding_text") or " ".join(
        f"{k}: {v}" for k, v in record.items() if v and k != "raw_payload"
    )

    class _MockRecord:
        embedding_text = text

    summary = enricher.summarize(_MockRecord())
    return {"summary": summary or "AI summarization unavailable"}


# ---------------------------------------------------------------------------
# Admin endpoints
# ---------------------------------------------------------------------------

@app.post("/admin/harvests/{source}/trigger", tags=["Admin"])
def trigger_harvest(
    source: str,
    request: HarvestTriggerRequest,
    indexer: OpenSearchIndexer = Depends(get_indexer),
) -> dict[str, Any]:
    """
    Manually trigger a harvest for a given source.

    In production this would enqueue an SQS/Pub-Sub message to trigger
    the appropriate Lambda/Cloud Function.  In the POC it runs synchronously.
    """
    valid_sources = {"civic", "oncokb", "clinvar"}
    if source not in valid_sources:
        raise HTTPException(status_code=400, detail=f"Unknown source: {source}. Choose from {valid_sources}")

    from src.pipeline.pipeline import HarvestPipeline
    from src.harvesters.civic import CivicHarvester
    from src.harvesters.clinvar import ClinVarHarvester
    from src.harvesters.oncokb import OncoKBHarvester

    harvester_map = {
        "civic": lambda: CivicHarvester(limit=request.limit or 50),
        "clinvar": lambda: ClinVarHarvester(limit=request.limit or 50),
        "oncokb": lambda: OncoKBHarvester(
            api_key=os.getenv("ONCOKB_API_KEY"),
            limit=request.limit or 50,
        ),
    }

    harvester = harvester_map[source]()
    pipeline = HarvestPipeline(
        harvester,
        opensearch_host=indexer.host,
        opensearch_port=indexer.port,
        enable_ai_enrichment=request.enable_ai,
        dry_run=indexer.dry_run,
    )

    run = pipeline.run()
    result = run.model_dump()
    _harvest_history.append(result)

    return {"message": "Harvest complete", "run": result}


@app.get("/admin/harvests", tags=["Admin"])
def list_harvests() -> dict[str, Any]:
    """Return harvest run history for this session."""
    return {
        "total": len(_harvest_history),
        "harvests": list(reversed(_harvest_history)),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_rag_from_opensearch(
    rag: G2PRagPipeline,
    indexer: OpenSearchIndexer,
    max_docs: int = 500,
) -> None:
    """Pull records from OpenSearch to populate the RAG vector index."""
    try:
        result = indexer.search(size=max_docs)
        docs = [h.get("_source", {}) for h in result.get("hits", {}).get("hits", [])]
        if docs:
            rag.add_documents(docs)
            logger.info("Seeded RAG index with %d documents", len(docs))
    except Exception as exc:
        logger.warning("Could not seed RAG from OpenSearch: %s", exc)
