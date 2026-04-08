"""
End-to-end harvest pipeline orchestrator.

Wires together:  Harvester → Normalizer → AI Enricher → Indexer

Designed to run as:
  - A scheduled AWS Lambda / Cloud Function (one source per invocation)
  - A local CLI process for development
  - A Dagster/Prefect task within an orchestration framework
"""
from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from src.models.g2p import G2PRecord, HarvestRun, SourceType
from .normalizer import VariantNormalizer
from .indexer import OpenSearchIndexer

if TYPE_CHECKING:
    from src.harvesters.base import BaseHarvester

logger = logging.getLogger(__name__)

BATCH_SIZE = 100  # records per bulk-index call


class HarvestPipeline:
    """
    Orchestrates the full harvest → normalize → enrich → index workflow for one source.
    """

    def __init__(
        self,
        harvester: "BaseHarvester",
        *,
        opensearch_host: str = "localhost",
        opensearch_port: int = 9200,
        enable_ai_enrichment: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.harvester = harvester
        self.normalizer = VariantNormalizer()
        self.indexer = OpenSearchIndexer(
            host=opensearch_host,
            port=opensearch_port,
            dry_run=dry_run,
        )
        self.enable_ai_enrichment = enable_ai_enrichment
        self.dry_run = dry_run

        # Lazy-load AI enricher to avoid import errors when OpenAI is not configured
        self._enricher = None
        if enable_ai_enrichment:
            self._init_enricher()

    def _init_enricher(self) -> None:
        try:
            from src.ai.extractor import LLMEnricher
            self._enricher = LLMEnricher()
        except Exception as exc:
            logger.warning("AI enricher not available: %s", exc)
            self._enricher = None

    def run(self) -> HarvestRun:
        """Execute the full pipeline and return a HarvestRun summary."""
        logger.info("Pipeline starting: source=%s", self.harvester.source)

        batch: list[dict] = []
        total_indexed = 0
        total_skipped = 0

        for record in self.harvester.harvest():
            # 1. Normalize
            record = self.normalizer.normalize(record)

            # 2. Optional AI enrichment
            if self._enricher and not record.llm_summary:
                try:
                    record.llm_summary = self._enricher.summarize(record)
                    record.llm_extracted = True
                except Exception as exc:
                    logger.debug("LLM enrichment failed: %s", exc)

            # 3. Batch accumulate
            batch.append(record.to_search_doc())

            if len(batch) >= BATCH_SIZE:
                indexed, skipped = self.indexer.bulk_index(batch)
                total_indexed += indexed
                total_skipped += skipped
                logger.info("Indexed batch: +%d (skipped=%d, total=%d)", indexed, skipped, total_indexed)
                batch = []

        # Flush remaining
        if batch:
            indexed, skipped = self.indexer.bulk_index(batch)
            total_indexed += indexed
            total_skipped += skipped

        run = self.harvester.run_stats
        run.records_indexed = total_indexed
        run.records_skipped += total_skipped
        run.status = "success"

        logger.info(
            "Pipeline complete: source=%s indexed=%d skipped=%d failed=%d",
            self.harvester.source,
            total_indexed,
            total_skipped,
            run.records_failed,
        )
        return run


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Run the G2P harvest pipeline")
    parser.add_argument("--source", choices=["civic", "clinvar", "oncokb"], required=True)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--ai", action="store_true", help="Enable LLM enrichment")
    parser.add_argument("--opensearch-host", default=os.getenv("OPENSEARCH_HOST", "localhost"))
    parser.add_argument("--opensearch-port", type=int, default=int(os.getenv("OPENSEARCH_PORT", "9200")))
    args = parser.parse_args()

    from src.harvesters.civic import CivicHarvester
    from src.harvesters.clinvar import ClinVarHarvester
    from src.harvesters.oncokb import OncoKBHarvester

    harvester_map = {
        "civic": CivicHarvester,
        "clinvar": ClinVarHarvester,
        "oncokb": OncoKBHarvester,
    }

    harvester_cls = harvester_map[args.source]
    kwargs: dict = {"limit": args.limit}
    if args.source == "oncokb":
        kwargs["api_key"] = os.getenv("ONCOKB_API_KEY")

    harvester = harvester_cls(**kwargs)

    pipeline = HarvestPipeline(
        harvester,
        opensearch_host=args.opensearch_host,
        opensearch_port=args.opensearch_port,
        enable_ai_enrichment=args.ai,
        dry_run=args.dry_run,
    )

    run = pipeline.run()
    print(json.dumps(run.model_dump(), indent=2, default=str))
