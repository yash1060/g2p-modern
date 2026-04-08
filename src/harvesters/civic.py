"""
CIViC (Clinical Interpretation of Variants in Cancer) harvester.

Uses the CIViC GraphQL API to retrieve curated variant-evidence associations.
CIViC API docs: https://docs.civicdb.org/en/latest/api/graphql.html
No API key required for public data.
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import Generator
from typing import Any

from src.models.g2p import (
    AssociationType,
    Evidence,
    EvidenceDirection,
    EvidenceLevel,
    G2PRecord,
    PhenotypeDescriptor,
    Publication,
    SourceType,
    TherapyDescriptor,
    VariantDescriptor,
    VariantType,
)

from .base import BaseHarvester

logger = logging.getLogger(__name__)

CIVIC_GRAPHQL_URL = "https://civicdb.org/api/graphql"

# GraphQL query: paginate through all accepted evidence items
EVIDENCE_QUERY = """
query EvidenceItems($first: Int, $after: String) {
  evidenceItems(
    first: $first
    after: $after
    status: ACCEPTED
  ) {
    pageInfo {
      hasNextPage
      endCursor
    }
    nodes {
      id
      evidenceType
      evidenceLevel
      evidenceDirection
      significance
      description
      status
      variant {
        id
        name
        variantTypes { soName }
        gene { name entrezId }
        hgvsDescriptions
        clinvarIds
      }
      disease {
        name
        doid
        diseaseUrl
      }
      therapies { name ncitId }
      source {
        citation
        pmid
        title
      }
    }
  }
}
"""

# Mapping CIViC evidence levels → canonical EvidenceLevel
_LEVEL_MAP: dict[str, EvidenceLevel] = {
    "A": EvidenceLevel.A,
    "B": EvidenceLevel.B,
    "C": EvidenceLevel.C,
    "D": EvidenceLevel.D,
    "E": EvidenceLevel.D,  # CIViC level E → treat as D (pre-clinical)
}

_DIRECTION_MAP: dict[str, EvidenceDirection] = {
    "SUPPORTS": EvidenceDirection.SUPPORTS,
    "DOES_NOT_SUPPORT": EvidenceDirection.DOES_NOT_SUPPORT,
}

_ASSOC_MAP: dict[str, AssociationType] = {
    "PREDICTIVE": AssociationType.PREDICTIVE,
    "DIAGNOSTIC": AssociationType.DIAGNOSTIC,
    "PROGNOSTIC": AssociationType.PROGNOSTIC,
    "PREDISPOSING": AssociationType.PREDISPOSING,
    "FUNCTIONAL": AssociationType.FUNCTIONAL,
    "ONCOGENIC": AssociationType.ONCOGENIC,
}


class CivicHarvester(BaseHarvester):
    """Harvests accepted evidence items from the CIViC GraphQL API."""

    source = SourceType.CIVIC
    base_url = CIVIC_GRAPHQL_URL

    def fetch_raw(self) -> Generator[dict[str, Any], None, None]:
        cursor: str | None = None
        page = 0

        while True:
            variables: dict[str, Any] = {"first": self.default_page_size}
            if cursor:
                variables["after"] = cursor

            data = self._post(self.base_url, {"query": EVIDENCE_QUERY, "variables": variables})
            items = data.get("data", {}).get("evidenceItems", {})
            nodes = items.get("nodes", [])
            page_info = items.get("pageInfo", {})

            logger.debug("CIViC page %d: %d records", page, len(nodes))
            yield from nodes

            if not page_info.get("hasNextPage"):
                break

            cursor = page_info.get("endCursor")
            page += 1

    def transform(self, raw: dict[str, Any]) -> G2PRecord | None:
        variant_data = raw.get("variant") or {}
        disease_data = raw.get("disease") or {}
        gene_data = variant_data.get("gene") or {}

        gene_symbol = gene_data.get("name", "").strip()
        if not gene_symbol:
            return None

        disease_name = disease_data.get("name", "").strip()
        if not disease_name:
            return None

        # --- Variant ---
        hgvs_list: list[str] = variant_data.get("hgvsDescriptions") or []
        hgvs_c = next((h for h in hgvs_list if ":c." in h), None)
        hgvs_p = next((h for h in hgvs_list if ":p." in h), None)

        var_types_raw: list[dict] = variant_data.get("variantTypes") or []
        var_type = _map_variant_type(var_types_raw)

        clinvar_ids: list[str] = variant_data.get("clinvarIds") or []

        variant = VariantDescriptor(
            gene_symbol=gene_symbol,
            hgvs_c=hgvs_c,
            hgvs_p=hgvs_p,
            variant_name=variant_data.get("name"),
            variant_type=var_type,
            ncbi_gene_id=str(gene_data.get("entrezId")) if gene_data.get("entrezId") else None,
            clinvar_id=clinvar_ids[0] if clinvar_ids else None,
        )

        # --- Phenotype ---
        doid = disease_data.get("doid")
        phenotype = PhenotypeDescriptor(
            name=disease_name,
            doid_id=f"DOID:{doid}" if doid else None,
        )

        # --- Evidence ---
        raw_level = (raw.get("evidenceLevel") or "").upper()
        raw_direction = (raw.get("evidenceDirection") or "").upper()
        raw_type = (raw.get("evidenceType") or "PREDICTIVE").upper()

        source_data = raw.get("source") or {}
        pub = Publication(
            pmid=str(source_data["pmid"]) if source_data.get("pmid") else None,
            title=source_data.get("title"),
            citation=source_data.get("citation"),
        )

        therapies = [
            TherapyDescriptor(name=t["name"], ncit_id=t.get("ncitId"))
            for t in (raw.get("therapies") or [])
            if t.get("name")
        ]

        evidence = Evidence(
            evidence_level=_LEVEL_MAP.get(raw_level, EvidenceLevel.UNKNOWN),
            evidence_direction=_DIRECTION_MAP.get(raw_direction, EvidenceDirection.UNKNOWN),
            association_type=_ASSOC_MAP.get(raw_type, AssociationType.PREDICTIVE),
            description=raw.get("description"),
            significance=raw.get("significance"),
            therapies=therapies,
            publications=[pub],
            source_evidence_id=str(raw.get("id")),
        )

        record = G2PRecord(
            id=str(uuid.uuid4()),
            source=SourceType.CIVIC,
            source_record_id=str(raw.get("id", "")),
            variant=variant,
            phenotype=phenotype,
            evidence=evidence,
            raw_payload=raw,
        )
        record.to_embedding_text()
        return record


def _map_variant_type(var_types: list[dict]) -> VariantType:
    so_names = {vt.get("soName", "").lower() for vt in var_types}
    if any("substitution" in n or "snv" in n or "missense" in n for n in so_names):
        return VariantType.SNV
    if any("indel" in n or "insertion" in n or "deletion" in n for n in so_names):
        return VariantType.INDEL
    if any("fusion" in n or "translocation" in n for n in so_names):
        return VariantType.FUSION
    if any("amplification" in n or "copy" in n for n in so_names):
        return VariantType.CNV
    return VariantType.OTHER


# ---------------------------------------------------------------------------
# CLI entry point for standalone testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import json

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Harvest CIViC evidence items")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    harvester = CivicHarvester(limit=args.limit)
    for rec in harvester.harvest():
        print(json.dumps(rec.to_search_doc(), indent=2, default=str))

    stats = harvester.run_stats
    print(f"\nStats: fetched={stats.records_fetched} skipped={stats.records_skipped} failed={stats.records_failed}")
