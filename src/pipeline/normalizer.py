"""
Variant normalization and record enrichment.

Responsibilities:
- Normalize HGVS representations to a canonical form
- Map disease names to standard ontologies (MONDO, DOID)
- Standardize gene symbols via HGNC
- Deduplicate records using canonical hash
- Enrich records with LLM-generated summaries (optional)
"""
from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache

from src.models.g2p import G2PRecord, PhenotypeDescriptor, VariantDescriptor

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Disease name → ontology ID lookup (static mapping for POC)
# In production: call MONDO OLS API or use a pre-loaded SQLite database.
# ---------------------------------------------------------------------------
_DISEASE_MONDO: dict[str, str] = {
    "breast cancer": "MONDO:0007254",
    "lung cancer": "MONDO:0008903",
    "non-small cell lung cancer": "MONDO:0005233",
    "colorectal cancer": "MONDO:0005575",
    "melanoma": "MONDO:0005105",
    "prostate cancer": "MONDO:0004312",
    "ovarian cancer": "MONDO:0006774",
    "leukemia": "MONDO:0005059",
    "lymphoma": "MONDO:0005502",
    "glioblastoma": "MONDO:0018177",
    "pancreatic cancer": "MONDO:0006047",
    "thyroid cancer": "MONDO:0015075",
    "bladder cancer": "MONDO:0004386",
    "kidney cancer": "MONDO:0002525",
    "hepatocellular carcinoma": "MONDO:0007256",
    "solid tumors": "MONDO:0005070",
}

_ONCOTREE_CODES: dict[str, str] = {
    "breast cancer": "BREAST",
    "lung cancer": "LUNG",
    "non-small cell lung cancer": "NSCLC",
    "colorectal cancer": "COAD",
    "melanoma": "MEL",
    "prostate cancer": "PROSTATE",
    "glioblastoma": "GBM",
    "pancreatic cancer": "PAAD",
    "leukemia": "LEUK",
    "lymphoma": "LYMPH",
    "solid tumors": "SOLID",
}


class VariantNormalizer:
    """
    Normalizes and enriches G2PRecord instances.

    This class is intentionally stateless and can be used as a function-style
    transformer in a pipeline.
    """

    def normalize(self, record: G2PRecord) -> G2PRecord:
        """Apply all normalization steps to a record in place and return it."""
        record.variant = self._normalize_variant(record.variant)
        record.phenotype = self._normalize_phenotype(record.phenotype)
        record = self._recompute_hash(record)
        return record

    # ------------------------------------------------------------------
    # Variant normalization
    # ------------------------------------------------------------------

    def _normalize_variant(self, variant: VariantDescriptor) -> VariantDescriptor:
        """
        Normalize gene symbol and HGVS notations.
        In production this would call the biocommons/hgvs library or
        VariantValidator REST API for full HGVS parsing and sequence identity checks.
        """
        # Uppercase gene symbol
        variant.gene_symbol = variant.gene_symbol.upper().strip()

        # Clean HGVS strings: remove common whitespace artifacts
        if variant.hgvs_c:
            variant.hgvs_c = _clean_hgvs(variant.hgvs_c)
        if variant.hgvs_p:
            variant.hgvs_p = _clean_hgvs(variant.hgvs_p)
        if variant.hgvs_g:
            variant.hgvs_g = _clean_hgvs(variant.hgvs_g)

        # Normalize dbSNP ID format
        if variant.dbsnp_id and not variant.dbsnp_id.startswith("rs"):
            variant.dbsnp_id = f"rs{variant.dbsnp_id}"

        return variant

    # ------------------------------------------------------------------
    # Phenotype normalization
    # ------------------------------------------------------------------

    def _normalize_phenotype(self, phenotype: PhenotypeDescriptor) -> PhenotypeDescriptor:
        """Map disease names to standard ontology IDs where possible."""
        name_lower = phenotype.name.lower().strip()

        if not phenotype.mondo_id:
            mondo = _lookup_mondo(name_lower)
            if mondo:
                phenotype.mondo_id = mondo

        if not phenotype.oncotree_code:
            code = _lookup_oncotree(name_lower)
            if code:
                phenotype.oncotree_code = code

        return phenotype

    # ------------------------------------------------------------------
    # Hash recomputation
    # ------------------------------------------------------------------

    @staticmethod
    def _recompute_hash(record: G2PRecord) -> G2PRecord:
        """Recompute canonical hash after normalization changes."""
        import json
        canonical = {
            "gene": record.variant.gene_symbol,
            "hgvs_p": record.variant.hgvs_p,
            "hgvs_c": record.variant.hgvs_c,
            "phenotype": record.phenotype.name,
            "association_type": record.evidence.association_type,
            "source": record.source,
        }
        payload = json.dumps(canonical, sort_keys=True)
        record.canonical_hash = hashlib.sha256(payload.encode()).hexdigest()
        return record


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _clean_hgvs(s: str) -> str:
    """Remove extraneous whitespace and Unicode artefacts from HGVS strings."""
    s = s.strip()
    s = re.sub(r"\s+", "", s)           # no internal whitespace
    s = s.replace("\u2019", "'")        # curly apostrophe → straight
    return s


@lru_cache(maxsize=2048)
def _lookup_mondo(name: str) -> str | None:
    """Static lookup for the POC; production would call the OLS MONDO API."""
    for key, mid in _DISEASE_MONDO.items():
        if key in name:
            return mid
    return None


@lru_cache(maxsize=2048)
def _lookup_oncotree(name: str) -> str | None:
    for key, code in _ONCOTREE_CODES.items():
        if key in name:
            return code
    return None
