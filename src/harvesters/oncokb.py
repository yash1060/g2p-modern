"""
OncoKB harvester.

OncoKB provides oncology variant interpretations curated by Memorial Sloan Kettering.
Requires a free academic API token from https://oncokb.org/apiAccess.

API docs: https://api.oncokb.org/oncokb-website/api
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

ONCOKB_BASE_URL = "https://www.oncokb.org/api/v1"

# OncoKB oncogenicity → EvidenceLevel mapping
_ONCOGENICITY_MAP: dict[str, EvidenceLevel] = {
    "Oncogenic": EvidenceLevel.A,
    "Likely Oncogenic": EvidenceLevel.B,
    "Predicted Oncogenic": EvidenceLevel.C,
    "Likely Neutral": EvidenceLevel.BENIGN,
    "Inconclusive": EvidenceLevel.UNKNOWN,
    "Unknown": EvidenceLevel.UNKNOWN,
}

# OncoKB level of evidence → canonical
_LEVEL_MAP: dict[str, EvidenceLevel] = {
    "LEVEL_1": EvidenceLevel.A,
    "LEVEL_2": EvidenceLevel.A,
    "LEVEL_3A": EvidenceLevel.B,
    "LEVEL_3B": EvidenceLevel.C,
    "LEVEL_4": EvidenceLevel.D,
    "LEVEL_R1": EvidenceLevel.A,   # Resistance level 1
    "LEVEL_R2": EvidenceLevel.B,   # Resistance level 2
}


class OncoKBHarvester(BaseHarvester):
    """
    Harvests annotated variants from OncoKB's curated gene+variant list.

    Strategy:
    1. GET /genes → list of all curated genes
    2. For each gene GET /variants/annotated → variant summaries
    3. For variants with actionable evidence, GET /annotate/mutations → full annotation
    """

    source = SourceType.ONCOKB
    base_url = ONCOKB_BASE_URL

    def _build_client(self):
        import httpx
        headers = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}" if self.api_key else "",
        }
        return httpx.Client(headers=headers, timeout=self.timeout, follow_redirects=True)

    def fetch_raw(self) -> Generator[dict[str, Any], None, None]:
        # Step 1: get all annotated variants in bulk
        url = f"{self.base_url}/utils/allAnnotatedVariants"
        data = self._get(url)

        if not isinstance(data, list):
            logger.warning("Unexpected OncoKB response format")
            return

        logger.info("OncoKB: total annotated variants=%d", len(data))
        yield from data

    def transform(self, raw: dict[str, Any]) -> G2PRecord | None:
        gene_data = raw.get("gene") or {}
        gene_symbol = (gene_data.get("hugoSymbol") or "").strip()
        if not gene_symbol:
            return None

        variant_name = raw.get("name", "").strip()
        oncogenicity = raw.get("oncogenicity", "Unknown")
        mutation_effect = raw.get("mutationEffect", {}) or {}

        # --- Variant ---
        variant = VariantDescriptor(
            gene_symbol=gene_symbol,
            variant_name=variant_name,
            variant_type=_infer_variant_type(variant_name),
            hgvs_p=_to_hgvs_p(gene_symbol, variant_name),
            ncbi_gene_id=str(gene_data.get("entrezGeneId")) if gene_data.get("entrezGeneId") else None,
        )

        # OncoKB uses cancer type - build phenotype from treatments if available
        treatments: list[dict] = raw.get("treatments") or []
        cancer_types = {
            ct.get("cancerType", "")
            for t in treatments
            for ct in (t.get("cancerTypes") or [])
            if ct.get("cancerType")
        }
        primary_cancer = next(iter(cancer_types), "Solid Tumors")

        phenotype = PhenotypeDescriptor(
            name=primary_cancer,
            oncotree_code=_get_oncotree_code(treatments),
        )

        # --- Evidence ---
        level = EvidenceLevel.UNKNOWN
        therapies: list[TherapyDescriptor] = []
        publications: list[Publication] = []
        assoc_type = AssociationType.ONCOGENIC

        if treatments:
            best_treatment = _pick_best_treatment(treatments)
            if best_treatment:
                level = _LEVEL_MAP.get(best_treatment.get("level", ""), EvidenceLevel.UNKNOWN)
                therapies = [
                    TherapyDescriptor(name=d.get("drugName", ""), ncit_id=d.get("ncitCode"))
                    for d in (best_treatment.get("drugs") or [])
                    if d.get("drugName")
                ]
                assoc_type = AssociationType.PREDICTIVE
                pmids = best_treatment.get("pmids") or []
                publications = [Publication(pmid=str(p)) for p in pmids]
        else:
            level = _ONCOGENICITY_MAP.get(oncogenicity, EvidenceLevel.UNKNOWN)

        description_parts = []
        if oncogenicity:
            description_parts.append(f"Oncogenicity: {oncogenicity}")
        if mutation_effect.get("knownEffect"):
            description_parts.append(f"Mutation effect: {mutation_effect['knownEffect']}")
        if mutation_effect.get("description"):
            description_parts.append(mutation_effect["description"])

        evidence = Evidence(
            evidence_level=level,
            evidence_direction=EvidenceDirection.SUPPORTS,
            association_type=assoc_type,
            description=" | ".join(description_parts) or None,
            significance=oncogenicity,
            therapies=therapies,
            publications=publications,
            source_evidence_id=f"{gene_symbol}_{variant_name}",
        )

        record = G2PRecord(
            id=str(uuid.uuid4()),
            source=SourceType.ONCOKB,
            source_record_id=f"{gene_symbol}_{variant_name}",
            variant=variant,
            phenotype=phenotype,
            evidence=evidence,
            raw_payload=raw,
        )
        record.to_embedding_text()
        return record


def _infer_variant_type(name: str) -> VariantType:
    n = name.lower()
    if "fusion" in n or "-" in name and "fusion" in n:
        return VariantType.FUSION
    if "amplification" in n:
        return VariantType.AMPLIFICATION
    if "deletion" in n or "del" in n:
        return VariantType.DELETION
    if "expression" in n or "overexpression" in n:
        return VariantType.EXPRESSION
    return VariantType.SNV


def _to_hgvs_p(gene: str, variant_name: str) -> str | None:
    """Best-effort HGVS protein notation from common shorthand (e.g. V600E → p.Val600Glu)."""
    import re
    m = re.match(r"^([A-Z])(\d+)([A-Z\*])$", variant_name)
    if not m:
        return None
    AA_MAP = {
        "A": "Ala", "R": "Arg", "N": "Asn", "D": "Asp", "C": "Cys",
        "E": "Glu", "Q": "Gln", "G": "Gly", "H": "His", "I": "Ile",
        "L": "Leu", "K": "Lys", "M": "Met", "F": "Phe", "P": "Pro",
        "S": "Ser", "T": "Thr", "W": "Trp", "Y": "Tyr", "V": "Val",
        "*": "Ter",
    }
    ref, pos, alt = m.groups()
    return f"p.{AA_MAP.get(ref, ref)}{pos}{AA_MAP.get(alt, alt)}"


def _get_oncotree_code(treatments: list[dict]) -> str | None:
    for t in treatments:
        for ct in (t.get("cancerTypes") or []):
            code = ct.get("code")
            if code:
                return code
    return None


def _pick_best_treatment(treatments: list[dict]) -> dict | None:
    """Return the treatment with the highest OncoKB evidence level."""
    level_order = list(_LEVEL_MAP.keys())
    sorted_treatments = sorted(
        treatments,
        key=lambda t: level_order.index(t.get("level", "")) if t.get("level") in level_order else 999,
    )
    return sorted_treatments[0] if sorted_treatments else None
