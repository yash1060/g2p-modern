"""
ClinVar harvester using NCBI E-utilities REST API.

Retrieves germline variant-disease associations (ClinVarSet) via the
NCBI eSearch + eFetch pipeline.  Focuses on pathogenic/likely-pathogenic
classifications with supporting evidence.

NCBI API docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
Rate limits: 10 req/s with API key; 3 req/s without.
"""
from __future__ import annotations

import logging
import time
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Generator
from typing import Any

from src.models.g2p import (
    AssociationType,
    Evidence,
    EvidenceDirection,
    EvidenceLevel,
    G2PRecord,
    GenomicLocation,
    PhenotypeDescriptor,
    Publication,
    SourceType,
    VariantDescriptor,
    VariantType,
)

from .base import BaseHarvester

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_CLINSIG_MAP: dict[str, EvidenceLevel] = {
    "Pathogenic": EvidenceLevel.PATHOGENIC,
    "Likely pathogenic": EvidenceLevel.LIKELY_PATHOGENIC,
    "Uncertain significance": EvidenceLevel.VUS,
    "Likely benign": EvidenceLevel.LIKELY_BENIGN,
    "Benign": EvidenceLevel.BENIGN,
}


class ClinVarHarvester(BaseHarvester):
    """
    Harvests pathogenic and likely-pathogenic ClinVar records via NCBI E-utilities.
    Uses a configurable search query (default: cancer-related genes).
    """

    source = SourceType.CLINVAR
    base_url = ESEARCH_URL

    # Target gene list for the POC — expand as needed
    CANCER_GENES = [
        "BRCA1", "BRCA2", "TP53", "EGFR", "KRAS", "ALK",
        "MET", "PTEN", "PIK3CA", "APC", "MLH1", "MSH2",
    ]

    def __init__(self, *, genes: list[str] | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.genes = genes or self.CANCER_GENES

    def fetch_raw(self) -> Generator[dict[str, Any], None, None]:
        """
        For each gene, search ClinVar for pathogenic variants and fetch XML details.
        Yields parsed variant dicts.
        """
        for gene in self.genes:
            query = (
                f'"{gene}"[gene] AND '
                f'("Pathogenic"[clinsig] OR "Likely pathogenic"[clinsig])'
            )
            ids = self._esearch(query)
            logger.info("ClinVar: gene=%s found=%d variants", gene, len(ids))

            # Fetch in batches of 200
            batch_size = 200
            for i in range(0, len(ids), batch_size):
                batch = ids[i : i + batch_size]
                records = self._efetch(batch)
                yield from records
                time.sleep(0.1)  # be polite to NCBI

    def transform(self, raw: dict[str, Any]) -> G2PRecord | None:
        gene_symbol = raw.get("gene_symbol", "").strip()
        if not gene_symbol:
            return None

        disease_name = raw.get("disease_name", "").strip()
        if not disease_name or disease_name.lower() in ("not provided", "not specified"):
            return None

        clinsig = raw.get("clinical_significance", "")

        variant = VariantDescriptor(
            gene_symbol=gene_symbol,
            hgvs_c=raw.get("hgvs_c"),
            hgvs_p=raw.get("hgvs_p"),
            variant_name=raw.get("variant_name"),
            variant_type=_map_mol_consequence(raw.get("molecular_consequence", "")),
            clinvar_id=raw.get("clinvar_id"),
            dbsnp_id=raw.get("dbsnp_id"),
            location=GenomicLocation(
                chromosome=raw.get("chromosome"),
                start=raw.get("start"),
                end=raw.get("stop"),
                reference_allele=raw.get("ref_allele"),
                alternate_allele=raw.get("alt_allele"),
            ),
        )

        phenotype = PhenotypeDescriptor(
            name=disease_name,
            mondo_id=raw.get("mondo_id"),
            mesh_id=raw.get("mesh_id"),
        )

        pmids = raw.get("pmids", [])
        publications = [Publication(pmid=p) for p in pmids]

        evidence = Evidence(
            evidence_level=_CLINSIG_MAP.get(clinsig, EvidenceLevel.UNKNOWN),
            evidence_direction=EvidenceDirection.SUPPORTS,
            association_type=AssociationType.PREDISPOSING,
            description=raw.get("description"),
            significance=clinsig,
            publications=publications,
            source_evidence_id=raw.get("clinvar_id"),
        )

        record = G2PRecord(
            id=str(uuid.uuid4()),
            source=SourceType.CLINVAR,
            source_record_id=raw.get("clinvar_id", ""),
            variant=variant,
            phenotype=phenotype,
            evidence=evidence,
            raw_payload=raw,
        )
        record.to_embedding_text()
        return record

    # ------------------------------------------------------------------
    # Private: NCBI E-utilities helpers
    # ------------------------------------------------------------------

    def _esearch(self, query: str) -> list[str]:
        """Return list of ClinVar IDs matching the query."""
        params = {
            "db": "clinvar",
            "term": query,
            "retmax": 10000,
            "retmode": "json",
        }
        if self.api_key:
            params["api_key"] = self.api_key

        data = self._get(ESEARCH_URL, params=params)
        return data.get("esearchresult", {}).get("idlist", [])

    def _efetch(self, ids: list[str]) -> list[dict[str, Any]]:
        """Fetch and parse ClinVarSet XML for a batch of IDs."""
        params = {
            "db": "clinvar",
            "id": ",".join(ids),
            "rettype": "clinvarset",
            "retmode": "xml",
        }
        if self.api_key:
            params["api_key"] = self.api_key

        response = self._client.get(EFETCH_URL, params=params)
        response.raise_for_status()
        return _parse_clinvarset_xml(response.text)


def _parse_clinvarset_xml(xml_text: str) -> list[dict[str, Any]]:
    """Parse ClinVarSet XML into a list of flat record dicts."""
    records: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("XML parse error: %s", exc)
        return records

    for cvs in root.findall(".//ClinVarSet"):
        rec: dict[str, Any] = {}

        # ClinVar ID
        accession = cvs.find(".//ClinVarAccession[@Type='RCV']")
        rec["clinvar_id"] = accession.get("Acc") if accession is not None else None

        # Clinical significance
        clinsig_el = cvs.find(".//ClinicalSignificance/Description")
        rec["clinical_significance"] = clinsig_el.text if clinsig_el is not None else ""

        # Gene
        gene_el = cvs.find(".//Gene")
        rec["gene_symbol"] = gene_el.get("Symbol", "") if gene_el is not None else ""

        # Variant name
        name_el = cvs.find(".//Name")
        rec["variant_name"] = name_el.text if name_el is not None else None

        # HGVS
        for hgvs_el in cvs.findall(".//HGVSlist/HGVS"):
            hgvs_type = hgvs_el.get("Type", "")
            hgvs_text = hgvs_el.text or ""
            if hgvs_type == "coding" and ":c." in hgvs_text:
                rec["hgvs_c"] = hgvs_text
            elif hgvs_type == "protein" and ":p." in hgvs_text:
                rec["hgvs_p"] = hgvs_text

        # Disease/phenotype
        trait_el = cvs.find(".//TraitSet/Trait/Name/ElementValue[@Type='Preferred']")
        rec["disease_name"] = trait_el.text if trait_el is not None else ""

        # Genomic location
        seq_loc = cvs.find(".//SequenceLocation[@Assembly='GRCh38']")
        if seq_loc is not None:
            rec["chromosome"] = seq_loc.get("Chr")
            rec["start"] = int(seq_loc.get("start", 0)) or None
            rec["stop"] = int(seq_loc.get("stop", 0)) or None
            rec["ref_allele"] = seq_loc.get("referenceAllele")
            rec["alt_allele"] = seq_loc.get("alternateAllele")

        # dbSNP
        dbsnp_el = cvs.find(".//XRef[@DB='dbSNP']")
        rec["dbsnp_id"] = f"rs{dbsnp_el.get('ID')}" if dbsnp_el is not None else None

        # PMIDs
        rec["pmids"] = [
            el.get("ID")
            for el in cvs.findall(".//Citation/ID[@Source='PubMed']")
            if el.get("ID")
        ]

        if rec.get("gene_symbol") and rec.get("disease_name"):
            records.append(rec)

    return records


def _map_mol_consequence(consequence: str) -> VariantType:
    c = consequence.lower()
    if "missense" in c or "synonymous" in c or "stop" in c:
        return VariantType.SNV
    if "frameshift" in c or "indel" in c:
        return VariantType.INDEL
    if "deletion" in c and "large" in c:
        return VariantType.DELETION
    return VariantType.SNV
