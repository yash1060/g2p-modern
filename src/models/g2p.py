"""
Canonical Genotype-to-Phenotype (G2P) data model.

This schema serves as the single normalized representation regardless of
which upstream source (CIViC, OncoKB, ClinVar, etc.) the record originated from.
Inspired by GA4GH Variant Representation Specification (VRS) and ClinGen data model.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class SourceType(str, Enum):
    CIVIC = "civic"
    ONCOKB = "oncokb"
    CLINVAR = "clinvar"
    CLINGEN = "clingen"
    PHARMGKB = "pharmgkb"
    COSMIC = "cosmic"
    CUSTOM = "custom"


class EvidenceLevel(str, Enum):
    """AMP/ASCO/CAP tiering for somatic variants (level A–D) plus ACMG for germline."""
    # Somatic (AMP tiers)
    A = "A"          # FDA-approved / professional guidelines
    B = "B"          # Well-powered clinical studies
    C = "C"          # Case studies / small cohorts
    D = "D"          # Pre-clinical / in vitro
    # Germline (ACMG classification)
    PATHOGENIC = "Pathogenic"
    LIKELY_PATHOGENIC = "Likely_pathogenic"
    VUS = "VUS"
    LIKELY_BENIGN = "Likely_benign"
    BENIGN = "Benign"
    # Generic
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"
    UNKNOWN = "Unknown"


class EvidenceDirection(str, Enum):
    SUPPORTS = "Supports"
    DOES_NOT_SUPPORT = "Does_not_support"
    UNKNOWN = "Unknown"


class VariantType(str, Enum):
    SNV = "SNV"
    INDEL = "Indel"
    CNV = "CNV"
    FUSION = "Fusion"
    EXPRESSION = "Expression"
    AMPLIFICATION = "Amplification"
    DELETION = "Deletion"
    OTHER = "Other"


class AssociationType(str, Enum):
    PREDICTIVE = "Predictive"       # drug response
    DIAGNOSTIC = "Diagnostic"       # disease diagnosis
    PROGNOSTIC = "Prognostic"       # outcomes
    PREDISPOSING = "Predisposing"   # germline risk
    FUNCTIONAL = "Functional"       # biological impact
    ONCOGENIC = "Oncogenic"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------

class GenomicLocation(BaseModel):
    """Genomic coordinate in GRCh38 (hg38) by default."""
    chromosome: str | None = None
    start: int | None = None
    end: int | None = None
    reference_allele: str | None = None
    alternate_allele: str | None = None
    genome_build: str = "GRCh38"

    model_config = {"extra": "allow"}


class VariantDescriptor(BaseModel):
    """Describes the genomic alteration (the 'G' in G2P)."""
    gene_symbol: str = Field(..., description="HGNC gene symbol, e.g. BRCA1")
    hgvs_g: str | None = Field(None, description="Genomic HGVS notation")
    hgvs_c: str | None = Field(None, description="Coding HGVS notation")
    hgvs_p: str | None = Field(None, description="Protein HGVS notation")
    variant_name: str | None = Field(None, description="Human-readable name, e.g. V600E")
    variant_type: VariantType = VariantType.OTHER
    location: GenomicLocation | None = None
    ncbi_gene_id: str | None = None
    ensembl_gene_id: str | None = None
    transcript_id: str | None = None
    dbsnp_id: str | None = None
    cosmic_id: str | None = None
    clinvar_id: str | None = None

    @field_validator("gene_symbol")
    @classmethod
    def uppercase_gene(cls, v: str) -> str:
        return v.strip().upper()


class PhenotypeDescriptor(BaseModel):
    """Describes the disease / phenotype (the 'P' in G2P)."""
    name: str = Field(..., description="Human-readable disease/phenotype name")
    mondo_id: str | None = Field(None, description="Monarch Disease Ontology ID")
    doid_id: str | None = Field(None, description="Disease Ontology ID")
    oncotree_code: str | None = Field(None, description="OncoTree disease code")
    mesh_id: str | None = None
    hp_id: str | None = Field(None, description="Human Phenotype Ontology ID (for germline)")


class TherapyDescriptor(BaseModel):
    """Drug / therapeutic intervention."""
    name: str
    ncit_id: str | None = None
    rxnorm_id: str | None = None
    pubchem_id: str | None = None
    interaction_type: str | None = Field(None, description="e.g. Inhibitor, Sensitizer")


class Publication(BaseModel):
    """Bibliographic reference supporting the association."""
    pmid: str | None = None
    doi: str | None = None
    title: str | None = None
    citation: str | None = None
    url: str | None = None


class Evidence(BaseModel):
    """A single piece of evidence supporting the G2P association."""
    evidence_level: EvidenceLevel = EvidenceLevel.UNKNOWN
    evidence_direction: EvidenceDirection = EvidenceDirection.UNKNOWN
    association_type: AssociationType = AssociationType.PREDICTIVE
    description: str | None = None
    significance: str | None = None
    therapies: list[TherapyDescriptor] = Field(default_factory=list)
    publications: list[Publication] = Field(default_factory=list)
    source_evidence_id: str | None = Field(None, description="Evidence ID in the originating source")
    rating: float | None = Field(None, ge=0.0, le=5.0, description="Source-specific quality rating 0-5")


# ---------------------------------------------------------------------------
# Canonical G2P Record
# ---------------------------------------------------------------------------

class G2PRecord(BaseModel):
    """
    Canonical normalized Genotype-to-Phenotype association record.

    One record represents a single (variant, phenotype, evidence_item) triple.
    Multiple evidence items for the same variant-disease pair appear as separate records
    that are linked by shared variant/phenotype identifiers.
    """

    # --- Identity ---
    id: str | None = Field(None, description="Internal UUID assigned on ingest")
    source: SourceType
    source_record_id: str = Field(..., description="Primary key in the originating source system")
    canonical_hash: str | None = Field(None, description="SHA-256 of normalized canonical fields for dedup")

    # --- Core association ---
    variant: VariantDescriptor
    phenotype: PhenotypeDescriptor
    evidence: Evidence

    # --- AI-enriched fields ---
    embedding_text: str | None = Field(
        None,
        description="Flattened text representation used to generate vector embeddings"
    )
    llm_summary: str | None = Field(
        None,
        description="LLM-generated plain-English summary of this association"
    )
    llm_extracted: bool = False

    # --- Provenance ---
    harvested_at: datetime = Field(default_factory=datetime.utcnow)
    source_updated_at: datetime | None = None
    schema_version: str = "1.0.0"

    # --- Raw original payload ---
    raw_payload: dict[str, Any] | None = Field(
        None,
        description="Original JSON from the source, kept for auditability"
    )

    model_config = {"extra": "allow"}

    @model_validator(mode="after")
    def compute_canonical_hash(self) -> "G2PRecord":
        """Compute a stable hash for deduplication across sources."""
        canonical = {
            "gene": self.variant.gene_symbol,
            "hgvs_p": self.variant.hgvs_p,
            "hgvs_c": self.variant.hgvs_c,
            "phenotype": self.phenotype.name,
            "association_type": self.evidence.association_type,
            "source": self.source,
        }
        payload = json.dumps(canonical, sort_keys=True)
        self.canonical_hash = hashlib.sha256(payload.encode()).hexdigest()
        return self

    def to_embedding_text(self) -> str:
        """Generate a flat text string suitable for embedding model input."""
        parts = [
            f"Gene: {self.variant.gene_symbol}",
            f"Variant: {self.variant.variant_name or self.variant.hgvs_p or 'unknown'}",
            f"Disease: {self.phenotype.name}",
            f"Association: {self.evidence.association_type}",
            f"Evidence level: {self.evidence.evidence_level}",
        ]
        if self.evidence.therapies:
            drugs = ", ".join(t.name for t in self.evidence.therapies)
            parts.append(f"Therapies: {drugs}")
        if self.evidence.description:
            parts.append(f"Evidence: {self.evidence.description}")
        text = ". ".join(parts)
        self.embedding_text = text
        return text

    def to_search_doc(self) -> dict[str, Any]:
        """Serialize to a flat dict suitable for OpenSearch / Elasticsearch indexing."""
        return {
            "id": self.id,
            "source": self.source,
            "source_record_id": self.source_record_id,
            "canonical_hash": self.canonical_hash,
            "gene_symbol": self.variant.gene_symbol,
            "hgvs_p": self.variant.hgvs_p,
            "hgvs_c": self.variant.hgvs_c,
            "variant_name": self.variant.variant_name,
            "variant_type": self.variant.variant_type,
            "chromosome": self.variant.location.chromosome if self.variant.location else None,
            "phenotype_name": self.phenotype.name,
            "mondo_id": self.phenotype.mondo_id,
            "oncotree_code": self.phenotype.oncotree_code,
            "association_type": self.evidence.association_type,
            "evidence_level": self.evidence.evidence_level,
            "evidence_direction": self.evidence.evidence_direction,
            "therapies": [t.name for t in self.evidence.therapies],
            "pmids": [p.pmid for p in self.evidence.publications if p.pmid],
            "llm_summary": self.llm_summary,
            "embedding_text": self.embedding_text,
            "harvested_at": self.harvested_at.isoformat(),
            "schema_version": self.schema_version,
        }


class HarvestRun(BaseModel):
    """Tracks a single harvester execution for observability."""
    source: SourceType
    started_at: datetime = Field(default_factory=datetime.utcnow)
    finished_at: datetime | None = None
    records_fetched: int = 0
    records_indexed: int = 0
    records_skipped: int = 0
    records_failed: int = 0
    error: str | None = None
    status: str = "running"  # running | success | failed
