"""Tests for the canonical G2P data model."""
import pytest
from src.models.g2p import (
    AssociationType,
    Evidence,
    EvidenceDirection,
    EvidenceLevel,
    G2PRecord,
    PhenotypeDescriptor,
    SourceType,
    TherapyDescriptor,
    VariantDescriptor,
    VariantType,
)


def make_record(**overrides) -> G2PRecord:
    defaults = dict(
        source=SourceType.CIVIC,
        source_record_id="123",
        variant=VariantDescriptor(
            gene_symbol="BRAF",
            variant_name="V600E",
            variant_type=VariantType.SNV,
            hgvs_p="p.Val600Glu",
        ),
        phenotype=PhenotypeDescriptor(name="Melanoma"),
        evidence=Evidence(
            evidence_level=EvidenceLevel.A,
            evidence_direction=EvidenceDirection.SUPPORTS,
            association_type=AssociationType.PREDICTIVE,
            therapies=[TherapyDescriptor(name="Vemurafenib")],
        ),
    )
    defaults.update(overrides)
    return G2PRecord(**defaults)


class TestG2PRecord:
    def test_canonical_hash_computed(self):
        record = make_record()
        assert record.canonical_hash is not None
        assert len(record.canonical_hash) == 64  # SHA-256 hex

    def test_same_record_same_hash(self):
        r1 = make_record()
        r2 = make_record()
        assert r1.canonical_hash == r2.canonical_hash

    def test_different_gene_different_hash(self):
        r1 = make_record()
        r2 = make_record(
            variant=VariantDescriptor(gene_symbol="EGFR", variant_name="L858R", variant_type=VariantType.SNV)
        )
        assert r1.canonical_hash != r2.canonical_hash

    def test_gene_symbol_uppercased(self):
        record = make_record(
            variant=VariantDescriptor(gene_symbol="braf", variant_name="V600E", variant_type=VariantType.SNV)
        )
        assert record.variant.gene_symbol == "BRAF"

    def test_embedding_text_generation(self):
        record = make_record()
        text = record.to_embedding_text()
        assert "BRAF" in text
        assert "Melanoma" in text
        assert "Vemurafenib" in text
        assert record.embedding_text == text

    def test_search_doc_structure(self):
        record = make_record()
        record.to_embedding_text()
        doc = record.to_search_doc()
        assert doc["gene_symbol"] == "BRAF"
        assert doc["phenotype_name"] == "Melanoma"
        assert "Vemurafenib" in doc["therapies"]
        assert doc["source"] == "civic"

    def test_search_doc_has_required_keys(self):
        record = make_record()
        doc = record.to_search_doc()
        required = [
            "id", "source", "source_record_id", "canonical_hash",
            "gene_symbol", "phenotype_name", "evidence_level",
            "association_type", "therapies", "harvested_at",
        ]
        for key in required:
            assert key in doc, f"Missing key: {key}"


class TestVariantDescriptor:
    def test_gene_symbol_stripped(self):
        v = VariantDescriptor(gene_symbol="  KRAS  ", variant_name="G12C", variant_type=VariantType.SNV)
        assert v.gene_symbol == "KRAS"


class TestEvidence:
    def test_default_evidence_level(self):
        e = Evidence()
        assert e.evidence_level == EvidenceLevel.UNKNOWN

    def test_therapies_list(self):
        e = Evidence(therapies=[TherapyDescriptor(name="Drug A"), TherapyDescriptor(name="Drug B")])
        assert len(e.therapies) == 2
