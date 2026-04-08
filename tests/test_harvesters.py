"""
Tests for harvester transform methods using mocked raw payloads.
No network calls — all external HTTP is intercepted.
"""
import pytest
from unittest.mock import MagicMock, patch

from src.harvesters.civic import CivicHarvester, _map_variant_type
from src.harvesters.oncokb import OncoKBHarvester, _infer_variant_type, _to_hgvs_p
from src.models.g2p import SourceType, VariantType, EvidenceLevel, EvidenceDirection


# ---------------------------------------------------------------------------
# Sample raw payloads matching CIViC GraphQL schema
# ---------------------------------------------------------------------------

CIVIC_RAW_EVIDENCE = {
    "id": "5432",
    "evidenceType": "PREDICTIVE",
    "evidenceLevel": "A",
    "evidenceDirection": "SUPPORTS",
    "significance": "Sensitizing",
    "description": "BRAF V600E is sensitive to vemurafenib.",
    "status": "ACCEPTED",
    "variant": {
        "id": "12",
        "name": "V600E",
        "variantTypes": [{"soName": "missense_variant"}],
        "gene": {"name": "BRAF", "entrezId": 673},
        "hgvsDescriptions": [
            "NM_004333.4:c.1799T>A",
            "NP_004324.2:p.Val600Glu",
        ],
        "clinvarIds": ["13961"],
    },
    "disease": {
        "name": "Melanoma",
        "doid": "1909",
        "diseaseUrl": "https://www.disease-ontology.org/?id=DOID:1909",
    },
    "therapies": [{"name": "Vemurafenib", "ncitId": "C64768"}],
    "source": {
        "citation": "Flaherty KT et al. NEJM 2010.",
        "pmid": "20818844",
        "title": "Inhibition of Mutated, Activated BRAF...",
    },
}

CIVIC_RAW_NO_GENE = {**CIVIC_RAW_EVIDENCE, "variant": {**CIVIC_RAW_EVIDENCE["variant"], "gene": {}}}
CIVIC_RAW_NO_DISEASE = {**CIVIC_RAW_EVIDENCE, "disease": {}}


class TestCivicHarvester:
    def setup_method(self):
        self.harvester = CivicHarvester(limit=5)

    def test_transform_valid_record(self):
        record = self.harvester.transform(CIVIC_RAW_EVIDENCE)
        assert record is not None
        assert record.variant.gene_symbol == "BRAF"
        assert record.variant.variant_name == "V600E"
        assert record.variant.hgvs_c == "NM_004333.4:c.1799T>A"
        assert record.variant.hgvs_p == "NP_004324.2:p.Val600Glu"
        assert record.phenotype.name == "Melanoma"
        assert record.phenotype.doid_id == "DOID:1909"
        assert record.evidence.evidence_level == EvidenceLevel.A
        assert record.evidence.evidence_direction == EvidenceDirection.SUPPORTS
        assert len(record.evidence.therapies) == 1
        assert record.evidence.therapies[0].name == "Vemurafenib"
        assert record.source == SourceType.CIVIC
        assert record.source_record_id == "5432"

    def test_transform_returns_none_on_missing_gene(self):
        record = self.harvester.transform(CIVIC_RAW_NO_GENE)
        assert record is None

    def test_transform_returns_none_on_missing_disease(self):
        record = self.harvester.transform(CIVIC_RAW_NO_DISEASE)
        assert record is None

    def test_transform_sets_embedding_text(self):
        record = self.harvester.transform(CIVIC_RAW_EVIDENCE)
        assert record.embedding_text is not None
        assert "BRAF" in record.embedding_text

    def test_transform_raw_payload_preserved(self):
        record = self.harvester.transform(CIVIC_RAW_EVIDENCE)
        assert record.raw_payload is not None
        assert record.raw_payload["id"] == "5432"

    def test_canonical_hash_is_deterministic(self):
        r1 = self.harvester.transform(CIVIC_RAW_EVIDENCE)
        r2 = self.harvester.transform(CIVIC_RAW_EVIDENCE)
        assert r1.canonical_hash == r2.canonical_hash


class TestCivicVariantTypeMapping:
    def test_missense_maps_to_snv(self):
        assert _map_variant_type([{"soName": "missense_variant"}]) == VariantType.SNV

    def test_fusion_maps_correctly(self):
        assert _map_variant_type([{"soName": "gene_fusion"}]) == VariantType.FUSION

    def test_indel_maps_correctly(self):
        assert _map_variant_type([{"soName": "frameshift_insertion"}]) == VariantType.INDEL

    def test_empty_maps_to_other(self):
        assert _map_variant_type([]) == VariantType.OTHER


ONCOKB_RAW = {
    "gene": {"hugoSymbol": "EGFR", "entrezGeneId": 1956},
    "name": "L858R",
    "oncogenicity": "Oncogenic",
    "mutationEffect": {
        "knownEffect": "Gain-of-function",
        "description": "L858R activates EGFR kinase.",
    },
    "treatments": [
        {
            "level": "LEVEL_1",
            "drugs": [{"drugName": "Erlotinib", "ncitCode": "C65530"}],
            "cancerTypes": [{"cancerType": "Non-Small Cell Lung Cancer", "code": "NSCLC"}],
            "pmids": ["15118073"],
        }
    ],
}


class TestOncoKBHarvester:
    def setup_method(self):
        self.harvester = OncoKBHarvester(api_key="test-key", limit=5)

    def test_transform_valid_record(self):
        record = self.harvester.transform(ONCOKB_RAW)
        assert record is not None
        assert record.variant.gene_symbol == "EGFR"
        assert record.variant.variant_name == "L858R"
        assert record.source == SourceType.ONCOKB
        assert len(record.evidence.therapies) == 1
        assert record.evidence.therapies[0].name == "Erlotinib"
        assert record.evidence.evidence_level == EvidenceLevel.A

    def test_transform_returns_none_on_missing_gene(self):
        raw = {**ONCOKB_RAW, "gene": {}}
        record = self.harvester.transform(raw)
        assert record is None

    def test_hgvs_p_generation(self):
        assert _to_hgvs_p("EGFR", "L858R") == "p.Leu858Arg"
        assert _to_hgvs_p("BRAF", "V600E") == "p.Val600Glu"
        assert _to_hgvs_p("KRAS", "G12C") == "p.Gly12Cys"
        assert _to_hgvs_p("BRAF", "Fusion") is None  # not a simple substitution

    def test_infer_variant_type(self):
        assert _infer_variant_type("L858R") == VariantType.SNV
        assert _infer_variant_type("EML4-ALK Fusion") == VariantType.FUSION
        assert _infer_variant_type("Amplification") == VariantType.AMPLIFICATION
        assert _infer_variant_type("Deletion") == VariantType.DELETION
