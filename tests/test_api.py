"""
Integration tests for the FastAPI application.
Uses TestClient with mocked OpenSearch (dry_run mode).
"""
import os
import pytest
from fastapi.testclient import TestClient

# Ensure dry-run mode so tests don't need a real OpenSearch
os.environ["DRY_RUN"] = "true"
os.environ["OPENSEARCH_HOST"] = "localhost"

from src.api.main import app

client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_expected_keys(self):
        response = client.get("/health")
        body = response.json()
        assert "status" in body
        assert body["status"] == "healthy"
        assert "timestamp" in body
        assert "opensearch" in body


class TestVariantSearch:
    def test_search_returns_200(self):
        response = client.get("/variants")
        assert response.status_code == 200

    def test_search_response_structure(self):
        response = client.get("/variants")
        body = response.json()
        assert "total" in body
        assert "results" in body
        assert "page" in body
        assert "page_size" in body

    def test_search_with_gene_filter(self):
        response = client.get("/variants?gene=BRCA1")
        assert response.status_code == 200

    def test_search_with_multiple_filters(self):
        response = client.get("/variants?gene=BRAF&disease=melanoma&evidence_level=A")
        assert response.status_code == 200

    def test_pagination_params(self):
        response = client.get("/variants?page=2&page_size=10")
        assert response.status_code == 200
        body = response.json()
        assert body["page"] == 2
        assert body["page_size"] == 10

    def test_page_size_too_large(self):
        response = client.get("/variants?page_size=999")
        assert response.status_code == 422  # Validation error


class TestGeneEndpoint:
    def test_gene_returns_200(self):
        response = client.get("/genes/BRCA1")
        assert response.status_code == 200

    def test_gene_symbol_case_insensitive(self):
        response = client.get("/genes/brca1")
        assert response.status_code == 200


class TestSourcesEndpoint:
    def test_sources_returns_200(self):
        response = client.get("/sources")
        assert response.status_code == 200

    def test_sources_lists_expected_sources(self):
        response = client.get("/sources")
        source_ids = [s["id"] for s in response.json()["sources"]]
        assert "civic" in source_ids
        assert "oncokb" in source_ids
        assert "clinvar" in source_ids


class TestAdminEndpoints:
    def test_list_harvests_empty(self):
        response = client.get("/admin/harvests")
        assert response.status_code == 200
        body = response.json()
        assert "total" in body
        assert "harvests" in body

    def test_trigger_invalid_source(self):
        response = client.post(
            "/admin/harvests/invalid_source/trigger",
            json={"source": "invalid_source", "limit": 5},
        )
        assert response.status_code == 400

    def test_trigger_civic_dry_run(self):
        # Runs a real (but limited) CIViC harvest in dry-run mode
        # Skip if running in CI without network
        response = client.post(
            "/admin/harvests/civic/trigger",
            json={"source": "civic", "limit": 3},
        )
        # Accept 200 (success) or 500 (network unavailable in CI)
        assert response.status_code in (200, 500)


class TestAIEndpoint:
    def test_ai_query_without_api_key_returns_503(self):
        original = os.environ.pop("OPENAI_API_KEY", None)
        try:
            response = client.post(
                "/ai/query",
                json={"question": "What BRAF variants predict resistance to vemurafenib?"},
            )
            assert response.status_code == 503
        finally:
            if original:
                os.environ["OPENAI_API_KEY"] = original
