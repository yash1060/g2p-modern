"""
Abstract base class for all data source harvesters.

Each harvester is responsible for:
1. Fetching raw records from its upstream source (REST, GraphQL, FTP, etc.)
2. Transforming raw data into canonical G2PRecord instances
3. Reporting metrics (records fetched, failed, skipped)

Harvesters are intentionally stateless — they receive configuration and
emit G2PRecord objects. Persistence and indexing happen in the pipeline layer.
"""
from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Generator
from datetime import datetime
from typing import Any

import httpx

from src.models.g2p import G2PRecord, HarvestRun, SourceType

logger = logging.getLogger(__name__)


class HarvesterError(Exception):
    """Raised when a harvester encounters an unrecoverable error."""


class BaseHarvester(ABC):
    """
    Abstract base harvester.  Subclasses implement `fetch_raw` and `transform`.
    """

    source: SourceType
    base_url: str
    default_page_size: int = 500

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout: int = 60,
        max_retries: int = 3,
        limit: int | None = None,
    ) -> None:
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.limit = limit  # optional cap for testing/dev
        self._run = HarvestRun(source=self.source)
        self._client = self._build_client()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def fetch_raw(self) -> Generator[dict[str, Any], None, None]:
        """
        Yield raw record dicts from the upstream source.
        Handles pagination internally.
        """

    @abstractmethod
    def transform(self, raw: dict[str, Any]) -> G2PRecord | None:
        """
        Transform a single raw record dict into a canonical G2PRecord.
        Return None to skip the record (e.g., insufficient data).
        """

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def harvest(self) -> Generator[G2PRecord, None, None]:
        """
        Main entry point.  Iterates raw records, transforms, and yields
        validated G2PRecord objects.  Tracks metrics in self._run.
        """
        logger.info("Starting harvest: source=%s", self.source)
        count = 0

        for raw in self.fetch_raw():
            if self.limit and count >= self.limit:
                logger.info("Limit of %d records reached — stopping harvest.", self.limit)
                break

            try:
                record = self.transform(raw)
                if record is None:
                    self._run.records_skipped += 1
                    continue
                self._run.records_fetched += 1
                count += 1
                yield record
            except Exception as exc:
                self._run.records_failed += 1
                logger.warning("Transform error for source=%s: %s", self.source, exc)

        self._run.finished_at = datetime.utcnow()
        self._run.status = "success"
        logger.info(
            "Harvest complete: source=%s fetched=%d skipped=%d failed=%d",
            self.source,
            self._run.records_fetched,
            self._run.records_skipped,
            self._run.records_failed,
        )

    @property
    def run_stats(self) -> HarvestRun:
        return self._run

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _build_client(self) -> httpx.Client:
        headers: dict[str, str] = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return httpx.Client(
            headers=headers,
            timeout=self.timeout,
            follow_redirects=True,
        )

    def _get(self, url: str, params: dict | None = None) -> dict[str, Any]:
        """HTTP GET with exponential-backoff retry."""
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.get(url, params=params)
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 429:
                    logger.warning("Rate limited — sleeping %.1fs (attempt %d)", delay, attempt)
                    time.sleep(delay)
                    delay *= 2
                elif exc.response.status_code >= 500:
                    logger.warning("Server error %d — retrying (attempt %d)", exc.response.status_code, attempt)
                    time.sleep(delay)
                    delay *= 2
                else:
                    raise HarvesterError(f"HTTP {exc.response.status_code}: {url}") from exc
            except httpx.RequestError as exc:
                logger.warning("Request error — retrying (attempt %d): %s", attempt, exc)
                time.sleep(delay)
                delay *= 2

        raise HarvesterError(f"Failed after {self.max_retries} retries: {url}")

    def _post(self, url: str, payload: dict) -> dict[str, Any]:
        """HTTP POST with retry for GraphQL endpoints."""
        delay = 2.0
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self._client.post(url, json=payload)
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                logger.warning("POST error (attempt %d): %s", attempt, exc)
                time.sleep(delay)
                delay *= 2

        raise HarvesterError(f"POST failed after {self.max_retries} retries: {url}")
