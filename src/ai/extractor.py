"""
LLM-based field extraction and record summarization.

Uses OpenAI GPT-4o (or any OpenAI-compatible API) to:
1. Generate plain-English summaries of G2P associations for clinicians
2. Extract structured fields from unstructured evidence text
3. Suggest ACMG/AMP classification when evidence is ambiguous
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

SUMMARIZE_PROMPT = """\
You are a clinical genomics assistant. Given the following genotype-to-phenotype (G2P) association record, write a concise 1-2 sentence plain-English summary suitable for a clinical oncologist.

Record:
{record_text}

Rules:
- Be factual; only state what is in the record.
- Do NOT speculate or add information not present.
- Use common clinical abbreviations where appropriate (e.g., NSCLC, FDA-approved).
- Output only the summary text, no preamble.
"""

EXTRACT_PROMPT = """\
Extract structured fields from the following clinical genomics evidence text.
Return a JSON object with keys: gene_symbol, variant_name, disease_name, drug_names (list), evidence_level (A/B/C/D or Pathogenic/VUS/Benign), association_type (Predictive/Diagnostic/Prognostic/Predisposing).

Evidence text:
{text}

Return only valid JSON. If a field is unknown, use null.
"""

CLASSIFY_PROMPT = """\
You are an expert clinical genomics curator applying ACMG/AMP variant classification guidelines.

Gene: {gene}
Variant: {variant}
Evidence summary: {evidence}

Based on the evidence, suggest the most appropriate ACMG classification:
Pathogenic | Likely_pathogenic | VUS | Likely_benign | Benign

Return a JSON object: {{"classification": "...", "rationale": "...", "confidence": 0.0-1.0}}
"""


class LLMEnricher:
    """
    Wraps OpenAI (or compatible) API for G2P record enrichment.

    Gracefully degrades: if the API is unavailable or the key is missing,
    all methods return None without raising.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.max_tokens = max_tokens
        self.temperature = temperature
        self._client = None
        self._init_client()

    def _init_client(self) -> None:
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set — LLM enrichment disabled")
            return
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
            logger.info("OpenAI client initialized: model=%s", self.model)
        except ImportError:
            logger.warning("openai package not installed — LLM enrichment disabled")

    def _chat(self, prompt: str) -> str | None:
        """Call the chat completions API and return the response text."""
        if not self._client:
            return None
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            logger.warning("OpenAI call failed: %s", exc)
            return None

    def summarize(self, record: Any) -> str | None:
        """Generate a plain-English summary for a G2PRecord."""
        record_text = getattr(record, "embedding_text", None) or str(record)
        prompt = SUMMARIZE_PROMPT.format(record_text=record_text)
        return self._chat(prompt)

    def extract_fields(self, raw_text: str) -> dict[str, Any] | None:
        """
        Extract structured G2P fields from unstructured evidence text.
        Returns a dict on success, None on failure.
        """
        prompt = EXTRACT_PROMPT.format(text=raw_text[:3000])  # token safety
        result = self._chat(prompt)
        if not result:
            return None
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            logger.warning("LLM returned non-JSON for field extraction")
            return None

    def suggest_classification(
        self,
        gene: str,
        variant: str,
        evidence_summary: str,
    ) -> dict[str, Any] | None:
        """
        Suggest ACMG variant classification from evidence.
        Returns dict with classification, rationale, confidence.
        """
        prompt = CLASSIFY_PROMPT.format(
            gene=gene,
            variant=variant,
            evidence=evidence_summary[:2000],
        )
        result = self._chat(prompt)
        if not result:
            return None
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            logger.warning("LLM returned non-JSON for classification")
            return None
