"""
Retrieval-Augmented Generation (RAG) pipeline for natural language G2P querying.

Flow:
  User NL question
    → Embed question (OpenAI text-embedding-3-small)
    → Vector search (in-memory FAISS for POC; swap with Pinecone/Weaviate in prod)
    → Retrieve top-K G2P records
    → Construct LLM prompt with retrieved context
    → GPT-4o generates structured + plain-English response

In production, replace FAISS with:
  - Pinecone (managed, scalable)
  - Weaviate (open-source, HIPAA-compliant deployable)
  - pgvector (PostgreSQL extension, easiest for existing PG users)
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

RAG_SYSTEM_PROMPT = """\
You are G2P-AI, an expert clinical genomics assistant.  You answer questions about
genotype-to-phenotype associations using only the retrieved evidence records provided.

Rules:
- Base answers strictly on the provided records; never fabricate.
- Cite source IDs when making specific claims.
- If the evidence is insufficient, say so clearly.
- Return a JSON response with keys:
    "answer"      : plain-English answer for clinicians
    "records_used": list of source_record_ids you cited
    "confidence"  : one of "high" | "medium" | "low"
    "caveats"     : any important limitations or conflicts in the evidence
"""

RAG_USER_TEMPLATE = """\
Question: {question}

Retrieved G2P Records:
{records_text}

Answer in JSON format as instructed.
"""


@dataclass
class RAGResponse:
    answer: str
    records_used: list[str] = field(default_factory=list)
    confidence: str = "low"
    caveats: str = ""
    raw_records: list[dict[str, Any]] = field(default_factory=list)


class G2PRagPipeline:
    """
    RAG pipeline for natural language G2P queries.

    Uses an in-memory FAISS index for the POC.  The index is populated
    from the OpenSearch-indexed records at startup or on demand.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        embedding_model: str = "text-embedding-3-small",
        api_key: str | None = None,
        top_k: int = 5,
    ) -> None:
        self.model = model
        self.embedding_model = embedding_model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.top_k = top_k
        self._client = None
        self._documents: list[dict[str, Any]] = []
        self._embeddings: list[list[float]] = []
        self._faiss_index = None
        self._init_client()

    def _init_client(self) -> None:
        if not self.api_key:
            logger.warning("OPENAI_API_KEY not set — RAG pipeline disabled")
            return
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        except ImportError:
            logger.warning("openai not installed")

    # ------------------------------------------------------------------
    # Index building
    # ------------------------------------------------------------------

    def add_documents(self, docs: list[dict[str, Any]]) -> None:
        """Add G2P search documents to the vector index."""
        if not self._client:
            return

        texts = [
            doc.get("embedding_text") or _doc_to_text(doc)
            for doc in docs
        ]

        logger.info("Embedding %d documents for RAG index...", len(texts))
        embeddings = self._embed_batch(texts)

        self._documents.extend(docs)
        self._embeddings.extend(embeddings)
        self._rebuild_faiss()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts using the OpenAI embedding model."""
        if not self._client:
            return [[] for _ in texts]
        try:
            response = self._client.embeddings.create(
                model=self.embedding_model,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as exc:
            logger.warning("Embedding failed: %s", exc)
            return [[] for _ in texts]

    def _rebuild_faiss(self) -> None:
        """Rebuild the FAISS index from current embeddings."""
        if not self._embeddings or not self._embeddings[0]:
            return
        try:
            import faiss
            import numpy as np

            dim = len(self._embeddings[0])
            index = faiss.IndexFlatIP(dim)  # inner product = cosine sim on normalized vecs
            matrix = np.array(self._embeddings, dtype="float32")
            # L2-normalize for cosine similarity via inner product
            faiss.normalize_L2(matrix)
            index.add(matrix)
            self._faiss_index = index
            logger.info("FAISS index built: %d vectors, dim=%d", index.ntotal, dim)
        except ImportError:
            logger.warning("faiss-cpu not installed — falling back to keyword search")
            self._faiss_index = None

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, question: str) -> RAGResponse:
        """Answer a natural language question using RAG."""
        if not self._client:
            return RAGResponse(
                answer="AI query unavailable: OpenAI API key not configured.",
                confidence="low",
            )

        # 1. Retrieve relevant documents
        retrieved = self._retrieve(question)

        if not retrieved:
            return RAGResponse(
                answer="No relevant G2P records found for your query.",
                confidence="low",
                caveats="The knowledge base may not contain data relevant to this query.",
            )

        # 2. Build prompt context
        records_text = _format_records_for_prompt(retrieved)
        user_message = RAG_USER_TEMPLATE.format(
            question=question,
            records_text=records_text,
        )

        # 3. Call LLM
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                max_tokens=1024,
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            result_text = response.choices[0].message.content.strip()
            result = json.loads(result_text)
        except Exception as exc:
            logger.warning("RAG LLM call failed: %s", exc)
            return RAGResponse(answer=f"LLM error: {exc}", confidence="low")

        return RAGResponse(
            answer=result.get("answer", ""),
            records_used=result.get("records_used", []),
            confidence=result.get("confidence", "low"),
            caveats=result.get("caveats", ""),
            raw_records=retrieved,
        )

    def _retrieve(self, question: str) -> list[dict[str, Any]]:
        """Retrieve top-K relevant documents for a question."""
        if not self._documents:
            return []

        if self._faiss_index is not None:
            return self._retrieve_faiss(question)
        else:
            return self._retrieve_keyword(question)

    def _retrieve_faiss(self, question: str) -> list[dict[str, Any]]:
        """Vector similarity search via FAISS."""
        import faiss
        import numpy as np

        q_embedding = self._embed_batch([question])
        if not q_embedding or not q_embedding[0]:
            return []

        q_vec = np.array([q_embedding[0]], dtype="float32")
        faiss.normalize_L2(q_vec)
        distances, indices = self._faiss_index.search(q_vec, self.top_k)

        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self._documents):
                results.append(self._documents[idx])
        return results

    def _retrieve_keyword(self, question: str) -> list[dict[str, Any]]:
        """Simple keyword overlap fallback when FAISS is not available."""
        q_words = set(question.lower().split())
        scored: list[tuple[float, dict]] = []
        for doc in self._documents:
            text = (doc.get("embedding_text") or "").lower()
            overlap = sum(1 for w in q_words if w in text)
            if overlap > 0:
                scored.append((overlap, doc))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [doc for _, doc in scored[: self.top_k]]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _doc_to_text(doc: dict[str, Any]) -> str:
    parts = [
        f"Gene: {doc.get('gene_symbol', '')}",
        f"Variant: {doc.get('variant_name', '')}",
        f"Disease: {doc.get('phenotype_name', '')}",
        f"Evidence: {doc.get('evidence_level', '')}",
        f"Association: {doc.get('association_type', '')}",
        f"Therapies: {', '.join(doc.get('therapies', []))}",
    ]
    return ". ".join(p for p in parts if p.split(": ")[1])


def _format_records_for_prompt(docs: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for i, doc in enumerate(docs, 1):
        lines.append(
            f"[{i}] ID={doc.get('source_record_id')} Source={doc.get('source')}\n"
            f"    Gene={doc.get('gene_symbol')} Variant={doc.get('variant_name')}\n"
            f"    Disease={doc.get('phenotype_name')} Level={doc.get('evidence_level')}\n"
            f"    Therapies={doc.get('therapies')} Direction={doc.get('evidence_direction')}\n"
            f"    Summary={doc.get('llm_summary') or doc.get('embedding_text', '')[:200]}"
        )
    return "\n\n".join(lines)
