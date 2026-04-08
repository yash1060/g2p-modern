# G2P-Modern: Genotype-to-Phenotype Aggregator (Modern Cloud & AI-Enabled)

A next-generation reimagining of the [OHSU g2p-aggregator](https://github.com/ohsu-comp-bio/g2p-aggregator) using a modern cloud-native, AI-enabled architecture. This system harvests, normalizes, and serves clinical genomic variant-to-phenotype associations from multiple authoritative databases.

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Architecture Approaches](#architecture-approaches)
   - [Approach A: Serverless Event-Driven (Recommended)](#approach-a-serverless-event-driven-recommended)
   - [Approach B: Kubernetes Microservices](#approach-b-kubernetes-microservices)
   - [Approach C: Modern Data Lakehouse + GraphQL](#approach-c-modern-data-lakehouse--graphql)
3. [Chosen Architecture: Deep Dive](#chosen-architecture-deep-dive)
4. [Data Flow](#data-flow)
5. [AI Integration](#ai-integration)
6. [Implementation Challenges & Solutions](#implementation-challenges--solutions)
7. [POC: Quick Start](#poc-quick-start)
8. [Project Structure](#project-structure)
9. [API Reference](#api-reference)

---

## System Overview

The **g2p-aggregator** ingests variant-phenotype associations from sources such as:

| Source | Type | Update Freq |
|--------|------|-------------|
| **CIViC** | Cancer somatic variants | Daily |
| **OncoKB** | Oncology evidence-based | Weekly |
| **ClinVar** | Germline clinical significance | Monthly |
| **ClinGen** | Gene-disease validity | Weekly |
| **PharmGKB** | Pharmacogenomics | Monthly |
| **Cosmic** | Cancer mutations | Quarterly |
| **dbSNP** | Common variants | Quarterly |

**Core responsibilities:**
- Harvest data from each source on a schedule
- Normalize to a canonical G2P record schema
- Deduplicate and harmonize conflicting evidence
- Index for sub-second search and retrieval
- Expose a REST + GraphQL API
- Enable AI-powered natural language querying

---

## Architecture Approaches

### Approach A: Serverless Event-Driven (Recommended)

```
┌─────────────────────────────────────────────────────────────────────┐
│                          CLOUD PLATFORM (AWS / GCP / Azure)         │
│                                                                     │
│  ┌──────────────┐    ┌──────────────┐    ┌─────────────────────┐   │
│  │  Scheduler   │───▶│  Harvester   │───▶│  Message Queue      │   │
│  │ (EventBridge │    │  Functions   │    │  (SQS / Pub/Sub)    │   │
│  │  / Cloud     │    │  (Lambda /   │    │                     │   │
│  │  Scheduler)  │    │  Cloud Run)  │    └──────────┬──────────┘   │
│  └──────────────┘    └──────────────┘               │              │
│                                                      ▼              │
│  ┌──────────────────────────────────────────────────────────────┐  │
│  │               Normalization & Enrichment Pipeline            │  │
│  │  Lambda/Cloud Functions → Pydantic Validation → LLM Enrich  │  │
│  └──────────────────────────┬─────────────────────────────────┘  │
│                              │                                      │
│              ┌───────────────┼───────────────┐                     │
│              ▼               ▼               ▼                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐            │
│  │ OpenSearch   │  │  S3 / GCS    │  │  PostgreSQL  │            │
│  │ (Search &    │  │  Data Lake   │  │  (Relational │            │
│  │  Analytics)  │  │  (Raw +      │  │   metadata)  │            │
│  │              │  │  Processed)  │  │              │            │
│  └──────┬───────┘  └──────────────┘  └──────────────┘            │
│         │                                                           │
│         ▼                                                           │
│  ┌──────────────────────────────────────┐                          │
│  │    API Layer (FastAPI on Lambda /    │                          │
│  │    API Gateway)                      │                          │
│  │    + AI Query Layer (LLM + RAG)      │                          │
│  └──────────────────────────────────────┘                          │
└─────────────────────────────────────────────────────────────────────┘
```

**Stack:** AWS Lambda / GCP Cloud Run, SQS/Pub-Sub, OpenSearch, S3/GCS, RDS PostgreSQL, FastAPI, OpenAI/Bedrock

**Pros:**
- Near-zero operational overhead — no servers to manage
- Auto-scaling: each harvester scales independently
- Pay-per-use: cost-efficient for scheduled batch workloads
- Rapid iteration: deploy individual harvesters independently

**Cons:**
- Cold start latency for infrequent invocations
- 15-minute Lambda limit requires chunked harvesting design
- Vendor lock-in risk (mitigated with abstraction layers)

---

### Approach B: Kubernetes Microservices

```
┌─────────────────────────────────────────────────────────────┐
│                     Kubernetes Cluster (EKS / GKE / AKS)   │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌─────────────┐   │
│  │   Airflow    │───▶│  Harvester   │───▶│   Kafka     │   │
│  │ (Orchestrate)│    │  Pods (one   │───▶│  (Event     │   │
│  │              │    │  per source) │    │   Stream)   │   │
│  └──────────────┘    └──────────────┘    └──────┬──────┘   │
│                                                  │          │
│                                         ┌────────▼───────┐  │
│                                         │  Flink / Spark │  │
│                                         │  Streaming     │  │
│                                         │  Normalizer    │  │
│                                         └────────┬───────┘  │
│                                                  │          │
│                              ┌───────────────────┼──────┐  │
│                              ▼                   ▼      ▼  │
│                    ┌──────────────┐  ┌────────┐  ┌──────┐  │
│                    │ Elasticsearch│  │  MinIO │  │  PG  │  │
│                    │ (7-node HA)  │  │ (S3-   │  │ Meta │  │
│                    │              │  │  compat)│  │  DB  │  │
│                    └──────────────┘  └────────┘  └──────┘  │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  FastAPI + GraphQL Gateway (replicated, HPA)        │   │
│  │  + Ollama / vLLM sidecar for on-prem AI inference   │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

**Stack:** Kubernetes, Apache Airflow, Kafka, Flink, Elasticsearch, FastAPI, Strawberry GraphQL, Ollama/vLLM

**Pros:**
- Full control over infrastructure; no vendor lock-in
- Real-time streaming with Kafka + Flink
- On-premise AI inference with Ollama (important for PHI/genomic data compliance)
- Ideal for organizations with existing K8s expertise

**Cons:**
- High operational complexity (cluster management, Kafka tuning)
- Significantly higher infrastructure cost at low scale
- Longer time-to-production

---

### Approach C: Modern Data Lakehouse + GraphQL

```
┌────────────────────────────────────────────────────────────────┐
│                 Modern Data Lakehouse Architecture             │
│                                                                │
│  ┌──────────────┐    ┌──────────────────────────────────────┐  │
│  │   Prefect /  │───▶│  Harvester Tasks (Python, DLT)       │  │
│  │   Dagster    │    │  → Bronze Layer (Raw JSON in Delta)  │  │
│  │  (Orchestr.) │    └────────────────┬─────────────────────┘  │
│  └──────────────┘                     │                         │
│                                       ▼                         │
│                          ┌────────────────────────┐            │
│                          │  dbt Transformations   │            │
│                          │  Bronze → Silver → Gold│            │
│                          │  (Delta Lake / Iceberg)│            │
│                          └────────────┬───────────┘            │
│                                       │                         │
│              ┌────────────────────────┼────────────────┐        │
│              ▼                        ▼                ▼        │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────┐  │
│  │  Databricks SQL  │  │  OpenSearch /    │  │  Vector DB   │  │
│  │  / BigQuery /    │  │  Typesense       │  │  (Pinecone / │  │
│  │  Snowflake       │  │  (Search Layer)  │  │  Weaviate)   │  │
│  └──────────────────┘  └──────────────────┘  └──────┬───────┘  │
│                                                      │          │
│  ┌────────────────────────────────────────────────┐  │          │
│  │  Hasura / Strawberry GraphQL API               │◀─┘          │
│  │  + LangChain RAG Pipeline (NL→Query)          │             │
│  └────────────────────────────────────────────────┘             │
└────────────────────────────────────────────────────────────────┘
```

**Stack:** Dagster/Prefect, dbt, Delta Lake/Iceberg, Databricks/BigQuery, Weaviate, GraphQL, LangChain

**Pros:**
- Best for analytics and ML research use cases
- Full lineage tracking (bronze/silver/gold medallion)
- Excellent for large-scale batch analytics and ML feature engineering
- Semantic search via vector embeddings natively integrated

**Cons:**
- Higher latency for real-time queries (not sub-second)
- More complex for simple operational lookups
- Databricks/Snowflake licensing cost

---

## Chosen Architecture: Deep Dive

**We recommend Approach A (Serverless Event-Driven)** for most teams, enhanced with a Vector DB for AI search. Here is the detailed design:

### Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Scheduler** | AWS EventBridge / GCP Cloud Scheduler | Trigger harvesters on cron |
| **Harvesters** | Python on AWS Lambda / Cloud Run | Fetch data from each source |
| **Message Queue** | AWS SQS FIFO / GCP Pub-Sub | Decouple harvest from processing |
| **Normalizer** | Python Lambda / Cloud Function | Validate & canonicalize records |
| **Search Index** | Amazon OpenSearch / Elasticsearch | Full-text & structured queries |
| **Vector Store** | Pinecone / Weaviate / pgvector | Semantic similarity search |
| **Data Lake** | S3 / GCS with Parquet/Delta | Raw + processed archive |
| **Metadata DB** | PostgreSQL (RDS Aurora) | Source configs, run history |
| **API** | FastAPI on Lambda/Cloud Run | REST endpoints |
| **AI Layer** | LangChain + OpenAI / AWS Bedrock | NL querying, summarization |
| **Observability** | OpenTelemetry + Grafana Cloud | Metrics, traces, alerts |
| **Auth** | AWS Cognito / Auth0 | JWT-based API auth |

---

## Data Flow

```
[External Sources]
      │
      ▼  (HTTP/FTP/API)
[Harvester Function]
  - Paginated fetch
  - Retry with exponential backoff
  - Checksum deduplication
      │
      ▼  (raw JSON → SQS)
[Normalization Pipeline]
  - Pydantic validation
  - HGVS variant normalization (using biocommons/hgvs)
  - Evidence grading (AMP/ACMG tier mapping)
  - LLM-assisted field extraction for unstructured evidence text
      │
      ├──▶ [OpenSearch] ← Structured search index
      ├──▶ [Weaviate/pgvector] ← Semantic embeddings (ada-002)
      └──▶ [S3 Parquet] ← Long-term archive
                │
                ▼
          [FastAPI Layer]
            /variants  → OpenSearch query
            /ai/query  → LangChain RAG → Vector store + LLM
            /evidence  → PostgreSQL
                │
                ▼
          [API Consumers]
           - Clinical decision tools
           - Research pipelines
           - Web UI dashboard
```

---

## AI Integration

### 1. Natural Language Query (RAG Pipeline)
Users ask: *"What variants in BRCA1 have strong evidence for breast cancer therapy resistance?"*

```
NL Query → OpenAI Embeddings → Vector Search (top-K)
         → Retrieved G2P Records → LLM Prompt Context
         → Structured JSON Response + Plain-English Summary
```

### 2. LLM-Assisted Field Extraction
For sources with unstructured evidence text (e.g., CIViC evidence statements):
- Send raw text to GPT-4o / Claude 3 with extraction prompt
- Extract: drug names, cancer types, variant effect, evidence level
- Store structured output alongside raw text

### 3. Variant Classification Assist
- Use an LLM to suggest ACMG/AMP classification given evidence summary
- Flag conflicting classifications across sources for human review

### 4. Automated Change Summaries
- When a source updates, compare new vs previous records
- LLM generates a human-readable diff summary for clinical curators

---

## Implementation Challenges & Solutions

| Challenge | Solution |
|-----------|----------|
| **Schema heterogeneity** across sources | Canonical Pydantic model + per-source transformer |
| **Variant representation** (HGVS, VCF, SPDI) | `biocommons/hgvs` + VariantValidator normalization |
| **Data freshness vs. cost** | Differential harvesting with ETag/Last-Modified headers |
| **Deduplication** of equivalent records | SHA-256 hash on normalized canonical fields |
| **PHI / HIPAA compliance** for clinical use | No raw patient data; VPC isolation; KMS encryption at rest |
| **LLM hallucination** in clinical context | RAG grounding; confidence thresholds; human-in-loop review |
| **Rate limiting** by source APIs | Token bucket per harvester; exponential backoff; off-peak scheduling |
| **Elasticsearch index drift** over time | Versioned index aliases; zero-downtime re-indexing strategy |
| **Oncology terminology variance** | OMOP CDM + NCI Thesaurus mapping for disease/drug concepts |
| **Cold start latency** on Lambda | Provisioned concurrency for API functions; lazy harvester functions acceptable |

---

## POC: Quick Start

### Prerequisites
- Docker + Docker Compose
- Python 3.11+
- OpenAI API key (for AI features)

### Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/g2p-modern.git
cd g2p-modern

# Copy and configure environment
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# Start all services (OpenSearch + PostgreSQL + API)
docker compose up -d

# Install Python dependencies
pip install -r requirements.txt

# Run a harvest from CIViC
python -m src.harvesters.civic --limit 100

# Start the API server
uvicorn src.api.main:app --reload --port 8000

# Open API docs
# http://localhost:8000/docs
```

### Example API Calls

```bash
# Search for BRCA1 variants
curl "http://localhost:8000/variants?gene=BRCA1&disease=breast+cancer"

# AI natural language query
curl -X POST "http://localhost:8000/ai/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What EGFR variants predict resistance to erlotinib?"}'

# Get harvest status
curl "http://localhost:8000/admin/harvests"
```

---

## Project Structure

```
g2p-modern/
├── src/
│   ├── models/          # Pydantic schemas (canonical G2P record)
│   ├── harvesters/      # One module per data source
│   │   ├── base.py      # Abstract harvester class
│   │   ├── civic.py     # CIViC GraphQL harvester
│   │   ├── clinvar.py   # ClinVar FTP/API harvester
│   │   └── oncokb.py    # OncoKB REST harvester
│   ├── pipeline/        # Normalization & enrichment
│   │   ├── normalizer.py
│   │   ├── deduplicator.py
│   │   └── indexer.py
│   ├── ai/              # AI query & extraction layer
│   │   ├── rag.py       # RAG pipeline
│   │   └── extractor.py # LLM field extraction
│   └── api/             # FastAPI application
│       ├── main.py
│       ├── routers/
│       └── dependencies.py
├── infrastructure/      # Terraform / CloudFormation
│   ├── main.tf
│   └── variables.tf
├── tests/               # Pytest test suite
├── docs/                # Architecture diagrams (draw.io)
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── README.md
```

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/variants` | Search variants (gene, disease, drug, source) |
| `GET` | `/variants/{id}` | Get single variant record |
| `GET` | `/genes/{symbol}` | All G2P records for a gene |
| `POST` | `/ai/query` | Natural language query (RAG) |
| `GET` | `/sources` | List data sources with metadata |
| `GET` | `/admin/harvests` | Harvest run history |
| `POST` | `/admin/harvests/{source}/trigger` | Manually trigger harvest |
| `GET` | `/health` | Health check |

---

## License

Apache 2.0 — same as the original g2p-aggregator.
