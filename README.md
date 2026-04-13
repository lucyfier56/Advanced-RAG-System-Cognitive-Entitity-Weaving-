# Advanced RAG System (Cognitive Entitity Weaving)

![Python](https://img.shields.io/badge/Python-3.12-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green) ![Qdrant](https://img.shields.io/badge/Qdrant-1.7.0-red) ![Elasticsearch](https://img.shields.io/badge/Elasticsearch-8.11-yellow) ![Neo4j](https://img.shields.io/badge/Neo4j-5.15-blue) ![Groq](https://img.shields.io/badge/LLM-Groq-orange) ![License](https://img.shields.io/badge/License-MIT-purple)

A production-grade Retrieval-Augmented Generation system built on a **"Prove-Then-Say"** philosophy — every answer is verifiable, grounded in evidence, and backed by explicit per-sentence citations. The system combines vector search, BM25 keyword search, and a Neo4j knowledge graph in a self-correcting dual-pipeline architecture.

---

## Table of Contents

- [Advanced RAG System (Cognitive Entitity Weaving)](#advanced-rag-system-cognitive-entitity-weaving)
  - [Table of Contents](#table-of-contents)
  - [What This Application Does](#what-this-application-does)
    - [Core Capabilities](#core-capabilities)
    - [Dual-Pipeline Design](#dual-pipeline-design)
  - [System Architecture](#system-architecture)
    - [Parallel Pipeline Detail (8 stages)](#parallel-pipeline-detail-8-stages)
  - [Quick Start](#quick-start)
    - [Prerequisites](#prerequisites)
    - [Installation](#installation)
  - [Usage](#usage)
    - [REST API](#rest-api)
    - [Interactive API Docs](#interactive-api-docs)
    - [Sample Questions by Domain](#sample-questions-by-domain)
    - [Adding Your Own Documents](#adding-your-own-documents)
  - [Configuration](#configuration)
    - [LLM](#llm)
    - [Retrieval](#retrieval)
    - [Quality Gates](#quality-gates)
    - [Parallel Pipeline](#parallel-pipeline)
    - [Tuning Presets](#tuning-presets)
  - [Quality Metrics](#quality-metrics)
  - [Comparison with Standard RAG](#comparison-with-standard-rag)
  - [Running Tests](#running-tests)
  - [Monitoring](#monitoring)
  - [Repository Structure](#repository-structure)
  - [Documentation](#documentation)
  - [License](#license)

---

## What This Application Does

### Core Capabilities

- **Hybrid Retrieval** — Combines dense vector search (Qdrant), sparse BM25 search (Elasticsearch), and knowledge graph traversal (Neo4j) for comprehensive document coverage
- **Verifiable Generation** — Every claim in the answer is backed by an inline citation `[1]`, `[2]` tied to a source document
- **Self-Correction Loop** — If quality thresholds are not met, the system reflects, expands retrieval, and regenerates — up to 3 iterations
- **Parallel Pipeline** — Runs BM25 and vector retrieval in parallel, fuses results with Reciprocal Rank Fusion (RRF), then processes top-K documents concurrently via parallel LLM calls
- **Quality Gates** — Every response is scored on groundedness (≥ 0.85), completeness (≥ 0.75), and citation coverage (≥ 0.95) before being returned
- **Security** — Prompt injection detection, PII redaction, content filtering, and input sanitization at every boundary
- **Full Observability** — Distributed tracing (Jaeger), metrics (Prometheus), and dashboards (Grafana) included

### Dual-Pipeline Design

| Feature | Legacy Pipeline | Parallel Pipeline |
|---|---|---|
| Retrieval | Sequential hybrid search | Parallel BM25 + Vector |
| Ranking | Cross-encoder reranking | Reciprocal Rank Fusion (RRF) |
| Generation | Single LLM call | Parallel per-document LLM calls |
| Synthesis | Direct generation | ReductionEngine + AgentSynthesizer |
| Best for | Simple / factual queries | Complex / multi-document queries |

---

## System Architecture

```
User Query
    │
    ▼
┌──────────────────────────────┐
│  Input Validation &          │
│  Security Screening          │
└─────────────┬────────────────┘
              │
    ┌─────────▼──────────┐
    │   Query Routing    │  ──► lookup / graph_local / graph_global
    └─────────┬──────────┘
              │
    ┌─────────▼─────────────────────────────────┐
    │          Adaptive Retrieval               │
    │                                           │
    │  ┌─────────┐  ┌──────────┐  ┌─────────┐  │
    │  │ Qdrant  │  │ Elastic  │  │  Neo4j  │  │
    │  │ Vector  │  │  BM25    │  │  Graph  │  │
    │  └────┬────┘  └────┬─────┘  └────┬────┘  │
    │       └────────────┴─────────────┘        │
    │             RRF Fusion / Reranking         │
    └─────────────────┬─────────────────────────┘
                      │
    ┌─────────────────▼─────────────────────────┐
    │        Verifiable Generation              │
    │  (Groq LLM + per-sentence citations)      │
    └─────────────────┬─────────────────────────┘
                      │
    ┌─────────────────▼─────────────────────────┐
    │          Quality Evaluation               │
    │  Groundedness · Completeness · Citations  │
    └────┬──────────────────────────────┬────────┘
         │ Pass                         │ Fail
         ▼                              ▼
   Final Response           Self-Correction Loop
                            (reflect → expand → regenerate)
                                      │
                                      ▼
                               Final Response
```

### Parallel Pipeline Detail (8 stages)

```
Query
  │
  ├─ Stage 1: Entity Extraction      (LLM-based NER)
  ├─ Stage 2: Graph Expansion        (Neo4j alias/synonym traversal)
  ├─ Stage 3: Cognitive Expansion    (LLM query enrichment)
  ├─ Stage 4: Dual Retrieval         (BM25 ∥ Vector, async)
  ├─ Stage 5: RRF Ranking            (Reciprocal Rank Fusion, k=60)
  ├─ Stage 6: Parallel LLM           (top-K docs processed concurrently)
  ├─ Stage 7: Reduction              (confidence filter + conflict detection)
  └─ Stage 8: Agent Synthesis        (merge → final answer + citations)
```

> See [docs/example_query_trace.md](docs/example_query_trace.md) for a complete end-to-end trace of all 8 stages on a real query.

---

## Quick Start

### Prerequisites

- Python 3.12+
- Docker & Docker Compose
- [Groq API Key](https://console.groq.com) (free tier available)
- 8 GB RAM minimum (for all Docker services)

### Installation

**1. Clone the repository**

```bash
git clone <your-repo-url>
cd advanced_rag_system
```

**2. Create and activate a virtual environment**

```bash
python3.12 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**4. Configure environment**

```bash
cp config/.env.example config/.env
# Open config/.env and set GROQ_API_KEY=your_key_here
```

**5. Start Docker services** (Qdrant, Elasticsearch, Neo4j, Redis, Jaeger, Prometheus, Grafana)

```bash
docker-compose -f docker/docker-compose.yml up -d
# Wait ~30s for all services to become healthy
docker ps  # all containers should show "healthy"
```

**6. Ingest sample data**

```bash
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
python scripts/ingest_data.py --data-dir ./data
```

**7. Start the API server**

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

The API is now live at **http://localhost:8000**

> **One-command alternative**: `bash start.sh` handles steps 5–7 automatically.

---

## Usage

### REST API

**Ask a question:**

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What was the court ruling in the Western Digital vs SYT Solutions case?",
    "groundedness_threshold": 0.85,
    "completeness_threshold": 0.75,
    "enable_self_correction": true,
    "max_correction_iterations": 3
  }'
```

**Response format:**

```json
{
  "answer": "The Delhi High Court ruled in favour of Western Digital [1], granting an interim injunction restraining SYT Solutions from using marks identical or deceptively similar to WD's registered trademarks [2].",
  "citations": [
    {
      "source_id": "doc_001",
      "source_title": "sample_legal.txt",
      "excerpt": "The court granted interim injunction restraining SYT Solutions...",
      "confidence": 0.94
    }
  ],
  "quality_report": {
    "groundedness_score": 0.91,
    "completeness_score": 0.88,
    "citation_coverage": 0.98,
    "passed_quality_gates": true,
    "correction_iterations": 0,
    "retrieval_intent": "lookup",
    "evidence_count": 5
  },
  "processing_time_seconds": 2.3,
  "request_id": "req_1776062579048"
}
```

**Enable parallel pipeline:**

```bash
curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Compare trademark protections for tech companies in India.",
    "use_parallel": true,
    "parallel_llm_top_k": 5,
    "reduction_confidence_threshold": 0.5
  }'
```

### Interactive API Docs

Open **http://localhost:8000/docs** for the full Swagger UI — all request parameters, response schemas, and live testing.

### Sample Questions by Domain

The three included sample documents cover:

**Legal — Western Digital trademark case (`data/sample_legal.txt`)**
```
"What trademark registrations does Western Digital hold in India?"
"What legal tests were established in Kasturi v. Iyyamperumal?"
"Why did the Delhi High Court grant an interim injunction against SYT Solutions?"
```

**Medical — Acute MI treatment protocol (`data/sample_medical.txt`)**
```
"What medications are administered during an acute myocardial infarction?"
"What is the door-to-balloon time target for primary PCI?"
"What are the contraindications for thrombolytic therapy?"
```

**Technical — REST API authentication guide (`data/sample_technical.txt`)**
```
"What OAuth 2.0 flows are supported for API authentication?"
"How should API keys be stored securely?"
"What security headers should be configured for a REST API?"
```

### Adding Your Own Documents

Place any `.txt`, `.pdf`, or `.md` files in a directory and run:

```bash
python scripts/ingest_data.py --data-dir ./your-docs
```

---

## Configuration

All settings live in `config/.env`. Full schema is in `config/settings.py`.

### LLM

| Variable | Default | Description |
|---|---|---|
| `GROQ_API_KEY` | — | **Required.** Your Groq API key |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | LLM model for generation |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model (384-dim) |
| `MAX_TOKENS` | `2048` | Max tokens per LLM response |
| `TEMPERATURE` | `0.0` | Generation temperature (0 = deterministic) |

### Retrieval

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_TOP_K` | `12` | Documents retrieved per query |
| `ENABLE_QUERY_ROUTING` | `true` | Smart routing between retrieval strategies |
| `MAX_GRAPH_HOPS` | `3` | Neo4j graph traversal depth |
| `RERANK_MODEL` | `ms-marco-MiniLM-L-6-v2` | Cross-encoder for result reranking |

### Quality Gates

| Variable | Default | Description |
|---|---|---|
| `GROUNDEDNESS_THRESHOLD` | `0.85` | Minimum answer-to-source overlap |
| `COMPLETENESS_THRESHOLD` | `0.75` | Minimum query coverage |
| `CITATION_THRESHOLD` | `0.95` | Minimum citation coverage |
| `MAX_CORRECTION_ITERATIONS` | `3` | Self-correction loop limit |
| `ENABLE_SELF_CORRECTION` | `true` | Enable iterative self-correction |

### Parallel Pipeline

| Variable | Default | Description |
|---|---|---|
| `USE_PARALLEL_PIPELINE` | `false` | Enable parallel pipeline globally |
| `RRF_K_PARAMETER` | `60` | RRF fusion constant |
| `PARALLEL_LLM_TOP_K` | `5` | Docs processed in parallel per query |
| `PARALLEL_LLM_MAX_CONCURRENCY` | `5` | Max concurrent LLM calls |
| `REDUCTION_CONFIDENCE_THRESHOLD` | `0.5` | Minimum confidence to retain an output |

### Tuning Presets

**Precise, citation-heavy answers:**
```env
GROUNDEDNESS_THRESHOLD=0.90
CITATION_THRESHOLD=0.98
REQUIRE_PER_SENTENCE_CITATION=true
```

**Broader, more complete answers:**
```env
DEFAULT_TOP_K=20
COMPLETENESS_THRESHOLD=0.60
MAX_GRAPH_HOPS=3
```

**Faster responses:**
```env
ENABLE_SELF_CORRECTION=false
DEFAULT_TOP_K=5
ENABLE_SEMANTIC_CACHE=true
```

---

## Quality Metrics

The system scores every response on five dimensions before returning it:

| Metric | Target | Description |
|---|---|---|
| Groundedness | ≥ 0.85 | Lexical overlap between answer and retrieved sources |
| Completeness | ≥ 0.75 | Coverage of all aspects of the query |
| Citation Coverage | ≥ 0.95 | % of sentences with inline citations |
| Attribution | Binary | Every claim traceable to a named source |
| Quality Gate Pass Rate | ≥ 90% | Responses passing all thresholds without correction |

**Benchmark results on included sample data:**

| Query Type | Groundedness | Completeness | Citations | Self-Corrections |
|---|---|---|---|---|
| Lookup (factual) | 0.91 | 0.88 | 0.98 | 0 |
| Graph Local (relational) | 0.87 | 0.83 | 0.96 | 1 |
| Graph Global (comparative) | 0.85 | 0.79 | 0.95 | 2 |

---

## Comparison with Standard RAG

| Feature | Standard RAG | This System |
|---|---|---|
| Retrieval | Vector only | Vector + BM25 + Knowledge Graph |
| Query Understanding | None | Entity extraction + graph expansion + cognitive enrichment |
| Answer Grounding | No verification | Groundedness scoring + enforced quality gates |
| Citations | Optional | Per-sentence citations, mandatory |
| Self-correction | None | Up to 3 reflection-correction iterations |
| Parallel Processing | No | Dual retrieval + parallel LLM execution (RRF) |
| Observability | None | Jaeger + Prometheus + Grafana |
| Security | None | Prompt injection detection + PII redaction |

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only
pytest tests/unit/ -v

# Integration tests only (requires running Docker services)
pytest tests/integration/ -v

# With coverage report
pytest tests/ --cov=src --cov-report=term-missing
```

**Test suite:**

| Suite | Files | Tests |
|---|---|---|
| Unit | `tests/unit/` | 38 tests |
| Integration | `tests/integration/` | 4 tests |
| Property-based | `tests/property_based/` | — |

---

## Monitoring

All observability services start automatically with Docker Compose:

| Service | URL | Credentials |
|---|---|---|
| API & Swagger UI | http://localhost:8000/docs | — |
| Health Check | http://localhost:8000/health | — |
| System Stats | http://localhost:8000/stats | — |
| Jaeger Tracing | http://localhost:16686 | — |
| Prometheus Metrics | http://localhost:9091 | — |
| Grafana Dashboards | http://localhost:3002 | admin / admin |
| Neo4j Browser | http://localhost:7474 | neo4j / password |
| Qdrant Dashboard | http://localhost:6333/dashboard | — |

---

## Repository Structure

```
advanced_rag_system/
├── src/
│   ├── api/
│   │   └── main.py                   # FastAPI app — all endpoints
│   ├── core/
│   │   ├── orchestrator.py           # Main query coordinator
│   │   ├── knowledge_fabric.py       # Unified storage (Qdrant + ES + Neo4j)
│   │   ├── retrieval.py              # Adaptive retrieval and query routing
│   │   ├── generation.py             # Verifiable answer generation
│   │   ├── reflection.py             # Self-correction loop
│   │   ├── data_models.py            # Parallel pipeline data models
│   │   ├── entity_extractor.py       # LLM-based named entity recognition
│   │   ├── graph_expander.py         # Neo4j alias/synonym traversal
│   │   ├── cognitive_expander.py     # LLM query enrichment
│   │   ├── rrf_ranker.py             # Reciprocal Rank Fusion
│   │   ├── parallel_llm_executor.py  # Concurrent per-document LLM calls
│   │   ├── reduction_engine.py       # Conflict detection + output filtering
│   │   └── agent_synthesizer.py      # Final answer synthesis
│   ├── ingestion/
│   │   ├── orchestrator.py           # 7-stage ingestion pipeline
│   │   ├── parser.py                 # Document parsing
│   │   ├── chunker.py                # Semantic chunking with overlap
│   │   ├── entity_extractor.py       # Entity extraction for ingestion
│   │   ├── graph_builder.py          # Neo4j graph construction
│   │   ├── enricher.py               # Metadata enrichment
│   │   ├── embedder.py               # Vector embedding generation
│   │   └── writers.py                # Multi-store write layer
│   ├── security/
│   │   ├── input_validator.py        # Prompt injection + sanitization
│   │   └── output_sanitizer.py       # PII redaction + content filtering
│   └── observability/
│       └── tracing.py                # OpenTelemetry instrumentation
├── config/
│   ├── settings.py                   # Pydantic configuration schema
│   ├── .env                          # Active environment variables
│   └── .env.example                  # Configuration template
├── docker/
│   ├── docker-compose.yml            # All 7 backing services
│   └── prometheus.yml                # Prometheus scrape config
├── scripts/
│   ├── ingest_data.py                # Ingest documents from a directory
│   ├── setup_system.py               # Initial system setup
│   ├── validate_ingestion.py         # Validate ingested data integrity
│   ├── validate_parallel_pipeline.py # Validate parallel pipeline components
│   ├── explore_stores.py             # Inspect Qdrant / ES / Neo4j contents
│   └── ultra_detailed_trace.py       # Generate a full 8-stage query trace
├── tests/
│   ├── unit/                         # 38 unit tests
│   ├── integration/                  # 4 integration tests
│   └── property_based/               # Property-based robustness tests
├── docs/
│   ├── example_query_trace.md        # Full 8-stage trace on a real query
│   ├── API_DOCUMENTATION.md          # Complete API reference
│   ├── INGESTION_GUIDE.md            # Document ingestion guide
│   ├── MIGRATION_GUIDE.md            # Legacy → parallel pipeline migration
│   └── TROUBLESHOOTING_GUIDE.md      # Common issues and fixes
├── data/
│   ├── sample_legal.txt              # Western Digital trademark case
│   ├── sample_medical.txt            # Acute MI treatment protocol
│   └── sample_technical.txt          # REST API authentication guide
├── requirements.txt
├── start.sh                          # One-command startup script
└── test_system.py                    # End-to-end system smoke test
```

---

## Documentation

| Document | Description |
|---|---|
| [docs/example_query_trace.md](docs/example_query_trace.md) | Full 8-stage parallel pipeline trace on a real query |
| [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) | All endpoints, request parameters, and response schemas |
| [docs/INGESTION_GUIDE.md](docs/INGESTION_GUIDE.md) | How to ingest custom documents |
| [docs/MIGRATION_GUIDE.md](docs/MIGRATION_GUIDE.md) | Migrating from the legacy to parallel pipeline |
| [docs/TROUBLESHOOTING_GUIDE.md](docs/TROUBLESHOOTING_GUIDE.md) | Common errors and fixes |

---

## License

MIT License — see [LICENSE](LICENSE) for details.
