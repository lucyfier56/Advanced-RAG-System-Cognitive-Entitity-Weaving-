# API Documentation - RAG Parallel Pipeline

## Overview

The Advanced RAG System API provides endpoints for querying the system with support for both legacy and parallel pipelines.

---

## Base URL

```
http://localhost:8000
```

---

## Endpoints

### POST /ask

Submit a question and receive a verifiable answer.

#### Request

**Headers:**
```
Content-Type: application/json
```

**Body Parameters:**

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `question` | string | Yes | - | The question to ask |
| `groundedness_threshold` | float | No | 0.85 | Groundedness quality threshold (0.0-1.0) |
| `completeness_threshold` | float | No | 0.75 | Completeness quality threshold (0.0-1.0) |
| `citation_threshold` | float | No | 0.95 | Citation coverage threshold (0.0-1.0) |
| `top_k` | integer | No | 12 | Number of documents to retrieve (1-50) |
| `enable_self_correction` | boolean | No | true | Enable self-correction loop |
| `max_correction_iterations` | integer | No | 3 | Maximum correction iterations (1-10) |
| `allow_web_expansion` | boolean | No | false | Allow web search expansion |
| `query_type` | string | No | null | Query routing type: "lookup", "graph_local", "graph_global" |
| `use_parallel` | boolean | No | null | Use parallel pipeline (overrides config) |
| `parallel_llm_top_k` | integer | No | null | Documents for parallel LLM processing (1-20) |
| `reduction_confidence_threshold` | float | No | null | Confidence threshold for reduction (0.0-1.0) |

#### Response

**Status Code:** 200 OK

**Body:**

```json
{
  "answer": "string",
  "citations": [
    {
      "source_id": "string",
      "source_title": "string",
      "source_path": "string",
      "excerpt": "string",
      "confidence": 0.85
    }
  ],
  "quality_report": {
    "groundedness_score": 0.92,
    "completeness_score": 0.88,
    "citation_coverage": 0.98,
    "has_attribution": true,
    "passed_quality_gates": true,
    "correction_iterations": 0,
    "retrieval_intent": "lookup",
    "evidence_count": 5,
    "issues": []
  },
  "processing_time_seconds": 2.45,
  "request_id": "req_1234567890",
  "pipeline": "legacy"
}
```

**Parallel Pipeline Response (when use_parallel=true):**

```json
{
  "answer": "string",
  "citations": [
    {
      "source_id": "string",
      "source_number": 1,
      "excerpt": "string",
      "confidence": 0.85
    }
  ],
  "confidence": 0.87,
  "sources_used": 3,
  "conflicts_resolved": [],
  "processing_time_seconds": 1.82,
  "request_id": "req_1234567890",
  "pipeline": "parallel",
  "pipeline_stats": {
    "entities_extracted": 2,
    "query_expanded": true,
    "bm25_results": 20,
    "vector_results": 20,
    "parallel_outputs": 5,
    "filtered_outputs": 1,
    "conflicts_detected": 0,
    "stage_times": {
      "query_understanding": 0.45,
      "dual_retrieval": 0.32,
      "rrf_ranking": 0.08,
      "parallel_llm": 0.78,
      "reduction": 0.12,
      "synthesis": 0.07
    }
  }
}
```

#### Example Requests

**Basic Request (Legacy Pipeline):**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?"
  }'
```

**Request with Parallel Pipeline:**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is machine learning?",
    "use_parallel": true,
    "parallel_llm_top_k": 5,
    "reduction_confidence_threshold": 0.6
  }'
```

**Request with Custom Parameters:**

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Explain neural networks",
    "groundedness_threshold": 0.9,
    "top_k": 15,
    "enable_self_correction": true,
    "use_parallel": true
  }'
```

---

### GET /health

Check system health status.

#### Response

**Status Code:** 200 OK

**Body:**

```json
{
  "status": "healthy",
  "components": {
    "llm": "healthy",
    "vector_store": "healthy",
    "lexical_store": "healthy",
    "knowledge_graph": "healthy"
  },
  "timestamp": 1234567890.123
}
```

---

### GET /stats

Get system statistics.

#### Response

**Status Code:** 200 OK

**Body:**

```json
{
  "total_queries": 1234,
  "avg_latency_seconds": 2.34,
  "cache_hit_rate": 0.45,
  "quality_metrics": {
    "avg_groundedness": 0.89,
    "avg_completeness": 0.85,
    "avg_citation_coverage": 0.96
  }
}
```

---

### GET /validate

Validate system components.

#### Response

**Status Code:** 200 OK

**Body:**

```json
{
  "llm": {
    "status": "ok",
    "model": "openai/gpt-oss-120b"
  },
  "vector_store": {
    "status": "ok",
    "collection": "advanced_rag",
    "document_count": 5432
  },
  "lexical_store": {
    "status": "ok",
    "index": "documents",
    "document_count": 5432
  },
  "knowledge_graph": {
    "status": "ok",
    "node_count": 1234,
    "relationship_count": 3456
  }
}
```

---

## Error Responses

### 400 Bad Request

Invalid or malicious query detected.

```json
{
  "detail": "Invalid or malicious query detected"
}
```

### 500 Internal Server Error

Server error during processing.

```json
{
  "detail": "Error message"
}
```

### 503 Service Unavailable

System not initialized.

```json
{
  "detail": "System not initialized"
}
```

---

## Pipeline Selection

The system supports two pipelines:

### Legacy Pipeline (Default)
- Sequential processing: Retrieve → Generate → Evaluate → Correct
- Self-correction loop with reflection
- Cross-encoder re-ranking
- Single LLM generation pass

### Parallel Pipeline (New)
- 6-stage parallel processing
- Entity extraction and graph expansion
- Dual retrieval (BM25 + Vector)
- RRF ranking
- Parallel LLM processing
- Conflict detection and reduction
- Agent synthesis

### How to Choose Pipeline

**Via Configuration (Global):**
```bash
# .env file
USE_PARALLEL_PIPELINE=true
```

**Via API Request (Per-Request Override):**
```json
{
  "question": "...",
  "use_parallel": true
}
```

---

## Configuration Parameters

### Parallel Pipeline Parameters

| Parameter | Environment Variable | Default | Description |
|-----------|---------------------|---------|-------------|
| Feature Flag | `USE_PARALLEL_PIPELINE` | false | Enable parallel pipeline globally |
| Graph Traversal Hops | `GRAPH_TRAVERSAL_MAX_HOPS` | 2 | Maximum graph traversal depth |
| Parallel LLM Top-K | `PARALLEL_LLM_TOP_K` | 5 | Documents for parallel processing |
| RRF K Parameter | `RRF_K_PARAMETER` | 60 | RRF ranking parameter |
| Max Concurrency | `PARALLEL_LLM_MAX_CONCURRENCY` | 5 | Parallel LLM concurrency limit |
| LLM Timeout | `PARALLEL_LLM_TIMEOUT_SECONDS` | 30.0 | Timeout for LLM calls |
| Confidence Threshold | `REDUCTION_CONFIDENCE_THRESHOLD` | 0.5 | Reduction confidence threshold |

---

## Rate Limiting

Default rate limits:
- 60 requests per minute
- Burst limit: 10 requests

Configure via environment variables:
```bash
REQUESTS_PER_MINUTE=60
BURST_LIMIT=10
```

---

## Authentication

Optional API key authentication:

```bash
# Enable in .env
REQUIRE_API_KEY=true
API_KEY_HEADER=X-API-Key
```

Include in requests:
```bash
curl -X POST http://localhost:8000/ask \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"question": "..."}'
```

---

## Best Practices

### 1. Pipeline Selection
- Use **legacy pipeline** for:
  - High-quality requirements
  - Self-correction needed
  - Single-document focus

- Use **parallel pipeline** for:
  - Speed requirements
  - Multi-source synthesis
  - Conflict resolution
  - Entity-rich queries

### 2. Parameter Tuning

**For Better Quality:**
```json
{
  "groundedness_threshold": 0.9,
  "completeness_threshold": 0.8,
  "enable_self_correction": true,
  "max_correction_iterations": 5
}
```

**For Better Speed:**
```json
{
  "use_parallel": true,
  "parallel_llm_top_k": 3,
  "enable_self_correction": false
}
```

**For More Sources:**
```json
{
  "use_parallel": true,
  "parallel_llm_top_k": 10,
  "reduction_confidence_threshold": 0.3
}
```

### 3. Error Handling

Always handle potential errors:

```python
import requests

try:
    response = requests.post(
        "http://localhost:8000/ask",
        json={"question": "What is AI?"},
        timeout=30
    )
    response.raise_for_status()
    result = response.json()
    print(result["answer"])
except requests.exceptions.Timeout:
    print("Request timed out")
except requests.exceptions.HTTPError as e:
    print(f"HTTP error: {e}")
except Exception as e:
    print(f"Error: {e}")
```

---

## Python Client Example

```python
import requests
from typing import Dict, Any, Optional

class RAGClient:
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
    
    def ask(
        self,
        question: str,
        use_parallel: Optional[bool] = None,
        parallel_llm_top_k: Optional[int] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Ask a question"""
        payload = {"question": question, **kwargs}
        
        if use_parallel is not None:
            payload["use_parallel"] = use_parallel
        if parallel_llm_top_k is not None:
            payload["parallel_llm_top_k"] = parallel_llm_top_k
        
        response = requests.post(
            f"{self.base_url}/ask",
            json=payload,
            timeout=60
        )
        response.raise_for_status()
        return response.json()
    
    def health(self) -> Dict[str, Any]:
        """Check health"""
        response = requests.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()

# Usage
client = RAGClient()

# Legacy pipeline
result = client.ask("What is machine learning?")
print(result["answer"])

# Parallel pipeline
result = client.ask(
    "What is machine learning?",
    use_parallel=True,
    parallel_llm_top_k=5
)
print(result["answer"])
print(f"Confidence: {result['confidence']}")
```

---

## Monitoring

### Key Metrics to Monitor

1. **Latency**
   - `processing_time_seconds` in response
   - Track p50, p95, p99

2. **Quality**
   - `groundedness_score`
   - `completeness_score`
   - `citation_coverage`

3. **Pipeline Stats** (Parallel)
   - `stage_times` for bottleneck identification
   - `conflicts_detected` for quality issues
   - `filtered_outputs` for reduction effectiveness

4. **Error Rates**
   - 4xx errors (client issues)
   - 5xx errors (server issues)
   - Timeout rates

---

## Troubleshooting

### Slow Responses
- Check `processing_time_seconds` and `stage_times`
- Reduce `top_k` or `parallel_llm_top_k`
- Disable `enable_self_correction`
- Use parallel pipeline for speed

### Low Quality Answers
- Increase quality thresholds
- Enable `enable_self_correction`
- Increase `max_correction_iterations`
- Use legacy pipeline for quality

### High Conflict Rates (Parallel)
- Increase `reduction_confidence_threshold`
- Reduce `parallel_llm_top_k`
- Check source document quality

---

## Support

For issues or questions:
- Check logs in system output
- Review configuration in `config/settings.py`
- Test with `/health` and `/validate` endpoints
- Check documentation in `.kiro/specs/rag-parallel-architecture/`
