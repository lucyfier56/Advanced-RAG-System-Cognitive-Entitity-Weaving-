# Example Query — Ultra-Detailed System Trace

**Execution Time**: 2026-03-30 10:05:17
**Query**: What are the trademark registration numbers for Western Digital?

---

## Configuration

```json
{
  "llm_model": "openai/gpt-oss-120b",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "parallel_pipeline": false,
  "rrf_k": 60
}
```

---

## Stage 1 — Entity Extraction

**Input Query**: What are the trademark registration numbers for Western Digital?

**Extracted Entities** (1 total):

```json
{
  "name": "Western Digital",
  "type": "ORGANIZATION",
  "confidence": 0.99
}
```

---

## Stage 2 — Graph Expansion

| Field | Value |
|---|---|
| Resolved Entities | 1 |
| Aliases Found | 0 |
| Synonyms Found | 0 |
| Related Entities | 0 |

**Resolved entity from Neo4j:**

```json
{
  "id": "western digital",
  "name": "Western Digital",
  "type": "ORGANIZATION",
  "properties": {
    "aliases": ["WD"],
    "confidence": 0.99
  }
}
```

---

## Stage 3 — Cognitive Expansion

| Field | Value |
|---|---|
| Original Query | What are the trademark registration numbers for Western Digital? |
| Expanded Query | What are the USPTO trademark registration numbers for Western Digital (WD)? |
| Added Terms | `USPTO`, `U.S. Patent and Trademark Office`, `WD` |

**Reasoning**: Added the trademark authority (USPTO) and the common brand abbreviation (WD) to focus the search on official registration numbers while preserving the original intent.

---

## Stage 4 — Dual Retrieval

**Query used**: `What are the USPTO trademark registration numbers for Western Digital (WD)?`

### BM25 Results (Elasticsearch) — 6 results

| Rank | Document | Score |
|---|---|---|
| 1 | sample_legal.txt | 11.36 |
| 2 | sample_legal.txt (chunk 2) | 11.36 |
| 3 | sample_medical.txt | 0.29 |
| 4 | sample_medical.txt (chunk 2) | 0.29 |
| 5 | sample_technical.txt | 0.26 |

### Vector Results (Qdrant) — 10 results

| Rank | Document | Score |
|---|---|---|
| 1 | sample_legal.txt | 0.553 |
| 2–10 | Mixed chunks | 0.553 |

---

## Stage 5 — RRF Ranking

**Total documents after fusion**: 14  
**RRF k parameter**: 60

**Top 5 after Reciprocal Rank Fusion:**

| Rank | Document ID | RRF Score | BM25 Rank | Vector Rank |
|---|---|---|---|---|
| 1 | `3380528856061851321` | 0.03252 | 2 | 1 |
| 2 | `8578213380677627160` | 0.03132 | 1 | 7 |
| 3 | `4597213982` | 0.01613 | — | 2 |
| 4 | `-8628031315534184568` | 0.01587 | 3 | — |
| 5 | `2697443917` | 0.01587 | — | 3 |

---

## Stage 6 — Parallel LLM Processing

**Documents processed in parallel**: 3

**Output 1** (source `3380528856061851321`, confidence: 1.0):
```
Western Digital's trademark registration numbers are 1345682, 1349235, and 1325732.
```
Claims:
- Registration No. 1345682 → "WESTERN DIGITAL" word mark
- Registration No. 1349235 → "WD" logo mark
- Registration No. 1325732 → device mark and logo

**Output 2** (source `8578213380677627160`, confidence: 1.0):
```
Western Digital's trademark registration numbers are 1345682, 1349235, and 1325732.
```
Same claims as Output 1 (duplicate chunk).

**Output 3** (source `4597213982`, confidence: 0.0):
```
The document does not provide any trademark registration numbers for Western Digital.
```
No claims. Filtered out in next stage.

---

## Stage 7 — Reduction

| Metric | Value |
|---|---|
| Original outputs | 3 |
| Filtered out (below confidence threshold) | 1 |
| Retained | 2 |
| Conflicts detected | 0 |

---

## Stage 8 — Agent Synthesis

**Final Answer:**

> Western Digital's trademark registration numbers are 1345682 (the "WESTERN DIGITAL" word mark), 1349235 (the "WD" logo mark), and 1325732 (a device mark and logo) [1][2].

**Citations:**

| # | Source ID | Excerpt |
|---|---|---|
| [1] | `8578213380677627160` | "Registration No. 1345682 for 'WESTERN DIGITAL' word mark; No. 1349235 for 'WD' logo mark; No. 1325732 for device mark and logo" |
| [2] | `3380528856061851321` | Same excerpt (duplicate chunk) |

**Confidence**: 1.0  
**Sources used**: 2  
**Conflicts resolved**: 0

---

## Execution Summary

| Stage | Status |
|---|---|
| 1. Entity Extraction | ✅ |
| 2. Graph Expansion | ✅ |
| 3. Cognitive Expansion | ✅ |
| 4. Dual Retrieval (BM25 + Vector) | ✅ |
| 5. RRF Ranking | ✅ |
| 6. Parallel LLM Processing | ✅ |
| 7. Reduction | ✅ |
| 8. Agent Synthesis | ✅ |
