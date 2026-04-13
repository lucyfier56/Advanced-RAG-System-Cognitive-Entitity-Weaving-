# Migration Guide - Legacy to Parallel Pipeline

## Overview

This guide helps you migrate from the legacy pipeline to the new parallel pipeline safely and incrementally.

---

## Migration Strategy

### Phase 1: Preparation (Week 1)
### Phase 2: Testing (Week 2-3)
### Phase 3: Gradual Rollout (Week 4-6)
### Phase 4: Full Migration (Week 7+)

---

## Phase 1: Preparation

### 1.1 Update Configuration

Add parallel pipeline configuration to your `.env` file:

```bash
# Parallel Pipeline Configuration
USE_PARALLEL_PIPELINE=false  # Keep false initially
GRAPH_TRAVERSAL_MAX_HOPS=2
PARALLEL_LLM_TOP_K=5
RRF_K_PARAMETER=60
PARALLEL_LLM_MAX_CONCURRENCY=5
PARALLEL_LLM_TIMEOUT_SECONDS=30.0
REDUCTION_CONFIDENCE_THRESHOLD=0.5
```

### 1.2 Verify Installation

Run the test suite to ensure everything is working:

```bash
python -m pytest tests/ -v
```

Expected: 77 tests passing

### 1.3 Baseline Metrics

Collect baseline metrics from legacy pipeline:

```bash
# Run validation script
python scripts/validate_parallel_pipeline.py
```

Record:
- Average latency
- Quality scores
- Error rates
- Citation counts

---

## Phase 2: Testing

### 2.1 Local Testing

Test parallel pipeline locally with sample queries:

```python
import requests

# Test with parallel pipeline
response = requests.post(
    "http://localhost:8000/ask",
    json={
        "question": "What is machine learning?",
        "use_parallel": True  # Override to use parallel
    }
)

result = response.json()
print(f"Pipeline: {result['pipeline']}")
print(f"Latency: {result['processing_time_seconds']}s")
print(f"Confidence: {result.get('confidence', 'N/A')}")
```

### 2.2 A/B Testing

Compare both pipelines side-by-side:

```python
def compare_pipelines(question: str):
    # Legacy
    legacy = requests.post(
        "http://localhost:8000/ask",
        json={"question": question, "use_parallel": False}
    ).json()
    
    # Parallel
    parallel = requests.post(
        "http://localhost:8000/ask",
        json={"question": question, "use_parallel": True}
    ).json()
    
    print(f"Legacy:   {legacy['processing_time_seconds']:.2f}s")
    print(f"Parallel: {parallel['processing_time_seconds']:.2f}s")
    
    return legacy, parallel

# Test with various queries
queries = [
    "What is machine learning?",
    "Explain neural networks",
    "How does NLP work?"
]

for q in queries:
    print(f"\nQuery: {q}")
    compare_pipelines(q)
```

### 2.3 Load Testing

Test under load to identify bottlenecks:

```bash
# Install load testing tool
pip install locust

# Create locustfile.py
cat > locustfile.py << 'EOF'
from locust import HttpUser, task, between

class RAGUser(HttpUser):
    wait_time = between(1, 3)
    
    @task
    def ask_question(self):
        self.client.post("/ask", json={
            "question": "What is machine learning?",
            "use_parallel": True
        })

EOF

# Run load test
locust -f locustfile.py --host=http://localhost:8000
```

### 2.4 Quality Validation

Validate quality metrics:

```python
def validate_quality(result):
    """Validate parallel pipeline quality"""
    checks = {
        "has_answer": len(result["answer"]) > 0,
        "has_citations": len(result["citations"]) > 0,
        "confidence_valid": 0.0 <= result.get("confidence", 0) <= 1.0,
        "sources_used": result.get("sources_used", 0) > 0
    }
    
    passed = all(checks.values())
    print(f"Quality checks: {'✅ PASS' if passed else '❌ FAIL'}")
    for check, status in checks.items():
        print(f"  {check}: {'✅' if status else '❌'}")
    
    return passed
```

---

## Phase 3: Gradual Rollout

### 3.1 Canary Deployment (10% Traffic)

Enable parallel pipeline for 10% of requests:

```python
import random

def should_use_parallel():
    """10% chance of using parallel pipeline"""
    return random.random() < 0.10

# In your application
use_parallel = should_use_parallel()
response = requests.post(
    "http://localhost:8000/ask",
    json={
        "question": question,
        "use_parallel": use_parallel
    }
)
```

**Monitor for 3-5 days:**
- Error rates
- Latency (p50, p95, p99)
- Quality metrics
- User feedback

### 3.2 Increase to 25% Traffic

If metrics are good, increase to 25%:

```python
def should_use_parallel():
    return random.random() < 0.25
```

**Monitor for 3-5 days**

### 3.3 Increase to 50% Traffic

```python
def should_use_parallel():
    return random.random() < 0.50
```

**Monitor for 5-7 days**

### 3.4 Increase to 75% Traffic

```python
def should_use_parallel():
    return random.random() < 0.75
```

**Monitor for 5-7 days**

---

## Phase 4: Full Migration

### 4.1 Enable Globally

Update `.env`:

```bash
USE_PARALLEL_PIPELINE=true
```

Restart the service:

```bash
# Stop service
pkill -f "python.*main.py"

# Start service
python src/api/main.py
```

### 4.2 Monitor Closely

Monitor for 2 weeks:
- Set up alerts for anomalies
- Track all key metrics
- Collect user feedback
- Be ready to rollback if needed

### 4.3 Rollback Plan

If issues arise, rollback immediately:

```bash
# Update .env
USE_PARALLEL_PIPELINE=false

# Restart service
pkill -f "python.*main.py"
python src/api/main.py
```

---

## Configuration Tuning

### For Better Performance

```bash
# Reduce processing time
PARALLEL_LLM_TOP_K=3
PARALLEL_LLM_MAX_CONCURRENCY=10
PARALLEL_LLM_TIMEOUT_SECONDS=15.0
```

### For Better Quality

```bash
# Increase quality
PARALLEL_LLM_TOP_K=8
REDUCTION_CONFIDENCE_THRESHOLD=0.7
GRAPH_TRAVERSAL_MAX_HOPS=3
```

### For More Sources

```bash
# Use more sources
PARALLEL_LLM_TOP_K=10
REDUCTION_CONFIDENCE_THRESHOLD=0.3
```

---

## Monitoring Checklist

### Key Metrics to Track

- [ ] **Latency**
  - [ ] Average response time
  - [ ] p95 response time
  - [ ] p99 response time

- [ ] **Quality**
  - [ ] Average confidence score
  - [ ] Citation count
  - [ ] Sources used per query

- [ ] **Errors**
  - [ ] Error rate (%)
  - [ ] Timeout rate (%)
  - [ ] 5xx error count

- [ ] **Pipeline Stats**
  - [ ] Stage execution times
  - [ ] Conflict detection rate
  - [ ] Reduction filter rate

### Alerting Thresholds

Set up alerts for:
- Latency > 5s (p95)
- Error rate > 5%
- Confidence < 0.5 (average)
- Timeout rate > 2%

---

## Troubleshooting

### Issue: Parallel Pipeline is Slower

**Diagnosis:**
```python
# Check stage times
result = requests.post(..., json={"use_parallel": True}).json()
stage_times = result["pipeline_stats"]["stage_times"]
print(stage_times)
```

**Solutions:**
- Reduce `PARALLEL_LLM_TOP_K`
- Increase `PARALLEL_LLM_MAX_CONCURRENCY`
- Reduce `PARALLEL_LLM_TIMEOUT_SECONDS`
- Check if graph/LLM services are slow

### Issue: Low Confidence Scores

**Diagnosis:**
```python
# Check reduction stats
stats = result["pipeline_stats"]
print(f"Filtered: {stats['filtered_outputs']}")
print(f"Conflicts: {stats['conflicts_detected']}")
```

**Solutions:**
- Lower `REDUCTION_CONFIDENCE_THRESHOLD`
- Increase `PARALLEL_LLM_TOP_K`
- Check source document quality

### Issue: High Conflict Rate

**Diagnosis:**
```python
conflicts = result["pipeline_stats"]["conflicts_detected"]
if conflicts > 3:
    print("High conflict rate!")
```

**Solutions:**
- Increase `REDUCTION_CONFIDENCE_THRESHOLD`
- Reduce `PARALLEL_LLM_TOP_K`
- Review source documents for contradictions

### Issue: Timeouts

**Diagnosis:**
Check logs for timeout errors

**Solutions:**
- Increase `PARALLEL_LLM_TIMEOUT_SECONDS`
- Reduce `PARALLEL_LLM_TOP_K`
- Check LLM service health

---

## Rollback Procedures

### Emergency Rollback

If critical issues occur:

```bash
# 1. Disable parallel pipeline immediately
echo "USE_PARALLEL_PIPELINE=false" >> .env

# 2. Restart service
pkill -f "python.*main.py"
python src/api/main.py &

# 3. Verify legacy pipeline is active
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "test"}' | jq '.pipeline'
# Should return: "legacy"
```

### Gradual Rollback

If issues are not critical:

```bash
# Reduce parallel traffic gradually
# 75% -> 50% -> 25% -> 10% -> 0%
```

---

## Success Criteria

### Phase 2 (Testing) Success Criteria
- [ ] All 77 tests passing
- [ ] Parallel pipeline completes successfully for test queries
- [ ] No critical errors in logs
- [ ] Quality metrics comparable to legacy

### Phase 3 (Rollout) Success Criteria
- [ ] Error rate < 5%
- [ ] Latency within acceptable range (< 5s p95)
- [ ] Confidence scores > 0.6 average
- [ ] No increase in user complaints

### Phase 4 (Full Migration) Success Criteria
- [ ] Stable for 2+ weeks
- [ ] All metrics within targets
- [ ] Positive user feedback
- [ ] No rollbacks needed

---

## Timeline

| Phase | Duration | Activities |
|-------|----------|------------|
| Phase 1: Preparation | 1 week | Configuration, testing, baseline metrics |
| Phase 2: Testing | 2-3 weeks | Local testing, A/B testing, load testing |
| Phase 3: Gradual Rollout | 4-6 weeks | 10% → 25% → 50% → 75% traffic |
| Phase 4: Full Migration | 2+ weeks | 100% traffic, monitoring, optimization |

**Total**: 9-12 weeks for complete migration

---

## Best Practices

### 1. Always Test First
Never enable parallel pipeline in production without thorough testing

### 2. Monitor Continuously
Set up comprehensive monitoring before rollout

### 3. Rollout Gradually
Increase traffic slowly to catch issues early

### 4. Have Rollback Plan
Always be ready to rollback quickly

### 5. Collect Feedback
Gather user feedback throughout migration

### 6. Document Issues
Keep track of all issues and resolutions

### 7. Optimize Iteratively
Tune configuration based on real-world data

---

## Support

For migration assistance:
- Review logs in system output
- Check `/health` and `/validate` endpoints
- Run validation script: `python scripts/validate_parallel_pipeline.py`
- Review documentation in `docs/`
- Check configuration in `config/settings.py`

---

## Appendix: Configuration Reference

### All Parallel Pipeline Parameters

```bash
# Feature Flag
USE_PARALLEL_PIPELINE=false

# Query Understanding
GRAPH_TRAVERSAL_MAX_HOPS=2

# Retrieval
PARALLEL_LLM_TOP_K=5

# Ranking
RRF_K_PARAMETER=60

# Parallel Processing
PARALLEL_LLM_MAX_CONCURRENCY=5
PARALLEL_LLM_TIMEOUT_SECONDS=30.0

# Reduction
REDUCTION_CONFIDENCE_THRESHOLD=0.5
```

### Validation Rules

- `PARALLEL_LLM_TOP_K`: 1-20
- `RRF_K_PARAMETER`: > 0
- `REDUCTION_CONFIDENCE_THRESHOLD`: 0.0-1.0
- `GRAPH_TRAVERSAL_MAX_HOPS`: > 0
- `PARALLEL_LLM_MAX_CONCURRENCY`: > 0
- `PARALLEL_LLM_TIMEOUT_SECONDS`: > 0
