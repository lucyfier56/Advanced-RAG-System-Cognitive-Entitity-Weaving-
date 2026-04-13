# Troubleshooting Guide - RAG Parallel Pipeline

## Quick Diagnosis

Use this flowchart to quickly identify issues:

```
Issue?
├─ System won't start → See "Startup Issues"
├─ Slow responses → See "Performance Issues"
├─ Low quality answers → See "Quality Issues"
├─ Errors in logs → See "Error Messages"
└─ Pipeline not switching → See "Configuration Issues"
```

---

## Startup Issues

### System Won't Initialize

**Symptoms:**
- Service fails to start
- "System not initialized" errors
- Crashes on startup

**Diagnosis:**
```bash
# Check logs
python src/api/main.py

# Look for initialization errors
```

**Common Causes & Solutions:**

1. **Missing API Keys**
   ```bash
   # Check .env file
   cat config/.env | grep GROQ_API_KEY
   
   # Solution: Add API key
   echo "GROQ_API_KEY=your_key_here" >> config/.env
   ```

2. **Database Connection Failed**
   ```bash
   # Check services are running
   docker ps | grep -E "qdrant|elasticsearch|neo4j"
   
   # Solution: Start services
   docker-compose -f docker/docker-compose.yml up -d
   ```

3. **Invalid Configuration**
   ```bash
   # Validate configuration
   python -c "from config.settings import get_config; get_config().validate()"
   
   # Solution: Fix invalid values in .env
   ```

4. **Missing Dependencies**
   ```bash
   # Install dependencies
   pip install -r requirements.txt
   ```

---

## Performance Issues

### Slow Response Times

**Symptoms:**
- Requests take > 5 seconds
- Timeouts
- High latency

**Diagnosis:**
```python
import requests
import time

start = time.time()
response = requests.post(
    "http://localhost:8000/ask",
    json={"question": "test", "use_parallel": True}
)
latency = time.time() - start

result = response.json()
print(f"Total latency: {latency:.2f}s")
print(f"Stage times: {result['pipeline_stats']['stage_times']}")
```

**Solutions by Bottleneck:**

1. **Query Understanding Slow (> 1s)**
   ```bash
   # Reduce graph traversal
   GRAPH_TRAVERSAL_MAX_HOPS=1
   
   # Or skip if not needed
   # Modify orchestrator to skip on timeout
   ```

2. **Retrieval Slow (> 1s)**
   ```bash
   # Check database health
   curl http://localhost:6333/health  # Qdrant
   curl http://localhost:9200/_cluster/health  # Elasticsearch
   
   # Reduce retrieval count
   DEFAULT_TOP_K=8
   ```

3. **Parallel LLM Slow (> 2s)**
   ```bash
   # Reduce documents processed
   PARALLEL_LLM_TOP_K=3
   
   # Increase concurrency
   PARALLEL_LLM_MAX_CONCURRENCY=10
   
   # Reduce timeout
   PARALLEL_LLM_TIMEOUT_SECONDS=15.0
   ```

4. **Reduction Slow (> 0.5s)**
   ```bash
   # Simplify reduction
   REDUCTION_CONFIDENCE_THRESHOLD=0.7  # Filter more aggressively
   ```

5. **Synthesis Slow (> 0.5s)**
   ```bash
   # Check LLM service
   # May need to optimize LLM calls
   ```

### High Memory Usage

**Symptoms:**
- System runs out of memory
- OOM errors
- Slow performance

**Diagnosis:**
```bash
# Check memory usage
ps aux | grep python | awk '{print $4, $11}'

# Monitor during request
watch -n 1 'ps aux | grep python'
```

**Solutions:**
```bash
# Reduce concurrent processing
PARALLEL_LLM_MAX_CONCURRENCY=3

# Reduce document count
PARALLEL_LLM_TOP_K=3
DEFAULT_TOP_K=8

# Reduce context length
MAX_CONTEXT_LENGTH=4096
MAX_TOKENS_PER_DOCUMENT=512
```

---

## Quality Issues

### Low Confidence Scores

**Symptoms:**
- Confidence < 0.5
- Answers seem uncertain
- Many filtered outputs

**Diagnosis:**
```python
result = requests.post(...).json()
print(f"Confidence: {result['confidence']}")
print(f"Sources used: {result['sources_used']}")
print(f"Filtered: {result['pipeline_stats']['filtered_outputs']}")
```

**Solutions:**

1. **Too Aggressive Filtering**
   ```bash
   # Lower threshold
   REDUCTION_CONFIDENCE_THRESHOLD=0.3
   ```

2. **Not Enough Sources**
   ```bash
   # Increase documents processed
   PARALLEL_LLM_TOP_K=8
   ```

3. **Poor Source Quality**
   ```bash
   # Check source documents
   # May need to improve document ingestion
   ```

### High Conflict Rate

**Symptoms:**
- Many conflicts detected
- Contradictory information
- Synthesis struggles

**Diagnosis:**
```python
conflicts = result['pipeline_stats']['conflicts_detected']
print(f"Conflicts: {conflicts}")
```

**Solutions:**

1. **Reduce Document Count**
   ```bash
   # Process fewer documents
   PARALLEL_LLM_TOP_K=3
   ```

2. **Increase Confidence Threshold**
   ```bash
   # Filter low-confidence outputs
   REDUCTION_CONFIDENCE_THRESHOLD=0.7
   ```

3. **Improve Source Quality**
   ```bash
   # Review and clean source documents
   # Remove contradictory sources
   ```

### Missing Citations

**Symptoms:**
- Few or no citations
- Citation coverage low
- Unsupported claims

**Diagnosis:**
```python
citations = len(result['citations'])
print(f"Citation count: {citations}")
```

**Solutions:**

1. **Increase Source Documents**
   ```bash
   PARALLEL_LLM_TOP_K=8
   ```

2. **Lower Confidence Threshold**
   ```bash
   REDUCTION_CONFIDENCE_THRESHOLD=0.4
   ```

3. **Check Prompt Engineering**
   ```python
   # Review prompts in parallel_llm_executor.py
   # Ensure citations are requested
   ```

---

## Error Messages

### "System not initialized"

**Cause:** Orchestrator not initialized

**Solution:**
```python
# Ensure startup event completed
# Check logs for initialization errors
# Restart service
```

### "Both retrievers failed"

**Cause:** Both BM25 and vector retrieval failed

**Solution:**
```bash
# Check Elasticsearch
curl http://localhost:9200/_cluster/health

# Check Qdrant
curl http://localhost:6333/health

# Restart services if needed
docker-compose restart elasticsearch qdrant
```

### "All parallel LLM processing failed"

**Cause:** All LLM calls failed or timed out

**Solution:**
```bash
# Check LLM service
# Increase timeout
PARALLEL_LLM_TIMEOUT_SECONDS=60.0

# Reduce concurrency
PARALLEL_LLM_MAX_CONCURRENCY=3

# Check API key
echo $GROQ_API_KEY
```

### "Synthesis failed and no outputs available"

**Cause:** Reduction filtered all outputs

**Solution:**
```bash
# Lower confidence threshold
REDUCTION_CONFIDENCE_THRESHOLD=0.2

# Increase document count
PARALLEL_LLM_TOP_K=8
```

### "Invalid or malicious query detected"

**Cause:** Input validation failed

**Solution:**
```python
# Check query for:
# - Excessive length
# - Special characters
# - Injection attempts

# Adjust validation if needed
MAX_QUERY_LENGTH=2000
```

---

## Configuration Issues

### Parallel Pipeline Not Activating

**Symptoms:**
- `use_parallel=true` but pipeline shows "legacy"
- Configuration not taking effect

**Diagnosis:**
```python
response = requests.post(
    "http://localhost:8000/ask",
    json={"question": "test", "use_parallel": True}
).json()

print(f"Pipeline: {response['pipeline']}")
```

**Solutions:**

1. **Check Configuration**
   ```bash
   # Verify .env file
   cat config/.env | grep USE_PARALLEL_PIPELINE
   
   # Should be: USE_PARALLEL_PIPELINE=true
   ```

2. **Restart Service**
   ```bash
   # Configuration changes require restart
   pkill -f "python.*main.py"
   python src/api/main.py
   ```

3. **Check Request Parameter**
   ```python
   # Ensure parameter is passed correctly
   requests.post(..., json={"use_parallel": True})  # Not "use_parallel": "true"
   ```

### Configuration Validation Errors

**Symptoms:**
- "Validation error" on startup
- Invalid parameter values

**Diagnosis:**
```python
from config.settings import get_config

try:
    config = get_config()
    config.validate()
    print("✅ Configuration valid")
except ValueError as e:
    print(f"❌ Validation error: {e}")
```

**Solutions:**

1. **Check Parameter Ranges**
   ```bash
   # Valid ranges:
   # PARALLEL_LLM_TOP_K: 1-20
   # REDUCTION_CONFIDENCE_THRESHOLD: 0.0-1.0
   # RRF_K_PARAMETER: > 0
   # GRAPH_TRAVERSAL_MAX_HOPS: > 0
   # PARALLEL_LLM_MAX_CONCURRENCY: > 0
   # PARALLEL_LLM_TIMEOUT_SECONDS: > 0
   ```

2. **Fix Invalid Values**
   ```bash
   # Example fixes
   PARALLEL_LLM_TOP_K=5  # Was 0
   REDUCTION_CONFIDENCE_THRESHOLD=0.5  # Was 1.5
   ```

---

## Testing Issues

### Tests Failing

**Symptoms:**
- Test failures
- Import errors
- Mock issues

**Diagnosis:**
```bash
# Run tests with verbose output
python -m pytest tests/ -v --tb=short

# Run specific test
python -m pytest tests/unit/test_graph_expander.py -v
```

**Solutions:**

1. **Import Errors**
   ```bash
   # Ensure in correct directory
   cd /path/to/advanced_rag_system
   
   # Install dependencies
   pip install -r requirements.txt
   
   # Check Python path
   export PYTHONPATH="${PYTHONPATH}:$(pwd)"
   ```

2. **Mock Issues**
   ```bash
   # Update mocks to match implementation
   # Check test files for outdated mocks
   ```

3. **Async Issues**
   ```bash
   # Ensure pytest-asyncio is installed
   pip install pytest-asyncio
   
   # Check test decorators
   # Should have: @pytest.mark.asyncio
   ```

---

## Database Issues

### Qdrant Connection Failed

**Symptoms:**
- Vector search fails
- "Connection refused" errors

**Diagnosis:**
```bash
# Check if Qdrant is running
curl http://localhost:6333/health

# Check Docker
docker ps | grep qdrant
```

**Solutions:**
```bash
# Start Qdrant
docker run -p 6333:6333 qdrant/qdrant

# Or with docker-compose
docker-compose -f docker/docker-compose.yml up -d qdrant

# Check configuration
echo $QDRANT_URL  # Should be http://localhost:6333
```

### Elasticsearch Connection Failed

**Symptoms:**
- BM25 search fails
- "Connection refused" errors

**Diagnosis:**
```bash
# Check if Elasticsearch is running
curl http://localhost:9200/_cluster/health

# Check Docker
docker ps | grep elasticsearch
```

**Solutions:**
```bash
# Start Elasticsearch
docker run -p 9200:9200 -e "discovery.type=single-node" elasticsearch:8.8.0

# Or with docker-compose
docker-compose -f docker/docker-compose.yml up -d elasticsearch

# Check configuration
echo $ELASTICSEARCH_URL  # Should be http://localhost:9200
```

### Neo4j Connection Failed

**Symptoms:**
- Graph expansion fails
- "Connection refused" errors

**Diagnosis:**
```bash
# Check if Neo4j is running
curl http://localhost:7474

# Check Docker
docker ps | grep neo4j
```

**Solutions:**
```bash
# Start Neo4j
docker run -p 7474:7474 -p 7687:7687 neo4j:latest

# Or with docker-compose
docker-compose -f docker/docker-compose.yml up -d neo4j

# Check configuration
echo $NEO4J_URI  # Should be bolt://localhost:7687
```

---

## Logging and Debugging

### Enable Debug Logging

```bash
# Set log level
LOG_LEVEL=DEBUG

# Restart service
python src/api/main.py
```

### Check Logs

```bash
# View logs in real-time
tail -f logs/app.log

# Search for errors
grep ERROR logs/app.log

# Search for specific request
grep "req_1234567890" logs/app.log
```

### Add Custom Logging

```python
import logging

logger = logging.getLogger(__name__)

# In your code
logger.debug(f"Debug info: {variable}")
logger.info(f"Processing query: {query}")
logger.warning(f"Warning: {issue}")
logger.error(f"Error: {error}")
```

---

## Health Checks

### System Health Check

```bash
# Check overall health
curl http://localhost:8000/health | jq

# Expected output:
# {
#   "status": "healthy",
#   "components": {
#     "llm": "healthy",
#     "vector_store": "healthy",
#     "lexical_store": "healthy",
#     "knowledge_graph": "healthy"
#   }
# }
```

### Component Validation

```bash
# Validate all components
curl http://localhost:8000/validate | jq

# Check specific component
curl http://localhost:8000/validate | jq '.vector_store'
```

---

## Performance Profiling

### Profile Request

```python
import cProfile
import pstats
import requests

def profile_request():
    response = requests.post(
        "http://localhost:8000/ask",
        json={"question": "test", "use_parallel": True}
    )
    return response.json()

# Profile
profiler = cProfile.Profile()
profiler.enable()
result = profile_request()
profiler.disable()

# Print stats
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)
```

### Memory Profiling

```python
from memory_profiler import profile

@profile
def test_query():
    response = requests.post(
        "http://localhost:8000/ask",
        json={"question": "test", "use_parallel": True}
    )
    return response.json()

test_query()
```

---

## Common Patterns

### Pattern: Intermittent Failures

**Symptoms:** Works sometimes, fails other times

**Diagnosis:**
- Check for race conditions
- Check for resource exhaustion
- Check for network issues

**Solutions:**
- Add retries with exponential backoff
- Increase timeouts
- Add circuit breakers

### Pattern: Degraded Performance Over Time

**Symptoms:** Starts fast, gets slower

**Diagnosis:**
- Check for memory leaks
- Check for connection pool exhaustion
- Check for cache issues

**Solutions:**
- Restart service periodically
- Implement connection pooling
- Clear caches regularly

### Pattern: Inconsistent Results

**Symptoms:** Same query gives different results

**Diagnosis:**
- Check for non-deterministic behavior
- Check for caching issues
- Check for concurrent modifications

**Solutions:**
- Add request IDs for tracking
- Implement deterministic ordering
- Add locking where needed

---

## Getting Help

### Before Asking for Help

1. **Check logs** for error messages
2. **Run health checks** to identify failing components
3. **Test with simple query** to isolate issue
4. **Check configuration** for invalid values
5. **Review recent changes** that might have caused issue

### Information to Provide

When reporting issues, include:
- Error messages from logs
- Configuration (sanitized)
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version)
- Test results

### Resources

- Documentation: `docs/`
- Spec: `.kiro/specs/rag-parallel-architecture/`
- Tests: `tests/`
- Configuration: `config/settings.py`
- Validation script: `scripts/validate_parallel_pipeline.py`

---

## Quick Reference

### Restart Service
```bash
pkill -f "python.*main.py"
python src/api/main.py
```

### Check Health
```bash
curl http://localhost:8000/health
```

### Run Tests
```bash
python -m pytest tests/ -v
```

### Validate Configuration
```python
from config.settings import get_config
get_config().validate()
```

### Check Logs
```bash
tail -f logs/app.log
```

### Profile Request
```bash
python scripts/validate_parallel_pipeline.py
```
