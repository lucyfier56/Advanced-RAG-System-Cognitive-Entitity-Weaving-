# Ingestion Pipeline Guide

## Overview

The Advanced RAG System ingestion pipeline processes documents through 7 stages to create a rich, multi-store knowledge base optimized for the parallel retrieval architecture.

## Pipeline Architecture

```
Raw Documents → Parse → Chunk → Extract Entities → Build Graph → Enrich → Embed → Write to Stores
```

### Pipeline Stages

1. **Document Parsing**: Extract text and structure from documents
2. **Semantic Chunking**: Split into meaningful chunks with overlap
3. **Entity Extraction**: Extract entities with LLM (names, types, aliases, confidence)
4. **Graph Construction**: Build knowledge graph (nodes + relationships)
5. **Metadata Enrichment**: Extract keywords, compute importance scores
6. **Embedding Generation**: Generate vector embeddings
7. **Multi-Store Ingestion**: Write to Qdrant, Elasticsearch, and Neo4j

## Quick Start

### Basic Ingestion

```bash
# Ingest documents from a directory
python scripts/ingest_data.py --data-dir ./data

# Batch ingestion (parallel processing)
python scripts/ingest_data.py --data-dir ./data --batch
```

### Validation

```bash
# Validate specific document
python scripts/validate_ingestion.py --document-id doc_123

# Validate all documents
python scripts/validate_ingestion.py --all
```

## Configuration

### Environment Variables

Add to `.env` file:

```bash
# Chunking
CHUNK_SIZE=400                    # Target chunk size in tokens
CHUNK_OVERLAP=50                  # Overlap between chunks

# Entity Extraction
ENTITY_EXTRACTION_ENABLED=true
ENTITY_CONFIDENCE_THRESHOLD=0.5

# Graph Construction
GRAPH_ENABLED=true
MAX_ALIASES_PER_ENTITY=5

# Metadata
EXTRACT_KEYWORDS=true
KEYWORD_COUNT=10
COMPUTE_IMPORTANCE=true

# Embedding
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
EMBEDDING_BATCH_SIZE=32

# Performance
INGESTION_BATCH_SIZE=10
MAX_CONCURRENT_DOCUMENTS=5

# Error Handling
CONTINUE_ON_ERROR=true
RETRY_FAILED=true
MAX_RETRIES=3
```

### Programmatic Configuration

```python
from config.settings import get_config

config = get_config()

# Adjust chunking
config.ingestion.chunk_size = 500
config.ingestion.chunk_overlap = 75

# Adjust concurrency
config.ingestion.max_concurrent_documents = 10
```

## Usage Examples

### Single Document Ingestion

```python
import asyncio
from src.ingestion.models import RawDocument
from src.ingestion.orchestrator import IngestionOrchestrator
from config.settings import get_config

async def ingest_single():
    config = get_config()
    
    # Initialize orchestrator
    orchestrator = IngestionOrchestrator(
        llm_client=llm_client,
        qdrant_client=qdrant_client,
        elasticsearch_client=es_client,
        neo4j_driver=neo4j_driver,
        config={
            'chunk_size': config.ingestion.chunk_size,
            'chunk_overlap': config.ingestion.chunk_overlap,
            'embedding_model': config.ingestion.embedding_model
        }
    )
    
    # Create document
    doc = RawDocument(
        id="doc_001",
        title="My Document",
        content="Document content here...",
        source_path="/path/to/doc.txt",
        format="txt"
    )
    
    # Ingest
    result = await orchestrator.ingest_document(doc)
    
    print(f"Success: {result.success}")
    print(f"Chunks: {result.chunks_created}")
    print(f"Entities: {result.entities_extracted}")

asyncio.run(ingest_single())
```

### Batch Ingestion

```python
async def ingest_batch():
    # ... initialize orchestrator ...
    
    documents = [
        RawDocument(id=f"doc_{i}", title=f"Doc {i}", content=f"Content {i}", 
                   source_path=f"/doc{i}.txt", format="txt")
        for i in range(10)
    ]
    
    results = await orchestrator.ingest_batch(
        documents,
        max_concurrent=5
    )
    
    # Check metrics
    metrics = orchestrator.get_metrics()
    print(f"Processed: {metrics.documents_processed}")
    print(f"Failed: {metrics.documents_failed}")
    print(f"Avg time: {metrics.avg_processing_time:.2f}s")

asyncio.run(ingest_batch())
```

## Data Models

### Input: RawDocument

```python
RawDocument(
    id="unique_id",
    title="Document Title",
    content="Full document text...",
    source_path="/path/to/file.txt",
    metadata={"author": "John", "date": "2024-01-01"},
    format="txt"  # txt, pdf, html
)
```

### Output: IngestionResult

```python
IngestionResult(
    document_id="unique_id",
    chunks_created=15,
    entities_extracted=42,
    graph_nodes_created=58,
    graph_relationships_created=127,
    processing_time_seconds=12.5,
    errors=[],
    success=True
)
```

## Store Outputs

### Qdrant (Vector Store)

Each chunk stored as a point with:
- Vector embedding
- Payload: chunk_id, document_id, text, entities, keywords, importance_score, entity_density

### Elasticsearch (Lexical Store)

Each chunk indexed with:
- Full text for BM25 search
- Entity names for entity search
- Keywords for keyword matching
- Metadata for filtering

### Neo4j (Graph Store)

Graph structure:
- **Nodes**: Document, Chunk, Entity, Alias
- **Relationships**: BELONGS_TO, MENTIONS, SAME_AS, CO_OCCURS

## Performance Tuning

### Throughput Optimization

```bash
# Increase concurrency
MAX_CONCURRENT_DOCUMENTS=10

# Larger batches
INGESTION_BATCH_SIZE=20

# Batch embeddings
EMBEDDING_BATCH_SIZE=64
```

### Memory Optimization

```bash
# Smaller chunks
CHUNK_SIZE=300

# Reduce concurrency
MAX_CONCURRENT_DOCUMENTS=3
```

### Quality vs Speed

```bash
# Higher quality (slower)
ENTITY_CONFIDENCE_THRESHOLD=0.7
KEYWORD_COUNT=15

# Faster (lower quality)
ENTITY_CONFIDENCE_THRESHOLD=0.4
KEYWORD_COUNT=5
```

## Monitoring

### Metrics

The orchestrator tracks:
- Documents processed/failed
- Chunks created
- Entities extracted
- Graph nodes/relationships created
- Processing time (total and average)

```python
metrics = orchestrator.get_metrics()
print(f"Success rate: {metrics.documents_processed / (metrics.documents_processed + metrics.documents_failed):.1%}")
```

### Logging

Set log level:
```bash
LOG_LEVEL=DEBUG  # DEBUG, INFO, WARNING, ERROR
```

Logs include:
- Stage-by-stage progress
- Entity extraction results
- Graph construction details
- Store write confirmations
- Error details with stack traces

## Troubleshooting

### Common Issues

**Issue**: Entity extraction returns empty results
- Check LLM API key is valid
- Verify LLM model supports JSON output
- Increase entity confidence threshold

**Issue**: Chunks too large/small
- Adjust CHUNK_SIZE parameter
- Check sentence tokenization working correctly

**Issue**: Store write failures
- Verify all stores are running and accessible
- Check connection strings in .env
- Review store-specific logs

**Issue**: Slow ingestion
- Enable batch processing (--batch flag)
- Increase MAX_CONCURRENT_DOCUMENTS
- Use faster embedding model

### Validation

Always validate after ingestion:

```bash
# Check data consistency
python scripts/validate_ingestion.py --all

# Check specific document
python scripts/validate_ingestion.py --document-id doc_123
```

### Error Recovery

The pipeline supports graceful degradation:
- Entity extraction failures: Continue with empty entity list
- Graph construction failures: Log error, continue
- Store write failures: Log error, mark in result

Enable retry:
```bash
RETRY_FAILED=true
MAX_RETRIES=3
```

## Best Practices

1. **Start Small**: Test with a few documents before bulk ingestion
2. **Validate Early**: Run validation after first batch
3. **Monitor Metrics**: Track success rate and processing time
4. **Tune Gradually**: Adjust one parameter at a time
5. **Use Batch Mode**: For large datasets, always use --batch
6. **Check Logs**: Review logs for warnings and errors
7. **Backup Data**: Backup stores before large ingestions

## Advanced Usage

### Custom Entity Types

Modify entity extraction prompt in `src/ingestion/entity_extractor.py`:

```python
def _build_ner_prompt(self, text: str) -> str:
    return f"""Extract entities of types: PERSON, ORG, LOCATION, PRODUCT, CUSTOM_TYPE
    
    Text: {text}
    ...
    """
```

### Custom Importance Scoring

Override importance scorer in `src/ingestion/enricher.py`:

```python
class CustomImportanceScorer(ImportanceScorer):
    def score(self, chunk, entities, keywords):
        # Custom scoring logic
        return custom_score
```

### Custom Store Writers

Extend MultiStoreWriter to add additional stores:

```python
class ExtendedMultiStoreWriter(MultiStoreWriter):
    def __init__(self, *args, custom_store, **kwargs):
        super().__init__(*args, **kwargs)
        self.custom = CustomWriter(custom_store)
    
    async def write(self, chunks, nodes, relationships):
        result = await super().write(chunks, nodes, relationships)
        await self.custom.write(chunks)
        return result
```

## API Reference

See `docs/API_DOCUMENTATION.md` for complete API reference.

## Support

For issues or questions:
1. Check logs for error details
2. Review troubleshooting section
3. Validate data consistency
4. Check configuration parameters
