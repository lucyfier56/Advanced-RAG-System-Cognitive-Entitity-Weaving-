"""Integration tests for ingestion pipeline"""
import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, MagicMock
from src.ingestion.models import RawDocument
from src.ingestion.orchestrator import IngestionOrchestrator


@pytest.fixture
def mock_llm_client():
    """Mock LLM client"""
    client = Mock()
    client.generate = AsyncMock(return_value='[{"name": "Test Entity", "type": "CONCEPT", "confidence": 0.9, "aliases": ["TE"]}]')
    return client


@pytest.fixture
def mock_qdrant_client():
    """Mock Qdrant client"""
    client = Mock()
    client.upsert = Mock()
    return client


@pytest.fixture
def mock_es_client():
    """Mock Elasticsearch client"""
    client = Mock()
    client.bulk = Mock()
    return client


@pytest.fixture
def mock_neo4j_driver():
    """Mock Neo4j driver"""
    driver = Mock()
    session = Mock()
    session.run = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=None)
    driver.session = Mock(return_value=session)
    return driver


@pytest.fixture
def orchestrator(mock_llm_client, mock_qdrant_client, mock_es_client, mock_neo4j_driver):
    """Create orchestrator with mocked dependencies"""
    config = {
        'chunk_size': 400,
        'chunk_overlap': 50,
        'embedding_model': 'sentence-transformers/all-MiniLM-L6-v2'
    }
    return IngestionOrchestrator(
        llm_client=mock_llm_client,
        qdrant_client=mock_qdrant_client,
        elasticsearch_client=mock_es_client,
        neo4j_driver=mock_neo4j_driver,
        config=config
    )


@pytest.mark.asyncio
async def test_ingest_single_document(orchestrator):
    """Test ingesting a single document"""
    # Create test document
    doc = RawDocument(
        id="test_doc_1",
        title="Test Document",
        content="This is a test document. It has multiple sentences. This helps test chunking.",
        source_path="/test/doc.txt",
        metadata={"test": True},
        format="txt"
    )
    
    # Ingest document
    result = await orchestrator.ingest_document(doc)
    
    # Verify result
    assert result.success
    assert result.document_id == "test_doc_1"
    assert result.chunks_created > 0
    assert result.processing_time_seconds > 0


@pytest.mark.asyncio
async def test_ingest_batch(orchestrator):
    """Test batch ingestion"""
    # Create test documents
    docs = [
        RawDocument(
            id=f"test_doc_{i}",
            title=f"Test Document {i}",
            content=f"This is test document {i}. It contains some content for testing.",
            source_path=f"/test/doc{i}.txt",
            metadata={"test": True},
            format="txt"
        )
        for i in range(3)
    ]
    
    # Ingest batch
    results = await orchestrator.ingest_batch(docs, max_concurrent=2)
    
    # Verify results
    assert len(results) == 3
    assert all(r.success for r in results)
    
    # Check metrics
    metrics = orchestrator.get_metrics()
    assert metrics.documents_processed == 3
    assert metrics.documents_failed == 0


def test_empty_document_validation():
    """Test validation of empty document"""
    # Should raise validation error during construction
    with pytest.raises(ValueError, match="Document content cannot be empty"):
        doc = RawDocument(
            id="empty_doc",
            title="Empty",
            content="",
            source_path="/test/empty.txt",
            metadata={},
            format="txt"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
