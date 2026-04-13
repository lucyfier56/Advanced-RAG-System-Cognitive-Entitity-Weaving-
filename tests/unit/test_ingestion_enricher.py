"""Unit tests for metadata enricher"""
import pytest
from src.ingestion.enricher import MetadataEnricher, KeywordExtractor, ImportanceScorer
from src.ingestion.models import Chunk, ExtractedEntity


def test_keyword_extraction():
    """Test keyword extraction"""
    extractor = KeywordExtractor()
    
    text = "machine learning algorithms are used in artificial intelligence systems"
    keywords = extractor.extract(text, top_k=5)
    
    assert len(keywords) <= 5
    assert all(isinstance(kw, str) for kw in keywords)
    assert "machine" in keywords or "learning" in keywords


def test_importance_scoring():
    """Test importance score calculation"""
    scorer = ImportanceScorer()
    
    chunk = Chunk(
        id="chunk1",
        document_id="doc1",
        text="Test content",
        position=0,
        start_char=0,
        end_char=12,
        token_count=2
    )
    
    entities = [
        ExtractedEntity(name="Entity1", type="CONCEPT", confidence=0.9),
        ExtractedEntity(name="Entity2", type="CONCEPT", confidence=0.8)
    ]
    
    keywords = ["test", "content", "keyword"]
    
    score = scorer.score(chunk, entities, keywords)
    
    assert 0.0 <= score <= 1.0


def test_enrich_chunk():
    """Test enriching a chunk"""
    enricher = MetadataEnricher()
    
    chunk = Chunk(
        id="chunk1",
        document_id="doc1",
        text="This is a test document about machine learning and artificial intelligence.",
        position=0,
        start_char=0,
        end_char=75,
        token_count=12
    )
    
    entities = [
        ExtractedEntity(name="machine learning", type="CONCEPT", confidence=0.9),
        ExtractedEntity(name="artificial intelligence", type="CONCEPT", confidence=0.85)
    ]
    
    enriched = enricher.enrich(chunk, entities)
    
    assert enriched.chunk == chunk
    assert len(enriched.entities) == 2
    assert len(enriched.keywords) > 0
    assert 0.0 <= enriched.importance_score <= 1.0
    assert enriched.entity_density >= 0.0
    assert enriched.chunk_type in ["introduction", "body", "conclusion"]


def test_chunk_type_identification():
    """Test chunk type identification"""
    enricher = MetadataEnricher()
    
    # First chunk should be introduction
    chunk1 = Chunk(
        id="chunk1",
        document_id="doc1",
        text="Introduction text",
        position=0,
        start_char=0,
        end_char=17,
        token_count=2
    )
    
    enriched1 = enricher.enrich(chunk1, [])
    assert enriched1.chunk_type == "introduction"
    
    # Later chunks should be body
    chunk2 = Chunk(
        id="chunk2",
        document_id="doc1",
        text="Body text",
        position=5,
        start_char=100,
        end_char=109,
        token_count=2
    )
    
    enriched2 = enricher.enrich(chunk2, [])
    assert enriched2.chunk_type == "body"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
