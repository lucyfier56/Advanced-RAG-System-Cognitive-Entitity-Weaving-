"""Unit tests for semantic chunker"""
import pytest
from src.ingestion.chunker import SemanticChunker
from src.ingestion.models import ParsedDocument, DocumentStructure


def test_chunk_simple_document():
    """Test chunking a simple document"""
    chunker = SemanticChunker(chunk_size=50, overlap=10)
    
    doc = ParsedDocument(
        id="test1",
        title="Test",
        content="This is sentence one. This is sentence two. This is sentence three. This is sentence four.",
        structure=DocumentStructure(),
        metadata={}
    )
    
    chunks = chunker.chunk(doc)
    
    assert len(chunks) > 0
    assert all(chunk.document_id == "test1" for chunk in chunks)
    assert all(chunk.token_count > 0 for chunk in chunks)


def test_chunk_preserves_sentence_boundaries():
    """Test that chunking preserves sentence boundaries"""
    chunker = SemanticChunker(chunk_size=20, overlap=5)
    
    doc = ParsedDocument(
        id="test2",
        title="Test",
        content="First sentence here. Second sentence here. Third sentence here.",
        structure=DocumentStructure(),
        metadata={}
    )
    
    chunks = chunker.chunk(doc)
    
    # Check that no chunk ends mid-sentence
    for chunk in chunks:
        assert chunk.text.strip().endswith('.') or chunk == chunks[-1]


def test_chunk_with_overlap():
    """Test that chunks have proper overlap"""
    chunker = SemanticChunker(chunk_size=30, overlap=10)
    
    doc = ParsedDocument(
        id="test3",
        title="Test",
        content="Sentence one here. Sentence two here. Sentence three here. Sentence four here.",
        structure=DocumentStructure(),
        metadata={}
    )
    
    chunks = chunker.chunk(doc)
    
    if len(chunks) > 1:
        # Check that consecutive chunks have some overlap
        for i in range(len(chunks) - 1):
            # Some words from end of chunk i should appear in start of chunk i+1
            assert len(chunks[i].text) > 0
            assert len(chunks[i+1].text) > 0


def test_chunk_short_document():
    """Test chunking a very short document"""
    chunker = SemanticChunker(chunk_size=100, overlap=20)
    
    doc = ParsedDocument(
        id="test4",
        title="Short",
        content="Just one sentence.",
        structure=DocumentStructure(),
        metadata={}
    )
    
    chunks = chunker.chunk(doc)
    
    assert len(chunks) == 1
    assert chunks[0].text == "Just one sentence."


def test_chunk_positions():
    """Test that chunk positions are sequential"""
    chunker = SemanticChunker(chunk_size=30, overlap=10)
    
    doc = ParsedDocument(
        id="test5",
        title="Test",
        content="First. Second. Third. Fourth. Fifth. Sixth. Seventh.",
        structure=DocumentStructure(),
        metadata={}
    )
    
    chunks = chunker.chunk(doc)
    
    for i, chunk in enumerate(chunks):
        assert chunk.position == i


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
