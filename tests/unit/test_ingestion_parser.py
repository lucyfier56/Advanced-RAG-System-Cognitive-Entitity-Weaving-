"""Unit tests for document parser"""
import pytest
from src.ingestion.parser import DocumentParser
from src.ingestion.models import RawDocument


def test_parse_simple_text():
    """Test parsing simple text document"""
    parser = DocumentParser()
    
    raw_doc = RawDocument(
        id="test1",
        title="Test Doc",
        content="This is a simple test document.",
        source_path="/test.txt",
        format="txt"
    )
    
    parsed = parser.parse(raw_doc)
    
    assert parsed.id == "test1"
    assert parsed.title == "Test Doc"
    assert parsed.content == "This is a simple test document."
    assert parsed.structure is not None


def test_parse_with_sections():
    """Test parsing document with sections"""
    parser = DocumentParser()
    
    content = """INTRODUCTION

This is the introduction section.

MAIN CONTENT

This is the main content section.
It has multiple lines.

CONCLUSION

This is the conclusion."""
    
    raw_doc = RawDocument(
        id="test2",
        title="Structured Doc",
        content=content,
        source_path="/test.txt",
        format="txt"
    )
    
    parsed = parser.parse(raw_doc)
    
    assert len(parsed.structure.sections) > 0
    assert len(parsed.structure.headings) > 0


def test_parse_empty_content_raises_error():
    """Test that empty content raises validation error"""
    with pytest.raises(ValueError, match="Document content cannot be empty"):
        RawDocument(
            id="test3",
            title="Empty",
            content="",
            source_path="/test.txt",
            format="txt"
        )


def test_parse_unsupported_format():
    """Test parsing unsupported format falls back to text"""
    parser = DocumentParser()
    
    raw_doc = RawDocument(
        id="test4",
        title="PDF Doc",
        content="This is PDF content.",
        source_path="/test.pdf",
        format="pdf"
    )
    
    # Should not raise error, falls back to text parsing
    parsed = parser.parse(raw_doc)
    assert parsed.content == "This is PDF content."


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
