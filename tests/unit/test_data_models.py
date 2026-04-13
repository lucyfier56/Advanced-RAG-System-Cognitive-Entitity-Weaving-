"""
Unit tests for data models
"""
import pytest
from src.core.data_models import (
    Entity,
    EntityExpansion,
    ExpandedQuery,
    RankedDocument,
    RankedList,
    StructuredOutput,
    Conflict,
    ReducedOutputs,
    FinalAnswer
)


class TestEntity:
    """Tests for Entity model"""
    
    def test_entity_creation(self):
        """Test creating a valid entity"""
        entity = Entity(name="Python", type="PRODUCT", confidence=0.9)
        assert entity.name == "Python"
        assert entity.type == "PRODUCT"
        assert entity.confidence == 0.9
    
    def test_entity_confidence_validation(self):
        """Test confidence validation"""
        with pytest.raises(ValueError):
            Entity(name="Test", type="OTHER", confidence=1.5)
        
        with pytest.raises(ValueError):
            Entity(name="Test", type="OTHER", confidence=-0.1)


class TestRankedList:
    """Tests for RankedList model"""
    
    def test_ranked_list_creation(self):
        """Test creating a ranked list"""
        ranked_list = RankedList()
        assert len(ranked_list) == 0
    
    def test_add_document(self):
        """Test adding documents to ranked list"""
        ranked_list = RankedList()
        doc = RankedDocument(
            id="doc1",
            title="Test",
            content="Content",
            rank=1,
            score=0.9,
            source="bm25"
        )
        ranked_list.add(doc)
        assert len(ranked_list) == 1
    
    def test_get_top_k(self):
        """Test getting top K documents"""
        ranked_list = RankedList()
        for i in range(10):
            doc = RankedDocument(
                id=f"doc{i}",
                title=f"Test {i}",
                content=f"Content {i}",
                rank=i + 1,
                score=1.0 - (i * 0.1),
                source="bm25"
            )
            ranked_list.add(doc)
        
        top_3 = ranked_list.get_top_k(3)
        assert len(top_3) == 3
        assert top_3[0].id == "doc0"


class TestStructuredOutput:
    """Tests for StructuredOutput model"""
    
    def test_structured_output_creation(self):
        """Test creating a valid structured output"""
        output = StructuredOutput(
            answer="Test answer",
            claims=["claim1", "claim2"],
            citations=["citation1"],
            confidence=0.8,
            source_document_id="doc1"
        )
        assert output.answer == "Test answer"
        assert len(output.claims) == 2
        assert output.confidence == 0.8
    
    def test_confidence_clamping(self):
        """Test confidence is clamped to [0, 1]"""
        output = StructuredOutput(
            answer="Test",
            claims=[],
            citations=[],
            confidence=1.5,
            source_document_id="doc1"
        )
        assert output.confidence == 1.0
        
        output2 = StructuredOutput(
            answer="Test",
            claims=[],
            citations=[],
            confidence=-0.5,
            source_document_id="doc1"
        )
        assert output2.confidence == 0.0
    
    def test_invalid_types(self):
        """Test validation of field types"""
        with pytest.raises(ValueError):
            StructuredOutput(
                answer=123,  # Should be string
                claims=[],
                citations=[],
                confidence=0.5,
                source_document_id="doc1"
            )
        
        with pytest.raises(ValueError):
            StructuredOutput(
                answer="Test",
                claims="not a list",  # Should be list
                citations=[],
                confidence=0.5,
                source_document_id="doc1"
            )


class TestEntityExpansion:
    """Tests for EntityExpansion model"""
    
    def test_entity_expansion_creation(self):
        """Test creating entity expansion"""
        expansion = EntityExpansion()
        assert len(expansion.resolved_entities) == 0
        assert len(expansion.aliases) == 0
        assert len(expansion.synonyms) == 0
        assert len(expansion.related_entities) == 0


class TestExpandedQuery:
    """Tests for ExpandedQuery model"""
    
    def test_expanded_query_creation(self):
        """Test creating expanded query"""
        expansion = EntityExpansion()
        query = ExpandedQuery(
            original="test query",
            expanded="test query expanded",
            added_terms=["expanded"],
            entity_expansion=expansion
        )
        assert query.original == "test query"
        assert query.expanded == "test query expanded"
        assert len(query.added_terms) == 1
