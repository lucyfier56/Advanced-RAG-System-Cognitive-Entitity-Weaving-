"""
Unit tests for EntityExtractor
"""
import pytest
from unittest.mock import Mock, AsyncMock
from src.core.entity_extractor import EntityExtractor
from src.core.data_models import Entity


class TestEntityExtractor:
    """Tests for EntityExtractor class"""
    
    @pytest.fixture
    def mock_llm_client(self):
        """Create a mock LLM client"""
        mock = Mock()
        mock.generate = Mock()
        return mock
    
    @pytest.fixture
    def entity_extractor(self, mock_llm_client):
        """Create EntityExtractor with mock LLM"""
        return EntityExtractor(mock_llm_client)
    
    @pytest.mark.asyncio
    async def test_empty_query_handling(self, entity_extractor):
        """Test that empty queries return empty list"""
        result = await entity_extractor.extract_entities("")
        assert result == []
        
        result = await entity_extractor.extract_entities("   ")
        assert result == []
    
    @pytest.mark.asyncio
    async def test_query_with_no_entities(self, entity_extractor, mock_llm_client):
        """Test query with no entities returns empty list"""
        mock_llm_client.generate.return_value = "[]"
        
        result = await entity_extractor.extract_entities("What is the weather?")
        assert result == []
    
    @pytest.mark.asyncio
    async def test_query_with_multiple_entities(self, entity_extractor, mock_llm_client):
        """Test extracting multiple entities"""
        mock_llm_client.generate.return_value = """[
            {"name": "Python", "type": "PRODUCT", "confidence": 0.9},
            {"name": "Google", "type": "ORGANIZATION", "confidence": 0.95}
        ]"""
        
        result = await entity_extractor.extract_entities("How does Python work at Google?")
        
        assert len(result) == 2
        assert result[0].name == "Python"
        assert result[0].type == "PRODUCT"
        assert result[0].confidence == 0.9
        assert result[1].name == "Google"
        assert result[1].type == "ORGANIZATION"
    
    @pytest.mark.asyncio
    async def test_llm_failure_fallback(self, entity_extractor, mock_llm_client):
        """Test that LLM failures return empty list"""
        mock_llm_client.generate.side_effect = Exception("LLM error")
        
        result = await entity_extractor.extract_entities("Test query")
        assert result == []
    
    @pytest.mark.asyncio
    async def test_invalid_json_handling(self, entity_extractor, mock_llm_client):
        """Test handling of invalid JSON responses"""
        mock_llm_client.generate.return_value = "not valid json"
        
        result = await entity_extractor.extract_entities("Test query")
        assert result == []
    
    @pytest.mark.asyncio
    async def test_markdown_code_block_handling(self, entity_extractor, mock_llm_client):
        """Test handling of JSON in markdown code blocks"""
        mock_llm_client.generate.return_value = """```json
[
    {"name": "Python", "type": "PRODUCT", "confidence": 0.9}
]
```"""
        
        result = await entity_extractor.extract_entities("Python programming")
        
        assert len(result) == 1
        assert result[0].name == "Python"
    
    @pytest.mark.asyncio
    async def test_invalid_entity_skipped(self, entity_extractor, mock_llm_client):
        """Test that invalid entities are skipped"""
        mock_llm_client.generate.return_value = """[
            {"name": "Valid", "type": "PRODUCT", "confidence": 0.9},
            {"name": "Invalid", "type": "PRODUCT"},
            {"name": "AlsoValid", "type": "CONCEPT", "confidence": 0.8}
        ]"""
        
        result = await entity_extractor.extract_entities("Test query")
        
        # Should skip the invalid entity (missing confidence)
        assert len(result) == 2
        assert result[0].name == "Valid"
        assert result[1].name == "AlsoValid"
    
    @pytest.mark.asyncio
    async def test_confidence_out_of_range(self, entity_extractor, mock_llm_client):
        """Test that entities with invalid confidence are skipped"""
        mock_llm_client.generate.return_value = """[
            {"name": "Valid", "type": "PRODUCT", "confidence": 0.9},
            {"name": "TooHigh", "type": "PRODUCT", "confidence": 1.5},
            {"name": "TooLow", "type": "PRODUCT", "confidence": -0.1}
        ]"""
        
        result = await entity_extractor.extract_entities("Test query")
        
        # Should skip entities with invalid confidence
        assert len(result) == 1
        assert result[0].name == "Valid"
    
    def test_build_ner_prompt(self, entity_extractor):
        """Test NER prompt building"""
        prompt = entity_extractor._build_ner_prompt("Test query")
        
        assert "Test query" in prompt
        assert "JSON" in prompt
        assert "name" in prompt
        assert "type" in prompt
        assert "confidence" in prompt
