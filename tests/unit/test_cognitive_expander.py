"""
Unit tests for CognitiveExpander
"""
import pytest
from unittest.mock import MagicMock
from src.core.cognitive_expander import CognitiveExpander
from src.core.data_models import EntityExpansion, ExpandedQuery


class TestCognitiveExpander:
    """Test CognitiveExpander functionality"""

    @pytest.fixture
    def mock_llm_client(self):
        """Create mock LLM client"""
        return MagicMock()

    @pytest.fixture
    def cognitive_expander(self, mock_llm_client):
        """Create CognitiveExpander instance"""
        return CognitiveExpander(mock_llm_client)

    @pytest.fixture
    def sample_entity_expansion(self):
        """Create sample entity expansion"""
        expansion = EntityExpansion()
        expansion.resolved_entities = [
            {"id": "1", "name": "Machine Learning", "type": "CONCEPT", "properties": {}}
        ]
        expansion.aliases = [
            {"id": "2", "name": "ML", "type": "CONCEPT", "properties": {}}
        ]
        expansion.synonyms = [
            {"id": "3", "name": "Statistical Learning", "type": "CONCEPT", "properties": {}}
        ]
        expansion.related_entities = [
            {"id": "4", "name": "Neural Networks", "type": "CONCEPT", "properties": {}}
        ]
        return expansion

    @pytest.mark.asyncio
    async def test_successful_expansion(self, cognitive_expander, mock_llm_client, sample_entity_expansion):
        """Test successful query expansion"""
        mock_llm_client.generate.return_value = '''
        {
            "expanded_query": "What is machine learning and statistical learning in neural networks?",
            "added_terms": ["statistical learning", "neural networks"],
            "reasoning": "Added related concepts from entity expansion"
        }
        '''
        
        result = await cognitive_expander.expand_query(
            "What is machine learning?",
            sample_entity_expansion
        )
        
        assert isinstance(result, ExpandedQuery)
        assert result.original == "What is machine learning?"
        assert "statistical learning" in result.expanded.lower()
        assert len(result.added_terms) == 2
        assert result.reasoning is not None

    @pytest.mark.asyncio
    async def test_llm_failure_fallback(self, cognitive_expander, mock_llm_client, sample_entity_expansion):
        """Test fallback when LLM fails"""
        mock_llm_client.generate.side_effect = Exception("LLM API error")
        
        result = await cognitive_expander.expand_query(
            "What is machine learning?",
            sample_entity_expansion
        )
        
        assert isinstance(result, ExpandedQuery)
        assert result.original == "What is machine learning?"
        # Fallback should append entity names
        assert "Machine Learning" in result.expanded or "ML" in result.expanded
        assert "Fallback" in result.reasoning

    @pytest.mark.asyncio
    async def test_json_parse_error_fallback(self, cognitive_expander, mock_llm_client, sample_entity_expansion):
        """Test fallback when JSON parsing fails"""
        mock_llm_client.generate.return_value = "This is not valid JSON"
        
        result = await cognitive_expander.expand_query(
            "What is AI?",
            sample_entity_expansion
        )
        
        assert isinstance(result, ExpandedQuery)
        assert result.original == "What is AI?"
        assert "Fallback" in result.reasoning

    @pytest.mark.asyncio
    async def test_empty_entity_expansion(self, cognitive_expander, mock_llm_client):
        """Test expansion with empty entity expansion"""
        empty_expansion = EntityExpansion()
        
        mock_llm_client.generate.return_value = '''
        {
            "expanded_query": "What is AI?",
            "added_terms": [],
            "reasoning": "No additional context available"
        }
        '''
        
        result = await cognitive_expander.expand_query(
            "What is AI?",
            empty_expansion
        )
        
        assert isinstance(result, ExpandedQuery)
        assert result.original == "What is AI?"
        assert result.expanded == "What is AI?"

    @pytest.mark.asyncio
    async def test_markdown_code_block_handling(self, cognitive_expander, mock_llm_client, sample_entity_expansion):
        """Test handling of markdown code blocks in LLM response"""
        mock_llm_client.generate.return_value = '''```json
        {
            "expanded_query": "What is machine learning and ML?",
            "added_terms": ["ML"],
            "reasoning": "Added alias"
        }
        ```'''
        
        result = await cognitive_expander.expand_query(
            "What is machine learning?",
            sample_entity_expansion
        )
        
        assert isinstance(result, ExpandedQuery)
        assert "ML" in result.expanded

    @pytest.mark.asyncio
    async def test_missing_added_terms_field(self, cognitive_expander, mock_llm_client, sample_entity_expansion):
        """Test handling when added_terms field is missing"""
        mock_llm_client.generate.return_value = '''
        {
            "expanded_query": "What is machine learning?",
            "reasoning": "No terms added"
        }
        '''
        
        result = await cognitive_expander.expand_query(
            "What is machine learning?",
            sample_entity_expansion
        )
        
        assert isinstance(result, ExpandedQuery)
        assert result.added_terms == []

    @pytest.mark.asyncio
    async def test_fallback_limits_entity_count(self, cognitive_expander, mock_llm_client):
        """Test that fallback limits number of entities added"""
        # Create expansion with many entities
        large_expansion = EntityExpansion()
        large_expansion.resolved_entities = [
            {"id": str(i), "name": f"Entity{i}", "type": "CONCEPT", "properties": {}}
            for i in range(10)
        ]
        large_expansion.aliases = [
            {"id": str(i+10), "name": f"Alias{i}", "type": "CONCEPT", "properties": {}}
            for i in range(10)
        ]
        
        mock_llm_client.generate.side_effect = Exception("LLM error")
        
        result = await cognitive_expander.expand_query(
            "test query",
            large_expansion
        )
        
        # Fallback should limit to 3 entities + 2 aliases = 5 max
        assert len(result.added_terms) <= 5

    @pytest.mark.asyncio
    async def test_fallback_avoids_duplicates(self, cognitive_expander, mock_llm_client):
        """Test that fallback doesn't add terms already in query"""
        expansion = EntityExpansion()
        expansion.resolved_entities = [
            {"id": "1", "name": "machine learning", "type": "CONCEPT", "properties": {}}
        ]
        
        mock_llm_client.generate.side_effect = Exception("LLM error")
        
        result = await cognitive_expander.expand_query(
            "What is machine learning?",
            expansion
        )
        
        # Should not duplicate "machine learning" since it's already in query
        assert result.expanded.lower().count("machine learning") <= 2
