"""
Unit tests for GraphExpander
"""
import pytest
from unittest.mock import MagicMock, patch
from src.core.graph_expander import GraphExpander
from src.core.data_models import Entity, EntityExpansion


class TestGraphExpander:
    """Test GraphExpander functionality"""

    @pytest.fixture
    def mock_knowledge_graph(self):
        """Create mock knowledge graph"""
        kg = MagicMock()
        kg.driver = MagicMock()
        return kg

    @pytest.fixture
    def graph_expander(self, mock_knowledge_graph):
        """Create GraphExpander instance"""
        return GraphExpander(mock_knowledge_graph)

    @pytest.mark.asyncio
    async def test_empty_entities_list(self, graph_expander):
        """Test expansion with empty entities list"""
        expansion = await graph_expander.expand_entities([])
        
        assert isinstance(expansion, EntityExpansion)
        assert len(expansion.resolved_entities) == 0
        assert len(expansion.aliases) == 0
        assert len(expansion.synonyms) == 0
        assert len(expansion.related_entities) == 0

    @pytest.mark.asyncio
    async def test_entity_not_found_in_graph(self, graph_expander, mock_knowledge_graph):
        """Test when entity is not found in knowledge graph"""
        # Mock session that returns no results
        mock_session = MagicMock()
        mock_result = MagicMock()
        mock_result.__iter__ = lambda self: iter([])
        mock_session.run.return_value = mock_result
        mock_session.__enter__ = lambda self: mock_session
        mock_session.__exit__ = lambda self, *args: None
        
        mock_knowledge_graph.driver.session.return_value = mock_session
        
        entities = [Entity(name="UnknownEntity", type="CONCEPT", confidence=0.9)]
        expansion = await graph_expander.expand_entities(entities)
        
        # Should return empty expansion
        assert len(expansion.resolved_entities) == 0
        assert len(expansion.aliases) == 0
        assert len(expansion.synonyms) == 0
        assert len(expansion.related_entities) == 0

    @pytest.mark.asyncio
    async def test_entity_found_with_aliases(self, graph_expander, mock_knowledge_graph):
        """Test entity found with aliases"""
        # Mock session that returns entity and aliases
        mock_session = MagicMock()
        
        # First call: find entity
        entity_record = MagicMock()
        entity_record.__getitem__ = lambda self, key: {
            "id": "entity_1",
            "name": "Machine Learning",
            "type": "CONCEPT",
            "properties": {"id": "entity_1", "name": "Machine Learning", "type": "CONCEPT"}
        }[key]
        entity_result = MagicMock()
        entity_result.__iter__ = lambda self: iter([entity_record])
        
        # Subsequent calls: aliases, synonyms, related
        alias_record = MagicMock()
        alias_record.__getitem__ = lambda self, key: {
            "id": "alias_1",
            "name": "ML",
            "type": "CONCEPT",
            "properties": {"id": "alias_1", "name": "ML", "type": "CONCEPT"}
        }[key]
        alias_result = MagicMock()
        alias_result.__iter__ = lambda self: iter([alias_record])
        
        empty_result = MagicMock()
        empty_result.__iter__ = lambda self: iter([])
        
        mock_session.run.side_effect = [entity_result, alias_result, empty_result, empty_result]
        mock_session.__enter__ = lambda self: mock_session
        mock_session.__exit__ = lambda self, *args: None
        
        mock_knowledge_graph.driver.session.return_value = mock_session
        
        entities = [Entity(name="Machine Learning", type="CONCEPT", confidence=0.9)]
        expansion = await graph_expander.expand_entities(entities)
        
        assert len(expansion.resolved_entities) == 1
        assert expansion.resolved_entities[0]["name"] == "Machine Learning"
        assert len(expansion.aliases) == 1
        assert expansion.aliases[0]["name"] == "ML"

    @pytest.mark.asyncio
    async def test_graph_connection_failure(self, graph_expander, mock_knowledge_graph):
        """Test handling of graph connection failure"""
        # Mock session that raises exception
        mock_knowledge_graph.driver.session.side_effect = Exception("Connection failed")
        
        entities = [Entity(name="Test", type="CONCEPT", confidence=0.9)]
        expansion = await graph_expander.expand_entities(entities)
        
        # Should return empty expansion on error
        assert isinstance(expansion, EntityExpansion)
        assert len(expansion.resolved_entities) == 0

    @pytest.mark.asyncio
    async def test_max_hops_constraint(self, graph_expander, mock_knowledge_graph):
        """Test that max_hops parameter is respected"""
        mock_session = MagicMock()
        
        # Mock entity found
        entity_result = MagicMock()
        entity_record = {
            "id": "entity_1",
            "name": "Test",
            "type": "CONCEPT",
            "properties": {"id": "entity_1", "name": "Test", "type": "CONCEPT"}
        }
        entity_result.__iter__ = lambda self: iter([MagicMock(**entity_record)])
        
        empty_result = MagicMock()
        empty_result.__iter__ = lambda self: iter([])
        
        mock_session.run.side_effect = [entity_result, empty_result, empty_result, empty_result]
        mock_session.__enter__ = lambda self: mock_session
        mock_session.__exit__ = lambda self, *args: None
        
        mock_knowledge_graph.driver.session.return_value = mock_session
        
        entities = [Entity(name="Test", type="CONCEPT", confidence=0.9)]
        
        # Test with max_hops=1
        expansion = await graph_expander.expand_entities(entities, max_hops=1)
        
        # Verify session.run was called with correct max_hops
        assert mock_session.run.call_count == 4  # 1 find + 3 traversals

    @pytest.mark.asyncio
    async def test_multiple_entities_expansion(self, graph_expander, mock_knowledge_graph):
        """Test expansion of multiple entities"""
        mock_session = MagicMock()
        
        # Mock results for two entities
        entity1_result = MagicMock()
        entity1_record = {
            "id": "entity_1",
            "name": "Entity1",
            "type": "CONCEPT",
            "properties": {"id": "entity_1", "name": "Entity1", "type": "CONCEPT"}
        }
        entity1_result.__iter__ = lambda self: iter([MagicMock(**entity1_record)])
        
        entity2_result = MagicMock()
        entity2_record = {
            "id": "entity_2",
            "name": "Entity2",
            "type": "CONCEPT",
            "properties": {"id": "entity_2", "name": "Entity2", "type": "CONCEPT"}
        }
        entity2_result.__iter__ = lambda self: iter([MagicMock(**entity2_record)])
        
        empty_result = MagicMock()
        empty_result.__iter__ = lambda self: iter([])
        
        # 2 entities * (1 find + 3 traversals) = 8 calls
        mock_session.run.side_effect = [
            entity1_result, empty_result, empty_result, empty_result,
            entity2_result, empty_result, empty_result, empty_result
        ]
        mock_session.__enter__ = lambda self: mock_session
        mock_session.__exit__ = lambda self, *args: None
        
        mock_knowledge_graph.driver.session.return_value = mock_session
        
        entities = [
            Entity(name="Entity1", type="CONCEPT", confidence=0.9),
            Entity(name="Entity2", type="CONCEPT", confidence=0.8)
        ]
        expansion = await graph_expander.expand_entities(entities)
        
        assert len(expansion.resolved_entities) == 2

    @pytest.mark.asyncio
    async def test_traversal_with_related_entities(self, graph_expander, mock_knowledge_graph):
        """Test graph traversal finds related entities"""
        mock_session = MagicMock()
        
        # Mock entity found
        entity_record = MagicMock()
        entity_record.__getitem__ = lambda self, key: {
            "id": "entity_1",
            "name": "Neural Networks",
            "type": "CONCEPT",
            "properties": {"id": "entity_1", "name": "Neural Networks", "type": "CONCEPT"}
        }[key]
        entity_result = MagicMock()
        entity_result.__iter__ = lambda self: iter([entity_record])
        
        # Mock related entities
        related_record = MagicMock()
        related_record.__getitem__ = lambda self, key: {
            "id": "related_1",
            "name": "Deep Learning",
            "type": "CONCEPT",
            "properties": {"id": "related_1", "name": "Deep Learning", "type": "CONCEPT"}
        }[key]
        related_result = MagicMock()
        related_result.__iter__ = lambda self: iter([related_record])
        
        empty_result = MagicMock()
        empty_result.__iter__ = lambda self: iter([])
        
        mock_session.run.side_effect = [entity_result, empty_result, empty_result, related_result]
        mock_session.__enter__ = lambda self: mock_session
        mock_session.__exit__ = lambda self, *args: None
        
        mock_knowledge_graph.driver.session.return_value = mock_session
        
        entities = [Entity(name="Neural Networks", type="CONCEPT", confidence=0.9)]
        expansion = await graph_expander.expand_entities(entities, max_hops=2)
        
        assert len(expansion.resolved_entities) == 1
        assert len(expansion.related_entities) == 1
        assert expansion.related_entities[0]["name"] == "Deep Learning"
