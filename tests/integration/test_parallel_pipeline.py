"""
Integration test for parallel pipeline
"""
import pytest
from unittest.mock import Mock, AsyncMock, MagicMock
from src.core.orchestrator import RAGOrchestrator


class TestParallelPipeline:
    """Integration tests for the parallel pipeline"""
    
    @pytest.fixture
    def mock_config(self):
        """Create a mock configuration"""
        config = Mock()
        config.rrf_k_parameter = 60
        config.graph_traversal_max_hops = 2
        config.parallel_llm_timeout_seconds = 30.0
        config.validate = Mock()
        
        # Database config
        config.database = Mock()
        config.database.qdrant_url = "http://localhost:6333"
        config.database.qdrant_collection = "test"
        config.database.elasticsearch_url = "http://localhost:9200"
        config.database.elasticsearch_index = "test"
        config.database.neo4j_uri = "bolt://localhost:7687"
        config.database.neo4j_user = "neo4j"
        config.database.neo4j_password = "password"
        
        # LLM config
        config.llm = Mock()
        config.llm.groq_api_key = "test_key"
        config.llm.groq_model = "test_model"
        config.llm.max_tokens = 1000
        config.llm.temperature = 0.7
        config.llm.embedding_model = "all-MiniLM-L6-v2"
        config.llm.embedding_dim = 384
        config.llm.rerank_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        
        # Retrieval config
        config.retrieval = Mock()
        config.retrieval.default_top_k = 10
        
        # Quality config
        config.quality = Mock()
        config.quality.groundedness_threshold = 0.85
        config.quality.completeness_threshold = 0.75
        config.quality.citation_threshold = 0.95
        
        return config
    
    @pytest.mark.asyncio
    async def test_orchestrator_initialization(self, mock_config):
        """Test that orchestrator initializes with parallel components"""
        orchestrator = RAGOrchestrator(mock_config)
        
        # Check that parallel components are None before initialization
        assert orchestrator.entity_extractor is None
        assert orchestrator.graph_expander is None
        assert orchestrator.cognitive_expander is None
        assert orchestrator.dual_retrieval_layer is None
        assert orchestrator.rrf_ranker is None
        assert orchestrator.parallel_llm_executor is None
        assert orchestrator.reduction_engine is None
        assert orchestrator.agent_synthesizer is None
        
        # Note: We can't actually initialize without real database connections
        # This test just verifies the structure is in place
    
    def test_orchestrator_has_parallel_method(self, mock_config):
        """Test that orchestrator has process_query_parallel method"""
        orchestrator = RAGOrchestrator(mock_config)
        
        assert hasattr(orchestrator, 'process_query_parallel')
        assert callable(orchestrator.process_query_parallel)
    
    def test_orchestrator_has_original_method(self, mock_config):
        """Test that orchestrator still has original process_query method"""
        orchestrator = RAGOrchestrator(mock_config)
        
        assert hasattr(orchestrator, 'process_query')
        assert callable(orchestrator.process_query)
