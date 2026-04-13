"""
Integration tests for feature flag and backward compatibility
"""
import pytest
from unittest.mock import Mock
from config.settings import AdvancedRAGConfig, ParallelPipelineConfig


class TestFeatureFlag:
    """Tests for feature flag functionality"""
    
    def test_parallel_pipeline_config_defaults(self):
        """Test that parallel pipeline config has correct defaults"""
        config = ParallelPipelineConfig()
        
        assert config.use_parallel_pipeline == False  # Default is False
        assert config.graph_traversal_max_hops == 2
        assert config.parallel_llm_top_k == 5
        assert config.rrf_k_parameter == 60
        assert config.parallel_llm_max_concurrency == 5
        assert config.parallel_llm_timeout_seconds == 30.0
        assert config.reduction_confidence_threshold == 0.5
    
    def test_config_validation_parallel_parameters(self):
        """Test validation of parallel pipeline parameters"""
        config = AdvancedRAGConfig()
        
        # Valid config should pass
        config.validate()
        
        # Invalid top_k
        config.parallel_pipeline.parallel_llm_top_k = 0
        with pytest.raises(ValueError, match="Parallel LLM top-k must be positive"):
            config.validate()
        config.parallel_pipeline.parallel_llm_top_k = 5
        
        # Invalid rrf_k
        config.parallel_pipeline.rrf_k_parameter = -1
        with pytest.raises(ValueError, match="RRF k parameter must be positive"):
            config.validate()
        config.parallel_pipeline.rrf_k_parameter = 60
        
        # Invalid confidence threshold
        config.parallel_pipeline.reduction_confidence_threshold = 1.5
        with pytest.raises(ValueError, match="Reduction confidence threshold must be between 0 and 1"):
            config.validate()
        config.parallel_pipeline.reduction_confidence_threshold = 0.5
        
        # Invalid max hops
        config.parallel_pipeline.graph_traversal_max_hops = 0
        with pytest.raises(ValueError, match="Graph traversal max hops must be positive"):
            config.validate()
        config.parallel_pipeline.graph_traversal_max_hops = 2
        
        # Invalid concurrency
        config.parallel_pipeline.parallel_llm_max_concurrency = 0
        with pytest.raises(ValueError, match="Parallel LLM max concurrency must be positive"):
            config.validate()
        config.parallel_pipeline.parallel_llm_max_concurrency = 5
        
        # Invalid timeout
        config.parallel_pipeline.parallel_llm_timeout_seconds = -1.0
        with pytest.raises(ValueError, match="Parallel LLM timeout must be positive"):
            config.validate()
    
    def test_config_has_parallel_pipeline_section(self):
        """Test that config has parallel_pipeline section"""
        config = AdvancedRAGConfig()
        
        assert hasattr(config, 'parallel_pipeline')
        assert isinstance(config.parallel_pipeline, ParallelPipelineConfig)
    
    def test_feature_flag_can_be_toggled(self):
        """Test that feature flag can be toggled"""
        config = AdvancedRAGConfig()
        
        # Default is False
        assert config.parallel_pipeline.use_parallel_pipeline == False
        
        # Can be set to True
        config.parallel_pipeline.use_parallel_pipeline = True
        assert config.parallel_pipeline.use_parallel_pipeline == True
        
        # Can be set back to False
        config.parallel_pipeline.use_parallel_pipeline = False
        assert config.parallel_pipeline.use_parallel_pipeline == False
