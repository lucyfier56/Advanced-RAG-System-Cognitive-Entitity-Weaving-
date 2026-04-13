"""
Integration tests for API parameter handling
"""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from src.api.main import QueryRequest


class TestAPIParameters:
    """Test API parameter handling and backward compatibility"""

    def test_query_request_with_old_parameters(self):
        """Test that QueryRequest works with old parameters only"""
        request = QueryRequest(
            question="What is machine learning?",
            groundedness_threshold=0.85,
            completeness_threshold=0.75,
            citation_threshold=0.95,
            top_k=12,
            enable_self_correction=True,
            max_correction_iterations=3,
            allow_web_expansion=False,
            query_type="lookup"
        )
        
        assert request.question == "What is machine learning?"
        assert request.groundedness_threshold == 0.85
        assert request.top_k == 12
        assert request.use_parallel is None
        assert request.parallel_llm_top_k is None
        assert request.reduction_confidence_threshold is None

    def test_query_request_with_new_parameters(self):
        """Test that QueryRequest works with new parallel parameters"""
        request = QueryRequest(
            question="What is machine learning?",
            use_parallel=True,
            parallel_llm_top_k=7,
            reduction_confidence_threshold=0.6
        )
        
        assert request.question == "What is machine learning?"
        assert request.use_parallel is True
        assert request.parallel_llm_top_k == 7
        assert request.reduction_confidence_threshold == 0.6

    def test_query_request_with_parallel_pipeline_true(self):
        """Test QueryRequest with parallel_pipeline=True"""
        request = QueryRequest(
            question="Explain neural networks",
            use_parallel=True,
            parallel_llm_top_k=5,
            reduction_confidence_threshold=0.5
        )
        
        assert request.use_parallel is True
        assert request.parallel_llm_top_k == 5
        assert request.reduction_confidence_threshold == 0.5

    def test_query_request_with_parallel_pipeline_false(self):
        """Test QueryRequest with parallel_pipeline=False"""
        request = QueryRequest(
            question="Explain neural networks",
            use_parallel=False,
            groundedness_threshold=0.9,
            completeness_threshold=0.8
        )
        
        assert request.use_parallel is False
        assert request.groundedness_threshold == 0.9
        assert request.completeness_threshold == 0.8

    def test_parallel_llm_top_k_validation(self):
        """Test that parallel_llm_top_k is validated"""
        # Valid value
        request = QueryRequest(
            question="Test",
            parallel_llm_top_k=10
        )
        assert request.parallel_llm_top_k == 10
        
        # Test boundary values
        request_min = QueryRequest(
            question="Test",
            parallel_llm_top_k=1
        )
        assert request_min.parallel_llm_top_k == 1
        
        request_max = QueryRequest(
            question="Test",
            parallel_llm_top_k=20
        )
        assert request_max.parallel_llm_top_k == 20
        
        # Invalid values should raise validation error
        with pytest.raises(Exception):  # Pydantic ValidationError
            QueryRequest(
                question="Test",
                parallel_llm_top_k=0
            )
        
        with pytest.raises(Exception):  # Pydantic ValidationError
            QueryRequest(
                question="Test",
                parallel_llm_top_k=21
            )

    def test_reduction_confidence_threshold_validation(self):
        """Test that reduction_confidence_threshold is validated"""
        # Valid value
        request = QueryRequest(
            question="Test",
            reduction_confidence_threshold=0.5
        )
        assert request.reduction_confidence_threshold == 0.5
        
        # Test boundary values
        request_min = QueryRequest(
            question="Test",
            reduction_confidence_threshold=0.0
        )
        assert request_min.reduction_confidence_threshold == 0.0
        
        request_max = QueryRequest(
            question="Test",
            reduction_confidence_threshold=1.0
        )
        assert request_max.reduction_confidence_threshold == 1.0
        
        # Invalid values should raise validation error
        with pytest.raises(Exception):  # Pydantic ValidationError
            QueryRequest(
                question="Test",
                reduction_confidence_threshold=-0.1
            )
        
        with pytest.raises(Exception):  # Pydantic ValidationError
            QueryRequest(
                question="Test",
                reduction_confidence_threshold=1.1
            )

    def test_api_signature_compatibility(self):
        """Test that API maintains backward compatibility"""
        # Old-style request (no parallel parameters)
        old_request = QueryRequest(
            question="What is AI?",
            top_k=10
        )
        
        # Should have default values for new parameters
        assert old_request.use_parallel is None
        assert old_request.parallel_llm_top_k is None
        assert old_request.reduction_confidence_threshold is None
        
        # New-style request (with parallel parameters)
        new_request = QueryRequest(
            question="What is AI?",
            use_parallel=True,
            parallel_llm_top_k=5,
            reduction_confidence_threshold=0.6
        )
        
        # Should have all parameters set
        assert new_request.use_parallel is True
        assert new_request.parallel_llm_top_k == 5
        assert new_request.reduction_confidence_threshold == 0.6

    def test_mixed_parameters(self):
        """Test that old and new parameters can be mixed"""
        request = QueryRequest(
            question="Explain transformers",
            groundedness_threshold=0.9,
            top_k=15,
            use_parallel=True,
            parallel_llm_top_k=8,
            reduction_confidence_threshold=0.7
        )
        
        # Old parameters
        assert request.groundedness_threshold == 0.9
        assert request.top_k == 15
        
        # New parameters
        assert request.use_parallel is True
        assert request.parallel_llm_top_k == 8
        assert request.reduction_confidence_threshold == 0.7
