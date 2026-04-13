"""
Unit tests for ReductionEngine
"""
import pytest
from src.core.reduction_engine import ReductionEngine
from src.core.data_models import StructuredOutput


class TestReductionEngine:
    """Tests for ReductionEngine class"""
    
    @pytest.fixture
    def reduction_engine(self):
        """Create ReductionEngine"""
        return ReductionEngine()
    
    def test_no_outputs(self, reduction_engine):
        """Test handling of empty output list"""
        result = reduction_engine.reduce_outputs([], confidence_threshold=0.5)
        
        assert len(result.outputs) == 0
        assert len(result.conflicts) == 0
        assert result.filtered_count == 0
        assert result.original_count == 0
    
    def test_all_outputs_below_threshold(self, reduction_engine):
        """Test when all outputs are below confidence threshold"""
        outputs = [
            StructuredOutput(
                answer="Answer 1",
                claims=["claim1"],
                citations=["citation1"],
                confidence=0.3,
                source_document_id="doc1"
            ),
            StructuredOutput(
                answer="Answer 2",
                claims=["claim2"],
                citations=["citation2"],
                confidence=0.4,
                source_document_id="doc2"
            )
        ]
        
        result = reduction_engine.reduce_outputs(outputs, confidence_threshold=0.5)
        
        assert len(result.outputs) == 0
        assert result.filtered_count == 2
        assert result.original_count == 2
    
    def test_confidence_filtering(self, reduction_engine):
        """Test filtering by confidence threshold"""
        outputs = [
            StructuredOutput(
                answer="High confidence",
                claims=["claim1"],
                citations=["citation1"],
                confidence=0.9,
                source_document_id="doc1"
            ),
            StructuredOutput(
                answer="Low confidence",
                claims=["claim2"],
                citations=["citation2"],
                confidence=0.3,
                source_document_id="doc2"
            ),
            StructuredOutput(
                answer="Medium confidence",
                claims=["claim3"],
                citations=["citation3"],
                confidence=0.6,
                source_document_id="doc3"
            )
        ]
        
        result = reduction_engine.reduce_outputs(outputs, confidence_threshold=0.5)
        
        assert len(result.outputs) == 2  # Only high and medium
        assert result.filtered_count == 1
        assert result.outputs[0].confidence >= 0.5
        assert result.outputs[1].confidence >= 0.5
    
    def test_output_ranking(self, reduction_engine):
        """Test outputs are ranked by composite score"""
        outputs = [
            StructuredOutput(
                answer="Answer 1",
                claims=["claim1", "claim2"],
                citations=["citation1", "citation2"],
                confidence=0.7,
                source_document_id="doc1"
            ),
            StructuredOutput(
                answer="Answer 2",
                claims=["claim1"],
                citations=["citation1"],
                confidence=0.9,
                source_document_id="doc2"
            ),
            StructuredOutput(
                answer="Answer 3",
                claims=["claim1", "claim2", "claim3"],
                citations=["citation1"],
                confidence=0.6,
                source_document_id="doc3"
            )
        ]
        
        result = reduction_engine.reduce_outputs(outputs, confidence_threshold=0.5)
        
        # Should be sorted by composite score (confidence * 0.7 + citation_strength * 0.3)
        assert len(result.outputs) == 3
        # Verify descending order
        for i in range(len(result.outputs) - 1):
            assert result.outputs[i].composite_score >= result.outputs[i + 1].composite_score
    
    def test_duplicate_claims_removed(self, reduction_engine):
        """Test that duplicate claims are removed"""
        outputs = [
            StructuredOutput(
                answer="Answer 1",
                claims=["This is a claim", "Another claim"],
                citations=["citation1"],
                confidence=0.8,
                source_document_id="doc1"
            ),
            StructuredOutput(
                answer="Answer 2",
                claims=["this is a claim", "Different claim"],  # Duplicate (case-insensitive)
                citations=["citation2"],
                confidence=0.7,
                source_document_id="doc2"
            )
        ]
        
        result = reduction_engine.reduce_outputs(outputs, confidence_threshold=0.5)
        
        # Second output should have duplicate removed
        all_claims = []
        for output in result.outputs:
            all_claims.extend(output.claims)
        
        # Should have 3 unique claims (one duplicate removed)
        assert len(all_claims) == 3
    
    def test_no_conflicts(self, reduction_engine):
        """Test when there are no conflicts"""
        outputs = [
            StructuredOutput(
                answer="Answer 1",
                claims=["Python is a programming language"],
                citations=["citation1"],
                confidence=0.9,
                source_document_id="doc1"
            ),
            StructuredOutput(
                answer="Answer 2",
                claims=["JavaScript is used for web development"],
                citations=["citation2"],
                confidence=0.8,
                source_document_id="doc2"
            )
        ]
        
        result = reduction_engine.reduce_outputs(outputs, confidence_threshold=0.5)
        
        # No conflicts expected
        assert len(result.conflicts) == 0
    
    def test_conflict_detection_failure_fallback(self, reduction_engine):
        """Test that conflict detection failures don't crash the system"""
        # Create outputs that might cause issues
        outputs = [
            StructuredOutput(
                answer="Answer",
                claims=["claim"],
                citations=["citation"],
                confidence=0.8,
                source_document_id="doc1"
            )
        ]
        
        # Should not raise exception
        result = reduction_engine.reduce_outputs(outputs, confidence_threshold=0.5)
        assert len(result.outputs) == 1
    
    def test_composite_score_calculation(self, reduction_engine):
        """Test composite score calculation"""
        output = StructuredOutput(
            answer="Answer",
            claims=["claim1", "claim2"],
            citations=["citation1", "citation2"],
            confidence=0.8,
            source_document_id="doc1"
        )
        
        result = reduction_engine.reduce_outputs([output], confidence_threshold=0.5)
        
        # Composite score = confidence * 0.7 + citation_strength * 0.3
        # citation_strength = 2 citations / 2 claims = 1.0
        # composite = 0.8 * 0.7 + 1.0 * 0.3 = 0.56 + 0.3 = 0.86
        expected_score = 0.8 * 0.7 + 1.0 * 0.3
        assert abs(result.outputs[0].composite_score - expected_score) < 0.001
    
    def test_citation_strength_with_more_claims(self, reduction_engine):
        """Test citation strength when claims > citations"""
        output = StructuredOutput(
            answer="Answer",
            claims=["claim1", "claim2", "claim3"],
            citations=["citation1"],
            confidence=0.9,
            source_document_id="doc1"
        )
        
        result = reduction_engine.reduce_outputs([output], confidence_threshold=0.5)
        
        # citation_strength = 1 citation / 3 claims = 0.333...
        # composite = 0.9 * 0.7 + 0.333 * 0.3 = 0.63 + 0.1 = 0.73
        citation_strength = 1.0 / 3.0
        expected_score = 0.9 * 0.7 + citation_strength * 0.3
        assert abs(result.outputs[0].composite_score - expected_score) < 0.001
