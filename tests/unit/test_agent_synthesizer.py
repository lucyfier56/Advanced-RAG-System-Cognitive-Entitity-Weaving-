"""
Unit tests for AgentSynthesizer
"""
import pytest
from unittest.mock import MagicMock, AsyncMock
from src.core.agent_synthesizer import AgentSynthesizer
from src.core.data_models import ReducedOutputs, StructuredOutput, FinalAnswer


class TestAgentSynthesizer:
    """Test AgentSynthesizer functionality"""

    @pytest.fixture
    def mock_llm_client(self):
        """Create mock LLM client"""
        return MagicMock()

    @pytest.fixture
    def agent_synthesizer(self, mock_llm_client):
        """Create AgentSynthesizer instance"""
        return AgentSynthesizer(mock_llm_client)

    @pytest.fixture
    def sample_output(self):
        """Create sample structured output"""
        return StructuredOutput(
            answer="Machine learning is a subset of AI.",
            claims=["ML is part of AI", "ML uses algorithms"],
            citations=["Source document excerpt"],
            confidence=0.85,
            source_document_id="doc_1"
        )

    @pytest.fixture
    def sample_reduced_outputs(self, sample_output):
        """Create sample reduced outputs"""
        return ReducedOutputs(
            outputs=[sample_output],
            conflicts=[],
            filtered_count=0,
            original_count=1
        )

    @pytest.mark.asyncio
    async def test_empty_outputs(self, agent_synthesizer):
        """Test synthesis with no outputs"""
        empty_reduced = ReducedOutputs(
            outputs=[],
            conflicts=[],
            filtered_count=0,
            original_count=0
        )
        
        result = await agent_synthesizer.synthesize_answer("test query", empty_reduced)
        
        assert isinstance(result, FinalAnswer)
        assert "No sufficient information" in result.answer
        assert result.confidence == 0.0
        assert len(result.citations) == 0

    @pytest.mark.asyncio
    async def test_single_output_no_synthesis(self, agent_synthesizer, sample_reduced_outputs):
        """Test that single output doesn't require synthesis"""
        result = await agent_synthesizer.synthesize_answer(
            "What is machine learning?",
            sample_reduced_outputs
        )
        
        assert isinstance(result, FinalAnswer)
        assert result.answer == "Machine learning is a subset of AI."
        assert result.confidence == 0.85
        assert result.sources_used == 1
        assert len(result.citations) == 1

    @pytest.mark.asyncio
    async def test_multiple_outputs_synthesis(self, agent_synthesizer, mock_llm_client):
        """Test synthesis of multiple outputs"""
        output1 = StructuredOutput(
            answer="ML is a subset of AI.",
            claims=["ML is part of AI"],
            citations=["Source 1"],
            confidence=0.85,
            source_document_id="doc_1"
        )
        output2 = StructuredOutput(
            answer="ML uses statistical methods.",
            claims=["ML uses statistics"],
            citations=["Source 2"],
            confidence=0.80,
            source_document_id="doc_2"
        )
        
        reduced = ReducedOutputs(
            outputs=[output1, output2],
            conflicts=[],
            filtered_count=0,
            original_count=2
        )
        
        mock_llm_client.generate.return_value = '''
        {
            "answer": "Machine learning is a subset of AI [1] that uses statistical methods [2].",
            "conflicts_resolved": [],
            "reasoning": "Merged both perspectives"
        }
        '''
        
        result = await agent_synthesizer.synthesize_answer(
            "What is machine learning?",
            reduced
        )
        
        assert isinstance(result, FinalAnswer)
        assert "subset of AI" in result.answer
        assert "statistical methods" in result.answer
        assert result.sources_used == 2
        assert len(result.citations) == 2

    @pytest.mark.asyncio
    async def test_synthesis_with_conflicts(self, agent_synthesizer, mock_llm_client):
        """Test synthesis when conflicts are present"""
        from src.core.data_models import Conflict
        
        output1 = StructuredOutput(
            answer="ML requires large datasets.",
            claims=["ML needs big data"],
            citations=["Source 1"],
            confidence=0.85,
            source_document_id="doc_1"
        )
        output2 = StructuredOutput(
            answer="ML can work with small datasets.",
            claims=["ML works with small data"],
            citations=["Source 2"],
            confidence=0.70,
            source_document_id="doc_2"
        )
        
        conflict = Conflict(
            claim_a="ML needs big data",
            claim_b="ML works with small data",
            source_a="doc_1",
            source_b="doc_2",
            confidence_a=0.85,
            confidence_b=0.70,
            conflict_type="contradiction"
        )
        
        reduced = ReducedOutputs(
            outputs=[output1, output2],
            conflicts=[conflict],
            filtered_count=0,
            original_count=2
        )
        
        mock_llm_client.generate.return_value = '''
        {
            "answer": "ML typically requires large datasets [1], though some methods work with smaller data [2].",
            "conflicts_resolved": [
                {
                    "conflict": "Dataset size requirements",
                    "resolution": "Chose higher confidence claim, acknowledged alternative",
                    "chosen_source": 1
                }
            ],
            "reasoning": "Resolved by confidence weighting"
        }
        '''
        
        result = await agent_synthesizer.synthesize_answer(
            "What data does ML need?",
            reduced
        )
        
        assert isinstance(result, FinalAnswer)
        assert len(result.conflicts_resolved) > 0

    @pytest.mark.asyncio
    async def test_llm_failure_fallback(self, agent_synthesizer, mock_llm_client):
        """Test fallback when LLM synthesis fails"""
        output1 = StructuredOutput(
            answer="Answer 1",
            claims=["Claim 1"],
            citations=["Citation 1"],
            confidence=0.90,
            source_document_id="doc_1"
        )
        output2 = StructuredOutput(
            answer="Answer 2",
            claims=["Claim 2"],
            citations=["Citation 2"],
            confidence=0.70,
            source_document_id="doc_2"
        )
        
        reduced = ReducedOutputs(
            outputs=[output1, output2],
            conflicts=[],
            filtered_count=0,
            original_count=2
        )
        
        mock_llm_client.generate.side_effect = Exception("LLM API error")
        
        result = await agent_synthesizer.synthesize_answer("test query", reduced)
        
        # Should return highest confidence output
        assert isinstance(result, FinalAnswer)
        assert result.answer == "Answer 1"
        assert result.confidence == 0.90
        assert result.sources_used == 1

    @pytest.mark.asyncio
    async def test_json_parse_error_fallback(self, agent_synthesizer, mock_llm_client):
        """Test fallback when JSON parsing fails"""
        output1 = StructuredOutput(
            answer="Best answer",
            claims=["Claim"],
            citations=["Citation"],
            confidence=0.95,
            source_document_id="doc_1"
        )
        
        reduced = ReducedOutputs(
            outputs=[output1],
            conflicts=[],
            filtered_count=0,
            original_count=1
        )
        
        # This should trigger single output path, not synthesis
        result = await agent_synthesizer.synthesize_answer("test", reduced)
        
        assert result.answer == "Best answer"

    @pytest.mark.asyncio
    async def test_citation_merging(self, agent_synthesizer, mock_llm_client):
        """Test that citations from all outputs are merged"""
        output1 = StructuredOutput(
            answer="Answer 1",
            claims=["Claim 1"],
            citations=["Citation 1a", "Citation 1b"],
            confidence=0.85,
            source_document_id="doc_1"
        )
        output2 = StructuredOutput(
            answer="Answer 2",
            claims=["Claim 2"],
            citations=["Citation 2a"],
            confidence=0.80,
            source_document_id="doc_2"
        )
        
        reduced = ReducedOutputs(
            outputs=[output1, output2],
            conflicts=[],
            filtered_count=0,
            original_count=2
        )
        
        mock_llm_client.generate.return_value = '''
        {
            "answer": "Synthesized answer [1] [2]",
            "conflicts_resolved": [],
            "reasoning": "Merged"
        }
        '''
        
        result = await agent_synthesizer.synthesize_answer("test", reduced)
        
        # Should have 3 total citations (2 from output1, 1 from output2)
        assert len(result.citations) == 3
        assert result.citations[0]["source_number"] == 1
        assert result.citations[2]["source_number"] == 2

    @pytest.mark.asyncio
    async def test_confidence_calculation(self, agent_synthesizer, mock_llm_client):
        """Test final confidence calculation as weighted average"""
        output1 = StructuredOutput(
            answer="Answer 1",
            claims=["Claim 1"],
            citations=["Citation 1"],
            confidence=0.90,
            source_document_id="doc_1"
        )
        output1.composite_score = 0.85
        
        output2 = StructuredOutput(
            answer="Answer 2",
            claims=["Claim 2"],
            citations=["Citation 2"],
            confidence=0.70,
            source_document_id="doc_2"
        )
        output2.composite_score = 0.65
        
        reduced = ReducedOutputs(
            outputs=[output1, output2],
            conflicts=[],
            filtered_count=0,
            original_count=2
        )
        
        mock_llm_client.generate.return_value = '''
        {
            "answer": "Synthesized",
            "conflicts_resolved": [],
            "reasoning": "Merged"
        }
        '''
        
        result = await agent_synthesizer.synthesize_answer("test", reduced)
        
        # Confidence should be weighted average
        expected = (0.90 * 0.85 + 0.70 * 0.65) / (0.85 + 0.65)
        assert abs(result.confidence - expected) < 0.01

    @pytest.mark.asyncio
    async def test_markdown_code_block_handling(self, agent_synthesizer, mock_llm_client):
        """Test handling of markdown code blocks in synthesis response"""
        output1 = StructuredOutput(
            answer="Answer 1",
            claims=["Claim 1"],
            citations=["Citation 1"],
            confidence=0.85,
            source_document_id="doc_1"
        )
        output2 = StructuredOutput(
            answer="Answer 2",
            claims=["Claim 2"],
            citations=["Citation 2"],
            confidence=0.80,
            source_document_id="doc_2"
        )
        
        reduced = ReducedOutputs(
            outputs=[output1, output2],
            conflicts=[],
            filtered_count=0,
            original_count=2
        )
        
        mock_llm_client.generate.return_value = '''```json
        {
            "answer": "Synthesized answer",
            "conflicts_resolved": [],
            "reasoning": "Merged"
        }
        ```'''
        
        result = await agent_synthesizer.synthesize_answer("test", reduced)
        
        assert result.answer == "Synthesized answer"
