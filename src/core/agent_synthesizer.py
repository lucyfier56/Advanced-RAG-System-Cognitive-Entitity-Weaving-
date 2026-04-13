"""
Agent Synthesizer: Merge reduced outputs into coherent final answer
"""
import json
import logging
from typing import Dict, Any, List

from .data_models import ReducedOutputs, FinalAnswer
from .generation import LLMClient

logger = logging.getLogger(__name__)


class AgentSynthesizer:
    """Merge reduced outputs into coherent final answer with conflict resolution"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
    
    async def synthesize_answer(
        self,
        query: str,
        reduced_outputs: ReducedOutputs
    ) -> FinalAnswer:
        """
        Synthesize final answer from reduced outputs.
        
        Args:
            query: Original user query
            reduced_outputs: Filtered and ranked outputs
            
        Returns:
            FinalAnswer with merged content and citations
        """
        # Handle empty outputs
        if not reduced_outputs.outputs:
            logger.warning("No outputs to synthesize")
            return FinalAnswer(
                answer="No sufficient information found to answer the query.",
                citations=[],
                confidence=0.0
            )
        
        # Handle single output (no synthesis needed)
        if len(reduced_outputs.outputs) == 1:
            output = reduced_outputs.outputs[0]
            logger.info("Single output, no synthesis needed")
            return FinalAnswer(
                answer=output.answer,
                citations=self._build_citations(output),
                confidence=output.confidence,
                sources_used=1
            )
        
        # Multiple outputs: synthesize
        try:
            synthesis_prompt = self._build_synthesis_prompt(query, reduced_outputs)
            
            llm_response = await asyncio.to_thread(
                self.llm.generate,
                "You are synthesizing multiple perspectives into a coherent answer.",
                synthesis_prompt
            )
            
            synthesis_result = self._parse_json(llm_response)
            
            # Build final citations
            citations = self._merge_citations(reduced_outputs.outputs)
            
            return FinalAnswer(
                answer=synthesis_result["answer"],
                citations=citations,
                confidence=self._compute_final_confidence(reduced_outputs.outputs),
                conflicts_resolved=synthesis_result.get("conflicts_resolved", []),
                sources_used=len(reduced_outputs.outputs)
            )
            
        except Exception as e:
            logger.error(f"Synthesis failed: {e}")
            return self._fallback_synthesis(reduced_outputs)
    
    def _build_synthesis_prompt(self, query: str, reduced_outputs: ReducedOutputs) -> str:
        """Build synthesis prompt with all outputs and conflicts"""
        # Build context from all outputs
        outputs_text = ""
        for i, output in enumerate(reduced_outputs.outputs):
            outputs_text += f"""
Source {i+1} (confidence: {output.confidence:.2f}):
{output.answer}

Claims:
{chr(10).join(['- ' + claim for claim in output.claims])}

"""
        
        # Include conflicts if any
        conflicts_text = ""
        if reduced_outputs.conflicts:
            conflicts_text = "\nCONFLICTS DETECTED:\n"
            for conflict in reduced_outputs.conflicts[:5]:  # Limit to top 5
                conflicts_text += f"""
- "{conflict.claim_a[:100]}..." (confidence: {conflict.confidence_a:.2f})
  vs
  "{conflict.claim_b[:100]}..." (confidence: {conflict.confidence_b:.2f})
"""
        
        return f"""Synthesize multiple perspectives into a coherent answer.

Query: {query}

Available Information:
{outputs_text}
{conflicts_text}

Provide a synthesized answer as JSON:
{{
    "answer": "Coherent merged answer with inline citations [1], [2]",
    "conflicts_resolved": [
        {{
            "conflict": "description",
            "resolution": "how it was resolved",
            "chosen_source": 1
        }}
    ],
    "reasoning": "How you synthesized the information"
}}

Rules:
- Merge information from all sources
- Resolve conflicts by choosing higher-confidence claims
- Include inline citations [1], [2], etc. referring to source numbers
- Ensure factual consistency
- Preserve important details from all sources
- Keep answer concise but comprehensive
"""
    
    def _parse_json(self, llm_response: str) -> dict:
        """Parse JSON from LLM response"""
        try:
            response = llm_response.strip()
            
            # Handle markdown code blocks
            if response.startswith("```"):
                lines = response.split("\n")
                response = "\n".join(lines[1:-1]) if len(lines) > 2 else response
            
            return json.loads(response)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            raise
    
    def _build_citations(self, output) -> List[Dict[str, Any]]:
        """Build citations from single output"""
        return [
            {
                "source_id": output.source_document_id,
                "source_number": 1,
                "excerpt": citation,
                "confidence": output.confidence
            }
            for citation in output.citations
        ]
    
    def _merge_citations(self, outputs) -> List[Dict[str, Any]]:
        """Merge citations from all outputs"""
        all_citations = []
        
        for i, output in enumerate(outputs):
            source_num = i + 1
            
            for citation_text in output.citations:
                all_citations.append({
                    "source_id": output.source_document_id,
                    "source_number": source_num,
                    "excerpt": citation_text,
                    "confidence": output.confidence
                })
        
        return all_citations
    
    def _compute_final_confidence(self, outputs) -> float:
        """Compute final confidence as weighted average"""
        if not outputs:
            return 0.0
        
        total_weight = 0.0
        weighted_sum = 0.0
        
        for output in outputs:
            weight = output.composite_score
            weighted_sum += output.confidence * weight
            total_weight += weight
        
        if total_weight > 0:
            return weighted_sum / total_weight
        else:
            return sum(o.confidence for o in outputs) / len(outputs)
    
    def _fallback_synthesis(self, reduced_outputs: ReducedOutputs) -> FinalAnswer:
        """Fallback: return highest-confidence output"""
        logger.info("Using fallback synthesis")
        
        best_output = max(reduced_outputs.outputs, key=lambda x: x.composite_score)
        
        return FinalAnswer(
            answer=best_output.answer,
            citations=self._build_citations(best_output),
            confidence=best_output.confidence,
            sources_used=1
        )


# Import asyncio for async operations
import asyncio
