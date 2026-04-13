"""
Self-Reflection and Corrective Loops for Quality Improvement
"""
from typing import Dict, Any, Optional
from dataclasses import dataclass
import logging

from .retrieval import AdaptiveRetriever, RetrievalContext
from .generation import VerifiableGenerator, GenerationResult

logger = logging.getLogger(__name__)


@dataclass
class ReflectionResult:
    """Result of self-reflection process"""
    should_retry: bool
    suggested_action: str
    reasoning: str
    new_query: Optional[str] = None


class SelfReflector:
    """Self-reflection system for quality assessment and improvement"""
    
    def __init__(self, config):
        self.config = config
        self.quality_thresholds = {
            "groundedness": config.quality.groundedness_threshold,
            "completeness": config.quality.completeness_threshold,
            "citation": config.quality.citation_threshold
        }
    
    def reflect_on_quality(self, query: str, result: GenerationResult, 
                          context: RetrievalContext) -> ReflectionResult:
        """Reflect on the quality of generated answer"""
        
        quality = result.quality_report
        issues = []
        
        # Check groundedness
        if quality.groundedness_score < self.quality_thresholds["groundedness"]:
            issues.append(f"Low groundedness: {quality.groundedness_score:.2f}")
        
        # Check completeness
        if quality.completeness_score < self.quality_thresholds["completeness"]:
            issues.append(f"Low completeness: {quality.completeness_score:.2f}")
        
        # Check citation coverage
        if quality.citation_coverage < self.quality_thresholds["citation"]:
            issues.append(f"Poor citation coverage: {quality.citation_coverage:.2f}")
        
        # Check attribution
        if not quality.has_attribution:
            issues.append("Missing proper attribution")
        
        if not issues:
            return ReflectionResult(
                should_retry=False,
                suggested_action="accept",
                reasoning="Answer meets all quality thresholds"
            )
        
        # Determine corrective action
        if quality.evidence_count < 3:
            action = "expand_retrieval"
            reasoning = f"Insufficient evidence ({quality.evidence_count} documents). Need more sources."
            new_query = self._expand_query_for_more_evidence(query)
        elif quality.groundedness_score < 0.5:
            action = "improve_grounding"
            reasoning = "Answer not well grounded in sources. Need better evidence alignment."
            new_query = self._refine_query_for_grounding(query, context)
        elif quality.completeness_score < 0.5:
            action = "expand_coverage"
            reasoning = "Answer incomplete. Need broader information coverage."
            new_query = self._expand_query_for_completeness(query)
        else:
            action = "improve_attribution"
            reasoning = "Need better citation practices."
            new_query = None
        
        return ReflectionResult(
            should_retry=True,
            suggested_action=action,
            reasoning=f"{reasoning} Issues: {', '.join(issues)}",
            new_query=new_query
        )
    
    def _expand_query_for_more_evidence(self, query: str) -> str:
        """Expand query to find more evidence"""
        return f"{query} detailed explanation examples evidence"
    
    def _refine_query_for_grounding(self, query: str, context: RetrievalContext) -> str:
        """Refine query for better grounding"""
        # Use entity information to refine query
        if context.entities:
            entity_names = [e["name"] for e in context.entities[:3]]
            return f"{query} {' '.join(entity_names)} specific details"
        return f"{query} specific facts details"
    
    def _expand_query_for_completeness(self, query: str) -> str:
        """Expand query for better completeness"""
        return f"{query} comprehensive overview complete information all aspects"


class CorrectiveRetriever:
    """Handles corrective retrieval when initial attempts fail"""
    
    def __init__(self, adaptive_retriever: AdaptiveRetriever, config):
        self.retriever = adaptive_retriever
        self.config = config
    
    def corrective_retrieve(self, reflection: ReflectionResult, 
                          original_context: RetrievalContext) -> RetrievalContext:
        """Perform corrective retrieval based on reflection"""
        
        if reflection.new_query:
            query = reflection.new_query
        else:
            query = original_context.query
        
        logger.info(f"Corrective retrieval: {reflection.suggested_action}")
        
        if reflection.suggested_action == "expand_retrieval":
            # Retrieve more documents
            return self.retriever.retrieve(
                query, 
                top_k=self.config.retrieval.default_top_k * 2
            )
        
        elif reflection.suggested_action == "improve_grounding":
            # Try different retrieval strategy
            return self.retriever.corrective_retrieve(query, original_context)
        
        elif reflection.suggested_action == "expand_coverage":
            # Use global graph retrieval for broader coverage
            return self.retriever.retrieve(
                query, 
                query_type="graph_global",
                top_k=self.config.retrieval.default_top_k
            )
        
        else:
            # Default: try corrective retrieval
            return self.retriever.corrective_retrieve(query, original_context)


class SelfCorrectingLoop:
    """Main self-correcting loop that iteratively improves answers"""
    
    def __init__(self, adaptive_retriever: AdaptiveRetriever, 
                 verifiable_generator: VerifiableGenerator, config):
        self.retriever = adaptive_retriever
        self.generator = verifiable_generator
        self.config = config
        self.reflector = SelfReflector(config)
        self.corrective_retriever = CorrectiveRetriever(adaptive_retriever, config)
    
    def self_correct(self, query: str, initial_context: RetrievalContext,
                    initial_result: GenerationResult,
                    groundedness_threshold: float,
                    completeness_threshold: float,
                    citation_threshold: float,
                    max_iterations: int) -> GenerationResult:
        """
        Self-correcting loop that iteratively improves the answer
        """
        
        current_result = initial_result
        current_context = initial_context
        
        for iteration in range(max_iterations):
            # Reflect on current quality
            reflection = self.reflector.reflect_on_quality(
                query, current_result, current_context
            )
            
            if not reflection.should_retry:
                logger.info(f"Quality acceptable after {iteration} iterations")
                break
            
            logger.info(f"Iteration {iteration + 1}: {reflection.reasoning}")
            
            try:
                # Perform corrective retrieval
                new_context = self.corrective_retriever.corrective_retrieve(
                    reflection, current_context
                )
                
                # Generate new answer
                new_result = self.generator.generate_with_verification(
                    query, new_context,
                    groundedness_threshold,
                    completeness_threshold,
                    citation_threshold
                )
                
                # Update correction count
                new_result.quality_report.correction_iterations = iteration + 1
                
                # Check if we improved
                if self._is_better_result(new_result, current_result):
                    current_result = new_result
                    current_context = new_context
                    logger.info(f"Improved quality in iteration {iteration + 1}")
                else:
                    logger.info(f"No improvement in iteration {iteration + 1}, keeping previous result")
                
            except Exception as e:
                logger.error(f"Error in correction iteration {iteration + 1}: {e}")
                break
        
        # Update final correction count
        current_result.quality_report.correction_iterations = min(iteration + 1, max_iterations)
        
        return current_result
    
    def _is_better_result(self, new_result: GenerationResult, 
                         current_result: GenerationResult) -> bool:
        """Check if new result is better than current result"""
        new_quality = new_result.quality_report
        current_quality = current_result.quality_report
        
        # Calculate overall quality scores
        new_score = (
            new_quality.groundedness_score * 0.4 +
            new_quality.completeness_score * 0.3 +
            new_quality.citation_coverage * 0.3
        )
        
        current_score = (
            current_quality.groundedness_score * 0.4 +
            current_quality.completeness_score * 0.3 +
            current_quality.citation_coverage * 0.3
        )
        
        return new_score > current_score