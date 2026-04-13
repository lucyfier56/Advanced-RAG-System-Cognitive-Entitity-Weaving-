"""
Reduction Engine: Combine, deduplicate, and filter parallel LLM outputs
"""
import logging
from typing import List
from sentence_transformers import SentenceTransformer

from .data_models import StructuredOutput, Conflict, ReducedOutputs

logger = logging.getLogger(__name__)


class ReductionEngine:
    """Combine parallel outputs, detect conflicts, deduplicate, and filter by confidence"""
    
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.similarity_model = SentenceTransformer(embedding_model)
    
    def reduce_outputs(
        self,
        outputs: List[StructuredOutput],
        confidence_threshold: float = 0.5
    ) -> ReducedOutputs:
        """
        Reduce parallel outputs through conflict detection and filtering.
        
        Args:
            outputs: List of structured outputs from parallel LLM
            confidence_threshold: Minimum confidence to retain
            
        Returns:
            ReducedOutputs with filtered outputs and conflict annotations
        """
        original_count = len(outputs)
        
        if not outputs:
            logger.warning("No outputs to reduce")
            return ReducedOutputs(
                outputs=[],
                conflicts=[],
                filtered_count=0,
                original_count=0
            )
        
        # Step 1: Filter by confidence
        filtered = [o for o in outputs if o.confidence >= confidence_threshold]
        filtered_count = original_count - len(filtered)
        
        logger.info(f"Filtered {filtered_count} outputs below confidence threshold {confidence_threshold}")
        
        if not filtered:
            logger.warning("All outputs filtered by confidence threshold")
            return ReducedOutputs(
                outputs=[],
                conflicts=[],
                filtered_count=filtered_count,
                original_count=original_count
            )
        
        # Step 2: Detect conflicts
        try:
            conflicts = self._detect_conflicts(filtered)
            logger.info(f"Detected {len(conflicts)} conflicts")
        except Exception as e:
            logger.warning(f"Conflict detection failed: {e}")
            conflicts = []
        
        # Step 3: Deduplicate claims
        deduplicated = self._deduplicate_claims(filtered)
        
        # Step 4: Rank by confidence and citation strength
        ranked = self._rank_outputs(deduplicated)
        
        return ReducedOutputs(
            outputs=ranked,
            conflicts=conflicts,
            filtered_count=filtered_count,
            original_count=original_count
        )
    
    def _detect_conflicts(self, outputs: List[StructuredOutput]) -> List[Conflict]:
        """Detect conflicting claims across outputs"""
        conflicts = []
        
        # Compare all pairs of outputs
        for i, output_a in enumerate(outputs):
            for j in range(i + 1, len(outputs)):
                output_b = outputs[j]
                
                # Compare claims between outputs
                for claim_a in output_a.claims:
                    for claim_b in output_b.claims:
                        if self._are_conflicting(claim_a, claim_b):
                            conflicts.append(Conflict(
                                claim_a=claim_a,
                                claim_b=claim_b,
                                source_a=output_a.source_document_id,
                                source_b=output_b.source_document_id,
                                confidence_a=output_a.confidence,
                                confidence_b=output_b.confidence
                            ))
        
        return conflicts
    
    def _are_conflicting(self, claim_a: str, claim_b: str) -> bool:
        """Check if two claims are conflicting"""
        try:
            # Compute semantic similarity
            embeddings = self.similarity_model.encode([claim_a, claim_b])
            similarity = float(embeddings[0] @ embeddings[1])
            
            # High similarity but different sentiment = potential conflict
            if similarity > 0.8:
                # Simple negation detection
                if self._contains_negation(claim_a, claim_b):
                    return True
            
            return False
            
        except Exception as e:
            logger.debug(f"Conflict check failed: {e}")
            return False
    
    def _contains_negation(self, claim_a: str, claim_b: str) -> bool:
        """Check for explicit negation patterns"""
        negation_words = {"not", "no", "never", "neither", "nor", "none", "nobody", "nothing"}
        
        words_a = set(claim_a.lower().split())
        words_b = set(claim_b.lower().split())
        
        # One has negation, other doesn't
        has_neg_a = bool(words_a & negation_words)
        has_neg_b = bool(words_b & negation_words)
        
        return has_neg_a != has_neg_b
    
    def _deduplicate_claims(self, outputs: List[StructuredOutput]) -> List[StructuredOutput]:
        """Deduplicate claims within outputs"""
        seen_claims = {}
        
        for output in outputs:
            unique_claims = []
            
            for claim in output.claims:
                claim_key = self._normalize_claim(claim)
                
                if claim_key not in seen_claims:
                    seen_claims[claim_key] = claim
                    unique_claims.append(claim)
                else:
                    logger.debug(f"Duplicate claim: {claim[:50]}...")
            
            output.claims = unique_claims
        
        return outputs
    
    def _normalize_claim(self, claim: str) -> str:
        """Normalize claim for deduplication"""
        return claim.lower().strip()
    
    def _rank_outputs(self, outputs: List[StructuredOutput]) -> List[StructuredOutput]:
        """Rank outputs by composite score"""
        for output in outputs:
            # Compute citation strength
            citation_strength = len(output.citations) / max(len(output.claims), 1)
            
            # Compute composite score
            output.composite_score = (
                output.confidence * 0.7 +
                citation_strength * 0.3
            )
        
        # Sort by composite score descending
        ranked = sorted(outputs, key=lambda x: x.composite_score, reverse=True)
        
        return ranked
