"""
RRF Ranker: Reciprocal Rank Fusion for combining retrieval results
"""
import logging
from typing import Dict

from .data_models import RankedList, RankedDocument

logger = logging.getLogger(__name__)


class RRFRanker:
    """Combine BM25 and vector rankings using Reciprocal Rank Fusion"""
    
    def __init__(self, k: int = 60):
        """
        Initialize RRF ranker.
        
        Args:
            k: RRF constant (default 60)
        """
        self.k = k
    
    def fuse_rankings(
        self,
        bm25_list: RankedList,
        vector_list: RankedList
    ) -> RankedList:
        """
        Fuse two ranked lists using RRF.
        
        Formula: RRF_score(d) = Σ(1/(k + rank_i(d)))
        
        Args:
            bm25_list: BM25 ranked results
            vector_list: Vector ranked results
            
        Returns:
            Unified ranked list sorted by RRF score
        """
        # Handle empty lists
        if not bm25_list.documents and not vector_list.documents:
            logger.warning("Both ranked lists are empty")
            return RankedList()
        
        if not bm25_list.documents:
            logger.warning("BM25 list is empty, returning vector list")
            return vector_list
        
        if not vector_list.documents:
            logger.warning("Vector list is empty, returning BM25 list")
            return bm25_list
        
        # Build document score map
        doc_scores: Dict[str, dict] = {}
        
        # Process BM25 rankings
        for doc in bm25_list.documents:
            doc_id = doc.id
            rank = doc.rank
            rrf_contribution = 1.0 / (self.k + rank)
            
            doc_scores[doc_id] = {
                "document": doc,
                "rrf_score": rrf_contribution,
                "bm25_rank": rank,
                "vector_rank": None,
                "bm25_score": doc.score,
                "vector_score": None
            }
        
        # Process vector rankings
        for doc in vector_list.documents:
            doc_id = doc.id
            rank = doc.rank
            rrf_contribution = 1.0 / (self.k + rank)
            
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    "document": doc,
                    "rrf_score": rrf_contribution,
                    "bm25_rank": None,
                    "vector_rank": rank,
                    "bm25_score": None,
                    "vector_score": doc.score
                }
            else:
                # Document appears in both lists
                doc_scores[doc_id]["rrf_score"] += rrf_contribution
                doc_scores[doc_id]["vector_rank"] = rank
                doc_scores[doc_id]["vector_score"] = doc.score
        
        # Sort by RRF score descending
        sorted_docs = sorted(
            doc_scores.values(),
            key=lambda x: x["rrf_score"],
            reverse=True
        )
        
        # Build unified ranked list
        unified_list = RankedList()
        for i, doc_info in enumerate(sorted_docs):
            # Create new RankedDocument with RRF score
            ranked_doc = RankedDocument(
                id=doc_info["document"].id,
                title=doc_info["document"].title,
                content=doc_info["document"].content,
                rank=i + 1,
                score=doc_info["rrf_score"],
                source="rrf",
                metadata={
                    "bm25_rank": doc_info["bm25_rank"],
                    "vector_rank": doc_info["vector_rank"],
                    "bm25_score": doc_info["bm25_score"],
                    "vector_score": doc_info["vector_score"],
                    "original_metadata": doc_info["document"].metadata
                }
            )
            unified_list.add(ranked_doc)
        
        logger.info(f"Fused {len(bm25_list)} BM25 and {len(vector_list)} vector results "
                   f"into {len(unified_list)} unified results")
        
        return unified_list
