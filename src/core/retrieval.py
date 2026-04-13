"""
Adaptive Retrieval System with Query Routing and Graph Traversals
"""
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging
from sentence_transformers import CrossEncoder

from .knowledge_fabric import KnowledgeFabric

logger = logging.getLogger(__name__)


@dataclass
class RetrievalContext:
    """Context for retrieval operations"""
    query: str
    intent: str
    documents: List[Dict[str, Any]]
    entities: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class QueryRouter:
    """Routes queries to appropriate retrieval strategies"""
    
    def __init__(self, config):
        self.config = config
        # In a real implementation, this would be a trained classifier
        self.intent_keywords = {
            "lookup": ["what is", "who is", "when", "where", "define"],
            "graph_local": ["how does", "relationship", "connected", "related"],
            "graph_global": ["compare", "overview", "summarize", "holistic", "comprehensive"]
        }
    
    def classify_query(self, query: str) -> str:
        """Classify query intent"""
        query_lower = query.lower()
        
        # Simple keyword-based classification
        for intent, keywords in self.intent_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                return intent
        
        # Default to lookup for simple queries
        if len(query.split()) <= 5:
            return "lookup"
        
        # Default to graph_local for complex queries
        return "graph_local"
    
    def route_query(self, query: str) -> str:
        """Route query to appropriate retrieval strategy"""
        intent = self.classify_query(query)
        logger.info(f"Query '{query[:50]}...' routed to: {intent}")
        return intent


class HybridRetriever:
    """Hybrid retrieval combining multiple strategies"""
    
    def __init__(self, knowledge_fabric: KnowledgeFabric, config):
        self.knowledge_fabric = knowledge_fabric
        self.config = config
        self.reranker = CrossEncoder(config.llm.rerank_model)
    
    def retrieve_lookup(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Simple lookup retrieval"""
        return self.knowledge_fabric.hybrid_search(query, top_k=top_k)
    
    def retrieve_graph_local(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Local graph-enhanced retrieval"""
        # Start with base retrieval
        base_results = self.knowledge_fabric.hybrid_search(query, top_k=top_k // 2)
        
        # Extract entity IDs from results (simplified)
        entity_ids = [f"doc_{result['id']}" for result in base_results[:3]]
        
        # Expand with graph traversal
        expanded_results = self.knowledge_fabric.graph_enhanced_search(
            query, entity_ids, max_hops=2, top_k=top_k
        )
        
        return expanded_results
    
    def retrieve_graph_global(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """Global graph-based retrieval with community summaries"""
        # For now, use expanded local retrieval
        # In a full implementation, this would use community detection
        # and hierarchical summaries
        return self.retrieve_graph_local(query, top_k)
    
    def rerank_results(self, query: str, results: List[Dict[str, Any]], 
                      top_k: int) -> List[Dict[str, Any]]:
        """Re-rank results using cross-encoder"""
        if len(results) <= top_k:
            return results
        
        # Prepare query-document pairs
        pairs = [(query, result["content"][:512]) for result in results]
        
        # Get relevance scores
        scores = self.reranker.predict(pairs)
        
        # Sort by relevance score
        scored_results = list(zip(results, scores))
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        # Add rerank scores to results
        reranked = []
        for result, score in scored_results[:top_k]:
            result["rerank_score"] = float(score)
            reranked.append(result)
        
        return reranked


class AdaptiveRetriever:
    """Main adaptive retrieval system"""
    
    def __init__(self, knowledge_fabric: KnowledgeFabric, config):
        self.knowledge_fabric = knowledge_fabric
        self.config = config
        self.query_router = QueryRouter(config)
        self.hybrid_retriever = HybridRetriever(knowledge_fabric, config)
    
    def retrieve(self, query: str, top_k: Optional[int] = None, 
                query_type: Optional[str] = None) -> RetrievalContext:
        """Main retrieval method"""
        if top_k is None:
            top_k = self.config.retrieval.default_top_k
        
        # Route query if type not specified
        if query_type is None:
            intent = self.query_router.route_query(query)
        else:
            intent = query_type
        
        # Retrieve based on intent
        if intent == "lookup":
            documents = self.hybrid_retriever.retrieve_lookup(query, top_k * 2)
        elif intent == "graph_local":
            documents = self.hybrid_retriever.retrieve_graph_local(query, top_k * 2)
        elif intent == "graph_global":
            documents = self.hybrid_retriever.retrieve_graph_global(query, top_k * 2)
        else:
            # Fallback to lookup
            documents = self.hybrid_retriever.retrieve_lookup(query, top_k * 2)
        
        # Re-rank results
        if len(documents) > top_k:
            documents = self.hybrid_retriever.rerank_results(query, documents, top_k)
        
        # Extract entities (simplified)
        entities = []
        for doc in documents[:3]:
            entities.append({
                "id": f"doc_{doc['id']}",
                "name": doc["title"],
                "type": "Document"
            })
        
        return RetrievalContext(
            query=query,
            intent=intent,
            documents=documents,
            entities=entities,
            metadata={
                "total_retrieved": len(documents),
                "reranked": len(documents) > top_k
            }
        )
    
    def corrective_retrieve(self, query: str, failed_context: RetrievalContext,
                          top_k: Optional[int] = None) -> RetrievalContext:
        """Corrective retrieval when initial retrieval fails"""
        if top_k is None:
            top_k = self.config.retrieval.default_top_k
        
        # Expand query for better retrieval
        expanded_query = self._expand_query(query, failed_context)
        
        # Try different retrieval strategy
        original_intent = failed_context.intent
        if original_intent == "lookup":
            new_intent = "graph_local"
        elif original_intent == "graph_local":
            new_intent = "graph_global"
        else:
            new_intent = "lookup"
        
        logger.info(f"Corrective retrieval: {original_intent} -> {new_intent}")
        
        return self.retrieve(expanded_query, top_k, new_intent)
    
    def _expand_query(self, query: str, context: RetrievalContext) -> str:
        """Expand query for corrective retrieval"""
        # Simple query expansion
        if context.intent == "lookup":
            return f"{query} definition explanation details"
        elif "compare" in query.lower():
            return f"{query} differences similarities analysis"
        else:
            return f"{query} related information context background"


class BM25Retriever:
    """BM25 retrieval using Elasticsearch"""

    def __init__(self, knowledge_fabric: KnowledgeFabric):
        self.knowledge_fabric = knowledge_fabric

    async def retrieve(self, query: str, top_k: int) -> 'RankedList':
        """
        Execute BM25 search via Elasticsearch.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            RankedList with BM25 results
        """
        from .data_models import RankedList, RankedDocument

        try:
            results = self.knowledge_fabric.bm25_search(query, top_k=top_k)

            ranked_list = RankedList()
            for result in results:
                ranked_doc = RankedDocument(
                    id=result["id"],
                    title=result.get("title", ""),
                    content=result.get("content", ""),
                    rank=result["rank"],
                    score=result["score"],
                    source="bm25",
                    metadata=result.get("metadata", {})
                )
                ranked_list.add(ranked_doc)

            logger.info(f"BM25 retrieval: {len(ranked_list)} documents")
            return ranked_list

        except Exception as e:
            logger.error(f"BM25 retrieval failed: {e}")
            from .data_models import RankedList
            return RankedList()

class VectorRetriever:
    """Vector retrieval using Qdrant"""

    def __init__(self, knowledge_fabric: KnowledgeFabric):
        self.knowledge_fabric = knowledge_fabric

    async def retrieve(self, query: str, top_k: int) -> 'RankedList':
        """
        Execute vector search via Qdrant.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            RankedList with vector results
        """
        from .data_models import RankedList, RankedDocument

        try:
            results = self.knowledge_fabric.vector_search(query, top_k=top_k)

            ranked_list = RankedList()
            for result in results:
                ranked_doc = RankedDocument(
                    id=result["id"],
                    title=result.get("title", ""),
                    content=result.get("content", ""),
                    rank=result["rank"],
                    score=result["score"],
                    source="vector",
                    metadata=result.get("metadata", {})
                )
                ranked_list.add(ranked_doc)

            logger.info(f"Vector retrieval: {len(ranked_list)} documents")
            return ranked_list

        except Exception as e:
            logger.error(f"Vector retrieval failed: {e}")
            from .data_models import RankedList
            return RankedList()


class DualRetrievalLayer:
    """Coordinator for parallel BM25 and vector retrieval"""

    def __init__(self, knowledge_fabric: KnowledgeFabric):
        self.bm25_retriever = BM25Retriever(knowledge_fabric)
        self.vector_retriever = VectorRetriever(knowledge_fabric)

    async def retrieve(self, query: str, top_k: int) -> tuple:
        """
        Execute BM25 and vector retrieval in parallel.

        Args:
            query: Search query
            top_k: Number of results per retriever

        Returns:
            Tuple of (bm25_list, vector_list)
        """
        import asyncio

        # Execute both retrievals in parallel
        bm25_task = self.bm25_retriever.retrieve(query, top_k)
        vector_task = self.vector_retriever.retrieve(query, top_k)

        bm25_list, vector_list = await asyncio.gather(bm25_task, vector_task)

        logger.info(f"Dual retrieval: BM25={len(bm25_list)}, Vector={len(vector_list)}")
        return bm25_list, vector_list




