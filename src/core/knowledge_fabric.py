"""
Knowledge Fabric: Dual storage with vector indices and knowledge graph
"""
import hashlib
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from elasticsearch import Elasticsearch
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """Document representation"""
    id: str
    title: str
    content: str
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


@dataclass
class Entity:
    """Entity representation"""
    id: str
    name: str
    type: str
    properties: Dict[str, Any]


@dataclass
class Relationship:
    """Relationship representation"""
    source_id: str
    target_id: str
    relation_type: str
    properties: Dict[str, Any]


class VectorStore:
    """Vector storage using Qdrant"""
    
    def __init__(self, url: str, collection_name: str, embedding_model: str, dimension: int):
        self.client = QdrantClient(url=url)
        self.collection = collection_name
        self.model = SentenceTransformer(embedding_model)
        self.dimension = dimension
        self._ensure_collection()
    
    def _ensure_collection(self):
        """Ensure collection exists"""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection not in collections:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE)
            )
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts"""
        return self.model.encode(texts, normalize_embeddings=True).tolist()
    
    def upsert_documents(self, documents: List[Document]) -> None:
        """Insert or update documents"""
        points = []
        for doc in documents:
            if doc.embedding is None:
                doc.embedding = self.embed_texts([doc.content])[0]
            
            # Convert to hashable ID
            doc_id = abs(hash(doc.id)) % (10 ** 10)
            
            points.append(PointStruct(
                id=doc_id,
                vector=doc.embedding,
                payload={
                    "doc_id": doc.id,
                    "title": doc.title,
                    "content": doc.content,
                    "metadata": doc.metadata
                }
            ))
        
        self.client.upsert(collection_name=self.collection, points=points)
        logger.info(f"Upserted {len(documents)} documents to vector store")
    
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        query_vector = self.embed_texts([query])[0]
        
        results = self.client.search(
            collection_name=self.collection,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True
        )
        
        return [
            {
                "id": result.payload.get("doc_id", str(result.id)),
                "score": float(result.score),
                "title": result.payload.get("title", ""),
                "content": result.payload.get("content", ""),
                "metadata": result.payload.get("metadata", {})
            }
            for result in results
        ]


class LexicalStore:
    """Lexical search using Elasticsearch"""
    
    def __init__(self, url: str, index_name: str):
        self.client = Elasticsearch(url)
        self.index = index_name
        self._ensure_index()
    
    def _ensure_index(self):
        """Ensure index exists"""
        if not self.client.indices.exists(index=self.index):
            self.client.indices.create(
                index=self.index,
                settings={
                    "analysis": {
                        "analyzer": {
                            "default": {
                                "type": "standard"
                            }
                        }
                    }
                },
                mappings={
                    "properties": {
                        "title": {"type": "text"},
                        "content": {"type": "text"},
                        "metadata": {"type": "object"}
                    }
                }
            )
    
    def upsert_documents(self, documents: List[Document]) -> None:
        """Insert or update documents"""
        for doc in documents:
            self.client.index(
                index=self.index,
                id=doc.id,
                document={
                    "title": doc.title,
                    "content": doc.content,
                    "metadata": doc.metadata
                }
            )
        
        self.client.indices.refresh(index=self.index)
        logger.info(f"Upserted {len(documents)} documents to lexical store")
    
    def search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search documents using BM25"""
        response = self.client.search(
            index=self.index,
            query={
                "multi_match": {
                    "query": query,
                    "fields": ["title^2", "content"],
                    "type": "best_fields"
                }
            },
            size=top_k
        )
        
        return [
            {
                "id": hit["_id"],
                "score": float(hit["_score"]),
                "title": hit["_source"].get("title", ""),
                "content": hit["_source"].get("content", ""),
                "metadata": hit["_source"].get("metadata", {})
            }
            for hit in response["hits"]["hits"]
        ]


class KnowledgeGraph:
    """Knowledge graph using Neo4j"""
    
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self._ensure_constraints()
    
    def _ensure_constraints(self):
        """Create necessary constraints and indexes"""
        with self.driver.session() as session:
            constraints = [
                "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE",
                "CREATE INDEX entity_name IF NOT EXISTS FOR (e:Entity) ON (e.name)",
                "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)"
            ]
            
            for constraint in constraints:
                try:
                    session.run(constraint)
                except Exception as e:
                    logger.debug(f"Constraint already exists: {e}")
    
    def upsert_entities(self, entities: List[Entity]) -> None:
        """Insert or update entities"""
        with self.driver.session() as session:
            for entity in entities:
                session.run(
                    """
                    MERGE (e:Entity {id: $id})
                    SET e.name = $name, e.type = $type, e += $properties
                    """,
                    id=entity.id,
                    name=entity.name,
                    type=entity.type,
                    properties=entity.properties
                )
        
        logger.info(f"Upserted {len(entities)} entities to knowledge graph")
    
    def upsert_relationships(self, relationships: List[Relationship]) -> None:
        """Insert or update relationships"""
        with self.driver.session() as session:
            for rel in relationships:
                session.run(
                    """
                    MATCH (a:Entity {id: $source_id})
                    MATCH (b:Entity {id: $target_id})
                    MERGE (a)-[r:RELATED {type: $relation_type}]->(b)
                    SET r += $properties
                    """,
                    source_id=rel.source_id,
                    target_id=rel.target_id,
                    relation_type=rel.relation_type,
                    properties=rel.properties
                )
        
        logger.info(f"Upserted {len(relationships)} relationships to knowledge graph")
    
    def find_related_entities(self, entity_id: str, max_hops: int = 2) -> List[Dict[str, Any]]:
        """Find entities related to the given entity"""
        with self.driver.session() as session:
            result = session.run(
                """
                MATCH (start:Entity {id: $entity_id})
                MATCH path = (start)-[*1..2]-(related:Entity)
                WHERE length(path) <= $max_hops
                RETURN DISTINCT related.id as id, related.name as name, 
                       related.type as type, related as properties
                LIMIT 50
                """,
                entity_id=entity_id,
                max_hops=max_hops
            )
            
            return [
                {
                    "id": record["id"],
                    "name": record["name"],
                    "type": record["type"],
                    "properties": dict(record["properties"])
                }
                for record in result
            ]
    
    def close(self):
        """Close the database connection"""
        self.driver.close()


class KnowledgeFabric:
    """Main knowledge fabric combining vector, lexical, and graph stores"""
    
    def __init__(self, config):
        self.vector_store = VectorStore(
            url=config.database.qdrant_url,
            collection_name=config.database.qdrant_collection,
            embedding_model=config.llm.embedding_model,
            dimension=config.llm.embedding_dim
        )
        
        self.lexical_store = LexicalStore(
            url=config.database.elasticsearch_url,
            index_name=config.database.elasticsearch_index
        )
        
        self.knowledge_graph = KnowledgeGraph(
            uri=config.database.neo4j_uri,
            user=config.database.neo4j_user,
            password=config.database.neo4j_password
        )
    
    def ingest_documents(self, documents: List[Document]) -> None:
        """Ingest documents into all stores"""
        # Store in vector and lexical stores
        self.vector_store.upsert_documents(documents)
        self.lexical_store.upsert_documents(documents)
        
        # Extract entities and relationships for knowledge graph
        # This would typically use NER and relation extraction
        # For now, we'll create placeholder entities
        entities = []
        for doc in documents:
            entity = Entity(
                id=f"doc_{doc.id}",
                name=doc.title,
                type="Document",
                properties={"content_length": len(doc.content)}
            )
            entities.append(entity)
        
        self.knowledge_graph.upsert_entities(entities)
    
    def hybrid_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Perform hybrid search across vector and lexical stores.

        DEPRECATED: Use bm25_search() and vector_search() separately for the new parallel architecture.
        This method is maintained for backward compatibility.
        """
        logger.warning("hybrid_search() is deprecated. Use bm25_search() and vector_search() separately.")

        # Get results from both stores
        vector_results = self.vector_store.search(query, top_k=top_k * 2)
        lexical_results = self.lexical_store.search(query, top_k=top_k * 2)

        # Simple fusion: combine and deduplicate
        seen_ids = set()
        combined_results = []

        # Add vector results first (semantic similarity)
        for result in vector_results:
            if result["id"] not in seen_ids:
                result["source"] = "vector"
                combined_results.append(result)
                seen_ids.add(result["id"])

        # Add lexical results
        for result in lexical_results:
            if result["id"] not in seen_ids:
                result["source"] = "lexical"
                combined_results.append(result)
                seen_ids.add(result["id"])

        return combined_results[:top_k]
    def bm25_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Execute BM25 search via Elasticsearch.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of documents with BM25 scores and rank positions
        """
        results = self.lexical_store.search(query, top_k=top_k)

        # Add rank positions and source
        for i, result in enumerate(results):
            result["rank"] = i + 1
            result["source"] = "bm25"

        return results

    def vector_search(self, query: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """
        Execute vector search via Qdrant.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of documents with cosine similarity scores and rank positions
        """
        results = self.vector_store.search(query, top_k=top_k)

        # Add rank positions and source
        for i, result in enumerate(results):
            result["rank"] = i + 1
            result["source"] = "vector"

        return results

    
    def graph_enhanced_search(self, query: str, entity_ids: List[str], 
                            max_hops: int = 2, top_k: int = 10) -> List[Dict[str, Any]]:
        """Search enhanced with knowledge graph traversal"""
        # Start with hybrid search
        base_results = self.hybrid_search(query, top_k=top_k // 2)
        
        # Expand with graph traversal
        related_entities = []
        for entity_id in entity_ids:
            related = self.knowledge_graph.find_related_entities(entity_id, max_hops)
            related_entities.extend(related)
        
        # TODO: Convert related entities back to documents and search
        # For now, return base results
        return base_results
    
    def close(self):
        """Close all connections"""
        self.knowledge_graph.close()