"""Store writers for ingestion pipeline"""
import logging
from typing import List
from qdrant_client.models import PointStruct, VectorParams, Distance
from src.ingestion.models import (
    EnrichedChunk, GraphNode, GraphRelationship, IngestionResult
)

logger = logging.getLogger(__name__)


class QdrantWriter:
    """Write chunks to Qdrant vector store"""
    
    def __init__(self, client, collection_name: str = "advanced_rag"):
        self.client = client
        self.collection_name = collection_name
    
    def _ensure_collection(self, vector_size: int):
        """Create collection if it doesn't exist"""
        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            logger.info(f"Created Qdrant collection '{self.collection_name}'")

    async def write_chunks(self, chunks: List[EnrichedChunk]):
        """Write enriched chunks to Qdrant"""
        try:
            if not chunks:
                return
            self._ensure_collection(len(chunks[0].embedding))
            points = []
            for chunk in chunks:
                payload = {
                    "chunk_id": chunk.chunk.id,
                    "document_id": chunk.chunk.document_id,
                    "text": chunk.chunk.text,
                    "entities": [e.name for e in chunk.entities],
                    "keywords": chunk.keywords,
                    "importance_score": chunk.importance_score,
                    "entity_density": chunk.entity_density,
                    "section_title": chunk.chunk.section_title,
                    "position": chunk.chunk.position
                }
                
                point = PointStruct(
                    id=abs(hash(chunk.chunk.id)) % (10 ** 10),
                    vector=chunk.embedding,
                    payload=payload
                )
                points.append(point)
            
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            logger.info(f"Wrote {len(points)} chunks to Qdrant")
            
        except Exception as e:
            logger.error(f"Error writing to Qdrant: {e}")
            raise


class ElasticsearchWriter:
    """Write chunks to Elasticsearch"""
    
    def __init__(self, client, index_name: str = "documents"):
        self.client = client
        self.index_name = index_name
    
    async def write_chunks(self, chunks: List[EnrichedChunk]):
        """Write enriched chunks to Elasticsearch"""
        try:
            bulk_data = []
            for chunk in chunks:
                doc = {
                    "chunk_id": chunk.chunk.id,
                    "document_id": chunk.chunk.document_id,
                    "text": chunk.chunk.text,
                    "entities": [e.name for e in chunk.entities],
                    "keywords": chunk.keywords,
                    "importance_score": chunk.importance_score,
                    "section_title": chunk.chunk.section_title,
                    "position": chunk.chunk.position
                }
                
                bulk_data.append({
                    "index": {
                        "_index": self.index_name,
                        "_id": chunk.chunk.id
                    }
                })
                bulk_data.append(doc)
            
            if bulk_data:
                self.client.bulk(body=bulk_data)
                logger.info(f"Wrote {len(chunks)} chunks to Elasticsearch")
            
        except Exception as e:
            logger.error(f"Error writing to Elasticsearch: {e}")
            raise


class Neo4jWriter:
    """Write graph to Neo4j"""
    
    def __init__(self, driver):
        self.driver = driver
    
    def _flatten_properties(self, properties: dict) -> dict:
        """Flatten nested properties for Neo4j (only primitives and arrays)"""
        flattened = {}
        for key, value in properties.items():
            if isinstance(value, (str, int, float, bool)):
                flattened[key] = value
            elif isinstance(value, list):
                # Only include lists of primitives
                if all(isinstance(v, (str, int, float, bool)) for v in value):
                    flattened[key] = value
                else:
                    # Convert complex items to strings
                    flattened[key] = [str(v) for v in value]
            elif isinstance(value, dict):
                # Skip nested dicts or convert to string
                flattened[f"{key}_json"] = str(value)
            elif value is None:
                # Skip None values
                continue
            else:
                # Convert other types to string
                flattened[key] = str(value)
        return flattened
    
    async def write_graph(
        self,
        nodes: List[GraphNode],
        relationships: List[GraphRelationship]
    ):
        """Write nodes and relationships to Neo4j"""
        try:
            with self.driver.session() as session:
                # Create nodes
                for node in nodes:
                    flat_props = self._flatten_properties(node.properties)
                    session.run(
                        f"""
                        MERGE (n:{node.type} {{id: $id}})
                        SET n += $properties
                        """,
                        id=node.id,
                        properties=flat_props
                    )
                
                # Create relationships
                for rel in relationships:
                    flat_props = self._flatten_properties(rel.properties)
                    session.run(
                        f"""
                        MATCH (a {{id: $source_id}})
                        MATCH (b {{id: $target_id}})
                        MERGE (a)-[r:{rel.type}]->(b)
                        SET r += $properties
                        """,
                        source_id=rel.source_id,
                        target_id=rel.target_id,
                        properties=flat_props
                    )
                
                logger.info(
                    f"Wrote {len(nodes)} nodes and {len(relationships)} "
                    f"relationships to Neo4j"
                )
            
        except Exception as e:
            logger.error(f"Error writing to Neo4j: {e}")
            raise


class MultiStoreWriter:
    """Coordinate writes to all stores"""
    
    def __init__(
        self,
        qdrant_client,
        elasticsearch_client,
        neo4j_driver
    ):
        self.qdrant = QdrantWriter(qdrant_client)
        self.elastic = ElasticsearchWriter(elasticsearch_client)
        self.neo4j = Neo4jWriter(neo4j_driver)
    
    async def write(
        self,
        chunks: List[EnrichedChunk],
        nodes: List[GraphNode],
        relationships: List[GraphRelationship]
    ) -> IngestionResult:
        """Write to all stores"""
        errors = []
        
        # Write to Qdrant
        try:
            await self.qdrant.write_chunks(chunks)
        except Exception as e:
            errors.append(f"Qdrant write failed: {e}")
        
        # Write to Elasticsearch
        try:
            await self.elastic.write_chunks(chunks)
        except Exception as e:
            errors.append(f"Elasticsearch write failed: {e}")
        
        # Write to Neo4j
        try:
            await self.neo4j.write_graph(nodes, relationships)
        except Exception as e:
            errors.append(f"Neo4j write failed: {e}")
        
        return IngestionResult(
            document_id=chunks[0].chunk.document_id if chunks else "",
            chunks_created=len(chunks),
            entities_extracted=sum(len(c.entities) for c in chunks),
            graph_nodes_created=len(nodes),
            graph_relationships_created=len(relationships),
            processing_time_seconds=0.0,  # Set by orchestrator
            errors=errors,
            success=len(errors) == 0
        )
