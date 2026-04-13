"""Knowledge graph construction for ingestion pipeline"""
import logging
from typing import List, Tuple, Dict
from src.ingestion.models import (
    EnrichedChunk, ParsedDocument, GraphNode, GraphRelationship
)

logger = logging.getLogger(__name__)


class GraphBuilder:
    """Build knowledge graph from enriched chunks"""
    
    def build(
        self,
        chunks: List[EnrichedChunk],
        document: ParsedDocument
    ) -> Tuple[List[GraphNode], List[GraphRelationship]]:
        """Build graph nodes and relationships"""
        try:
            nodes = []
            relationships = []
            
            # Create Document node
            doc_node = GraphNode(
                id=document.id,
                type="Document",
                properties={
                    "title": document.title,
                    "metadata": document.metadata
                }
            )
            nodes.append(doc_node)
            
            # Track entities for deduplication
            entity_map = {}
            
            for chunk in chunks:
                # Create Chunk node
                chunk_node = GraphNode(
                    id=chunk.chunk.id,
                    type="Chunk",
                    properties={
                        "text": chunk.chunk.text,
                        "position": chunk.chunk.position,
                        "importance": chunk.importance_score,
                        "keywords": chunk.keywords
                    }
                )
                nodes.append(chunk_node)
                
                # BELONGS_TO relationship
                relationships.append(GraphRelationship(
                    type="BELONGS_TO",
                    source_id=chunk.chunk.id,
                    target_id=document.id,
                    properties={}
                ))
                
                # Process entities
                for entity in chunk.entities:
                    # Get or create Entity node
                    if entity.canonical_form not in entity_map:
                        entity_node = GraphNode(
                            id=entity.canonical_form,
                            type="Entity",
                            properties={
                                "name": entity.name,
                                "type": entity.type,
                                "aliases": entity.aliases,
                                "confidence": entity.confidence
                            }
                        )
                        nodes.append(entity_node)
                        entity_map[entity.canonical_form] = entity_node
                        
                        # Create SAME_AS relationships for aliases
                        for alias in entity.aliases:
                            alias_id = f"alias_{alias.lower().replace(' ', '_')}"
                            alias_node = GraphNode(
                                id=alias_id,
                                type="Alias",
                                properties={"name": alias}
                            )
                            nodes.append(alias_node)
                            
                            relationships.append(GraphRelationship(
                                type="SAME_AS",
                                source_id=alias_id,
                                target_id=entity.canonical_form,
                                properties={}
                            ))
                    
                    # MENTIONS relationship
                    relationships.append(GraphRelationship(
                        type="MENTIONS",
                        source_id=chunk.chunk.id,
                        target_id=entity.canonical_form,
                        properties={
                            "positions": entity.positions,
                            "frequency": len(entity.positions)
                        }
                    ))
                
                # Detect entity co-occurrence
                for i, entity1 in enumerate(chunk.entities):
                    for entity2 in chunk.entities[i+1:]:
                        relationships.append(GraphRelationship(
                            type="CO_OCCURS",
                            source_id=entity1.canonical_form,
                            target_id=entity2.canonical_form,
                            properties={
                                "chunk_id": chunk.chunk.id,
                                "strength": 1.0
                            }
                        ))
            
            logger.info(
                f"Built graph: {len(nodes)} nodes, {len(relationships)} relationships"
            )
            return nodes, relationships
            
        except Exception as e:
            logger.error(f"Error building graph: {e}")
            raise
