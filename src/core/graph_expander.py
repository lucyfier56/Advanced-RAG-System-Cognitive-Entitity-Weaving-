"""
Graph Expander: Neo4j traversal for entity expansion
"""
import logging
from typing import List

from .data_models import Entity, EntityExpansion
from .knowledge_fabric import KnowledgeGraph

logger = logging.getLogger(__name__)


class GraphExpander:
    """Traverse Neo4j knowledge graph to find entity aliases, synonyms, and related entities"""
    
    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.knowledge_graph = knowledge_graph
    
    async def expand_entities(self, entities: List[Entity], max_hops: int = 2) -> EntityExpansion:
        """
        Expand entities through graph traversal.
        
        Args:
            entities: List of extracted entities
            max_hops: Maximum graph traversal depth
            
        Returns:
            EntityExpansion with aliases, synonyms, and related entities
        """
        expansion = EntityExpansion()
        
        if not entities:
            logger.info("No entities to expand")
            return expansion
        
        try:
            for entity in entities:
                self._expand_single_entity(entity, expansion, max_hops)
            
            logger.info(f"Expanded {len(entities)} entities: "
                       f"{len(expansion.resolved_entities)} resolved, "
                       f"{len(expansion.aliases)} aliases, "
                       f"{len(expansion.synonyms)} synonyms, "
                       f"{len(expansion.related_entities)} related")
            
            return expansion
            
        except Exception as e:
            logger.error(f"Graph expansion failed: {e}")
            return expansion
    
    def _expand_single_entity(self, entity: Entity, expansion: EntityExpansion, max_hops: int) -> None:
        """Expand a single entity through graph traversal"""
        try:
            # Lookup entity in graph
            graph_nodes = self._find_entity_in_graph(entity.name)
            
            if not graph_nodes:
                logger.debug(f"Entity '{entity.name}' not found in graph")
                return
            
            # Get primary node
            primary_node = graph_nodes[0]
            expansion.resolved_entities.append(primary_node)
            
            # Traverse for aliases (1 hop)
            aliases = self._traverse_graph(primary_node["id"], "ALIAS_OF", 1)
            expansion.aliases.extend(aliases)
            
            # Traverse for synonyms (1 hop)
            synonyms = self._traverse_graph(primary_node["id"], "SYNONYM_OF", 1)
            expansion.synonyms.extend(synonyms)
            
            # Traverse for related entities (up to max_hops)
            related = self._traverse_graph(primary_node["id"], "RELATED_TO", max_hops)
            expansion.related_entities.extend(related)
            
        except Exception as e:
            logger.warning(f"Failed to expand entity '{entity.name}': {e}")
    
    def _find_entity_in_graph(self, entity_name: str) -> List[dict]:
        """Find entity nodes in Neo4j by name"""
        try:
            with self.knowledge_graph.driver.session() as session:
                result = session.run(
                    """
                    MATCH (e:Entity)
                    WHERE toLower(e.name) = toLower($name)
                    RETURN e.id as id, e.name as name, e.type as type, e as properties
                    LIMIT 5
                    """,
                    name=entity_name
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
        except Exception as e:
            logger.error(f"Graph query failed for entity '{entity_name}': {e}")
            return []
    
    def _traverse_graph(self, entity_id: str, relation_type: str, max_hops: int) -> List[dict]:
        """Traverse graph from entity with specific relation type"""
        try:
            with self.knowledge_graph.driver.session() as session:
                result = session.run(
                    f"""
                    MATCH (start:Entity {{id: $entity_id}})
                    MATCH path = (start)-[r:RELATED*1..{max_hops}]-(related:Entity)
                    WHERE ALL(rel IN relationships(path) WHERE rel.type = $relation_type)
                    AND length(path) <= $max_hops
                    RETURN DISTINCT related.id as id, related.name as name, 
                           related.type as type, related as properties
                    LIMIT 20
                    """,
                    entity_id=entity_id,
                    relation_type=relation_type,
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
        except Exception as e:
            logger.error(f"Graph traversal failed for {relation_type}: {e}")
            return []
