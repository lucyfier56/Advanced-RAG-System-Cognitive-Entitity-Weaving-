"""
Entity Extractor: LLM-based Named Entity Recognition
"""
import json
import logging
from typing import List

from .data_models import Entity
from .generation import LLMClient

logger = logging.getLogger(__name__)


class EntityExtractor:
    """Extract named entities from user queries using LLM-based NER"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
    
    async def extract_entities(self, query: str) -> List[Entity]:
        """
        Extract entities from query using LLM.
        
        Args:
            query: User query string
            
        Returns:
            List of Entity objects with name, type, and confidence
        """
        if not query or not query.strip():
            logger.warning("Empty query provided to entity extractor")
            return []
        
        try:
            prompt = self._build_ner_prompt(query)
            llm_response = self.llm.generate(
                system_prompt="You are an expert at named entity recognition.",
                user_prompt=prompt
            )
            
            entities = self._parse_entity_json(llm_response)
            logger.info(f"Extracted {len(entities)} entities from query")
            return entities
            
        except Exception as e:
            logger.error(f"Entity extraction failed: {e}")
            return []
    
    def _build_ner_prompt(self, query: str) -> str:
        """Build NER prompt for LLM"""
        return f"""Extract named entities from the following query.

Query: {query}

Return a JSON array of entities with this format:
[
    {{
        "name": "entity name",
        "type": "PERSON|ORGANIZATION|LOCATION|PRODUCT|CONCEPT|OTHER",
        "confidence": 0.0-1.0
    }}
]

Rules:
- Only extract meaningful entities relevant to the query
- Assign appropriate entity types
- Rate confidence honestly based on context clarity
- Return empty array [] if no entities found
"""
    
    def _parse_entity_json(self, llm_response: str) -> List[Entity]:
        """Parse LLM JSON response into Entity objects"""
        try:
            # Try to extract JSON from response
            response = llm_response.strip()
            
            # Handle markdown code blocks
            if response.startswith("```"):
                lines = response.split("\n")
                response = "\n".join(lines[1:-1]) if len(lines) > 2 else response
            
            entities_data = json.loads(response)
            
            if not isinstance(entities_data, list):
                logger.error(f"Expected list, got {type(entities_data)}")
                return []
            
            entities = []
            for entity_dict in entities_data:
                try:
                    entity = Entity(
                        name=entity_dict["name"],
                        type=entity_dict["type"],
                        confidence=float(entity_dict["confidence"])
                    )
                    entities.append(entity)
                except (KeyError, ValueError) as e:
                    logger.warning(f"Skipping invalid entity: {e}")
                    continue
            
            return entities
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse entity JSON: {e}")
            return []
