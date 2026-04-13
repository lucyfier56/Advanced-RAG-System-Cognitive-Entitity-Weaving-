"""Entity extraction for ingestion pipeline"""
import logging
import json
import re
from typing import List
from src.ingestion.models import Chunk, ExtractedEntity

logger = logging.getLogger(__name__)


class EntityNormalizer:
    """Normalize entity names"""
    
    def normalize(self, name: str) -> str:
        """Normalize entity name to canonical form"""
        # Convert to lowercase, strip whitespace, remove extra spaces
        normalized = name.lower().strip()
        normalized = re.sub(r'\s+', ' ', normalized)
        # Remove punctuation at start/end
        normalized = normalized.strip('.,;:!?')
        return normalized


class EntityExtractor:
    """Extract entities from text using LLM"""
    
    def __init__(self, llm_client):
        """
        Initialize entity extractor
        
        Args:
            llm_client: LLM client for entity extraction
        """
        self.llm = llm_client
        self.normalizer = EntityNormalizer()
    
    async def extract(self, chunk: Chunk) -> List[ExtractedEntity]:
        """Extract entities from chunk"""
        try:
            # Build NER prompt
            prompt = self._build_ner_prompt(chunk.text)
            
            # Call LLM (synchronous call)
            response = self.llm.generate(
                system_prompt="You are an expert at named entity recognition. Extract entities and return valid JSON only.",
                user_prompt=prompt
            )
            
            # Parse JSON response
            entities_data = self._parse_json(response)
            
            # Create entity objects
            entities = []
            for entity_dict in entities_data:
                try:
                    entity = ExtractedEntity(
                        name=entity_dict["name"],
                        type=entity_dict.get("type", "OTHER"),
                        confidence=float(entity_dict.get("confidence", 0.8)),
                        positions=self._find_positions(
                            entity_dict["name"], chunk.text
                        ),
                        aliases=entity_dict.get("aliases", []),
                        canonical_form=self.normalizer.normalize(
                            entity_dict["name"]
                        )
                    )
                    entities.append(entity)
                except Exception as e:
                    logger.warning(f"Error creating entity: {e}")
                    continue
            
            logger.debug(f"Extracted {len(entities)} entities from chunk {chunk.id}")
            return entities
            
        except Exception as e:
            logger.error(f"Error extracting entities from chunk {chunk.id}: {e}")
            # Return empty list on error (graceful degradation)
            return []
    
    def _build_ner_prompt(self, text: str) -> str:
        """Build NER prompt for LLM"""
        return f"""Extract named entities from the following text.

Text: {text}

Return JSON array with format:
[
    {{
        "name": "entity name",
        "type": "PERSON|ORGANIZATION|LOCATION|PRODUCT|CONCEPT|OTHER",
        "confidence": 0.0-1.0,
        "aliases": ["alias1", "alias2"]
    }}
]

Rules:
- Extract all meaningful entities
- Include common aliases/abbreviations
- Rate confidence honestly
- Return empty array if no entities
- Return ONLY valid JSON, no other text
"""
    
    def _parse_json(self, response: str) -> List[dict]:
        """Parse JSON response from LLM"""
        try:
            # Try to extract JSON from response
            # Look for array pattern
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                json_str = match.group(0)
                return json.loads(json_str)
            else:
                # Try parsing entire response
                return json.loads(response)
        except json.JSONDecodeError as e:
            logger.warning(f"Failed to parse JSON response: {e}")
            return []
    
    def _find_positions(self, entity_name: str, text: str) -> List[int]:
        """Find character positions of entity in text"""
        positions = []
        # Case-insensitive search
        pattern = re.escape(entity_name)
        for match in re.finditer(pattern, text, re.IGNORECASE):
            positions.append(match.start())
        return positions
