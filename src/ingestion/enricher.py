"""Metadata enrichment for ingestion pipeline"""
import logging
from typing import List
from collections import Counter
import re
from src.ingestion.models import Chunk, ExtractedEntity, EnrichedChunk

logger = logging.getLogger(__name__)


class KeywordExtractor:
    """Extract keywords from text"""
    
    def extract(self, text: str, top_k: int = 10) -> List[str]:
        """Extract top K keywords using simple frequency-based approach"""
        # Remove punctuation and convert to lowercase
        words = re.findall(r'\b[a-z]{3,}\b', text.lower())
        
        # Filter stopwords (simple list)
        stopwords = {
            'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all',
            'can', 'her', 'was', 'one', 'our', 'out', 'day', 'get',
            'has', 'him', 'his', 'how', 'man', 'new', 'now', 'old',
            'see', 'two', 'way', 'who', 'boy', 'did', 'its', 'let',
            'put', 'say', 'she', 'too', 'use', 'this', 'that', 'with',
            'from', 'have', 'they', 'will', 'what', 'been', 'more',
            'when', 'your', 'than', 'into', 'very', 'some', 'time'
        }
        
        filtered_words = [w for w in words if w not in stopwords]
        
        # Count frequencies
        word_counts = Counter(filtered_words)
        
        # Return top K
        return [word for word, _ in word_counts.most_common(top_k)]


class ImportanceScorer:
    """Compute chunk importance score"""
    
    def score(
        self,
        chunk: Chunk,
        entities: List[ExtractedEntity],
        keywords: List[str]
    ) -> float:
        """Compute chunk importance (0.0-1.0)"""
        # Position score (earlier chunks more important)
        position_score = 1.0 / (1.0 + chunk.position * 0.1)
        
        # Entity score
        entity_score = min(1.0, len(entities) / 5.0)
        
        # Keyword score
        keyword_score = min(1.0, len(keywords) / 10.0)
        
        # Weighted combination
        importance = (
            position_score * 0.3 +
            entity_score * 0.4 +
            keyword_score * 0.3
        )
        
        return importance


class MetadataEnricher:
    """Enrich chunks with metadata"""
    
    def __init__(self):
        self.keyword_extractor = KeywordExtractor()
        self.importance_scorer = ImportanceScorer()
    
    def enrich(
        self,
        chunk: Chunk,
        entities: List[ExtractedEntity]
    ) -> EnrichedChunk:
        """Enrich chunk with metadata"""
        try:
            # Extract keywords
            keywords = self.keyword_extractor.extract(chunk.text, top_k=10)
            
            # Compute importance score
            importance = self.importance_scorer.score(
                chunk=chunk,
                entities=entities,
                keywords=keywords
            )
            
            # Compute entity density
            entity_density = len(entities) / (chunk.token_count / 100) if chunk.token_count > 0 else 0.0
            
            # Identify chunk type
            chunk_type = self._identify_chunk_type(chunk)
            
            return EnrichedChunk(
                chunk=chunk,
                entities=entities,
                keywords=keywords,
                embedding=[],  # Added in next stage
                importance_score=importance,
                entity_density=entity_density,
                chunk_type=chunk_type,
                metadata={}
            )
            
        except Exception as e:
            logger.error(f"Error enriching chunk {chunk.id}: {e}")
            raise
    
    def _identify_chunk_type(self, chunk: Chunk) -> str:
        """Identify chunk type based on position and content"""
        # Simple heuristic: first chunk is introduction, last is conclusion
        if chunk.position == 0:
            return "introduction"
        # For now, everything else is body
        return "body"
