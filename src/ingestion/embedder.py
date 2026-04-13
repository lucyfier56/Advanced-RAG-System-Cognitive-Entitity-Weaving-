"""Embedding generation for ingestion pipeline"""
import logging
from typing import List
from sentence_transformers import SentenceTransformer
from src.ingestion.models import EnrichedChunk

logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Generate vector embeddings for chunks"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Initialize embedding generator
        
        Args:
            model_name: Name of the sentence transformer model
        """
        try:
            self.model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
        except Exception as e:
            logger.error(f"Error loading embedding model: {e}")
            raise
    
    def generate(self, chunk: EnrichedChunk) -> EnrichedChunk:
        """Generate embedding for chunk"""
        try:
            # Generate embedding
            embedding = self.model.encode(chunk.chunk.text)
            
            # Update chunk
            chunk.embedding = embedding.tolist()
            
            return chunk
            
        except Exception as e:
            logger.error(f"Error generating embedding for chunk {chunk.chunk.id}: {e}")
            raise
    
    def generate_batch(self, chunks: List[EnrichedChunk]) -> List[EnrichedChunk]:
        """Generate embeddings for multiple chunks (more efficient)"""
        try:
            # Extract texts
            texts = [chunk.chunk.text for chunk in chunks]
            
            # Generate embeddings in batch
            embeddings = self.model.encode(texts)
            
            # Update chunks
            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding = embedding.tolist()
            
            return chunks
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {e}")
            raise
