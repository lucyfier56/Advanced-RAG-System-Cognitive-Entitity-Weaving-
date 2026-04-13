"""Semantic chunking for ingestion pipeline"""
import logging
import re
from typing import List
from src.ingestion.models import ParsedDocument, Chunk

logger = logging.getLogger(__name__)


class SemanticChunker:
    """Semantic document chunker with overlap"""
    
    def __init__(self, chunk_size: int = 400, overlap: int = 50):
        """
        Initialize chunker
        
        Args:
            chunk_size: Target chunk size in tokens
            overlap: Overlap size in tokens
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, doc: ParsedDocument) -> List[Chunk]:
        """Split document into semantic chunks with overlap"""
        try:
            # Split into sentences
            sentences = self._split_sentences(doc.content)
            
            chunks = []
            current_chunk_sentences = []
            current_tokens = 0
            position = 0
            char_offset = 0
            
            for sentence in sentences:
                tokens = self._count_tokens(sentence)
                
                if current_tokens + tokens > self.chunk_size and current_chunk_sentences:
                    # Create chunk
                    chunk = self._create_chunk(
                        doc.id,
                        current_chunk_sentences,
                        position,
                        char_offset
                    )
                    chunks.append(chunk)
                    
                    # Calculate overlap
                    overlap_sentences = self._get_overlap_sentences(
                        current_chunk_sentences
                    )
                    overlap_tokens = sum(
                        self._count_tokens(s) for s in overlap_sentences
                    )
                    
                    # Update char offset
                    if overlap_sentences:
                        non_overlap_text = ' '.join(
                            current_chunk_sentences[:-len(overlap_sentences)]
                        )
                        char_offset += len(non_overlap_text) + 1
                    else:
                        char_offset += len(' '.join(current_chunk_sentences)) + 1
                    
                    # Start new chunk with overlap
                    current_chunk_sentences = overlap_sentences + [sentence]
                    current_tokens = overlap_tokens + tokens
                    position += 1
                else:
                    current_chunk_sentences.append(sentence)
                    current_tokens += tokens
            
            # Add final chunk
            if current_chunk_sentences:
                chunk = self._create_chunk(
                    doc.id,
                    current_chunk_sentences,
                    position,
                    char_offset
                )
                chunks.append(chunk)
            
            logger.info(f"Created {len(chunks)} chunks for document {doc.id}")
            return chunks
            
        except Exception as e:
            logger.error(f"Error chunking document {doc.id}: {e}")
            raise
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting on period, exclamation, question mark
        # followed by space and capital letter
        pattern = r'(?<=[.!?])\s+(?=[A-Z])'
        sentences = re.split(pattern, text)
        
        # Filter empty sentences
        return [s.strip() for s in sentences if s.strip()]
    
    def _count_tokens(self, text: str) -> int:
        """Estimate token count (simple word-based approximation)"""
        # Simple approximation: split on whitespace
        return len(text.split())
    
    def _get_overlap_sentences(self, sentences: List[str]) -> List[str]:
        """Get sentences for overlap"""
        overlap_sentences = []
        overlap_tokens = 0
        
        # Take sentences from the end until we reach overlap size
        for sentence in reversed(sentences):
            tokens = self._count_tokens(sentence)
            if overlap_tokens + tokens <= self.overlap:
                overlap_sentences.insert(0, sentence)
                overlap_tokens += tokens
            else:
                break
        
        return overlap_sentences
    
    def _create_chunk(
        self,
        document_id: str,
        sentences: List[str],
        position: int,
        start_char: int
    ) -> Chunk:
        """Create chunk from sentences"""
        text = ' '.join(sentences)
        token_count = sum(self._count_tokens(s) for s in sentences)
        
        return Chunk(
            id=f"{document_id}_chunk_{position}",
            document_id=document_id,
            text=text,
            position=position,
            start_char=start_char,
            end_char=start_char + len(text),
            token_count=token_count,
            overlap_prev=0,  # Will be set by orchestrator if needed
            overlap_next=0,
            section_title=None
        )
