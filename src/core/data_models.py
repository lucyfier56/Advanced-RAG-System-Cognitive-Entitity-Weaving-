"""
Data models for the parallel RAG architecture
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum


@dataclass
class Entity:
    """Extracted entity from query"""
    name: str
    type: str
    confidence: float
    
    def __post_init__(self):
        """Validate confidence is in valid range"""
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0.0 and 1.0, got {self.confidence}")


@dataclass
class EntityExpansion:
    """Results from graph-based entity expansion"""
    resolved_entities: List[Dict[str, Any]] = field(default_factory=list)
    aliases: List[Dict[str, Any]] = field(default_factory=list)
    synonyms: List[Dict[str, Any]] = field(default_factory=list)
    related_entities: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class ExpandedQuery:
    """Query after entity extraction and cognitive expansion"""
    original: str
    expanded: str
    added_terms: List[str]
    entity_expansion: EntityExpansion
    reasoning: Optional[str] = None


@dataclass
class RankedDocument:
    """Single document with ranking information"""
    id: str
    title: str
    content: str
    rank: int
    score: float
    source: str  # "bm25" or "vector"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RankedList:
    """List of ranked documents"""
    documents: List[RankedDocument] = field(default_factory=list)
    
    def add(self, document: RankedDocument) -> None:
        """Add a document to the ranked list"""
        self.documents.append(document)
    
    def get_top_k(self, k: int) -> List[RankedDocument]:
        """Get top K documents"""
        return self.documents[:k]
    
    def __len__(self) -> int:
        return len(self.documents)
    
    def __iter__(self):
        return iter(self.documents)


@dataclass
class StructuredOutput:
    """Structured output from parallel LLM processing"""
    answer: str
    claims: List[str]
    citations: List[str]
    confidence: float
    source_document_id: str
    composite_score: float = 0.0
    
    def __post_init__(self):
        """Validate and clamp confidence"""
        if not isinstance(self.answer, str):
            raise ValueError(f"Answer must be a string, got {type(self.answer)}")
        if not isinstance(self.claims, list):
            raise ValueError(f"Claims must be a list, got {type(self.claims)}")
        if not isinstance(self.citations, list):
            raise ValueError(f"Citations must be a list, got {type(self.citations)}")
        if not isinstance(self.confidence, (int, float)):
            raise ValueError(f"Confidence must be a number, got {type(self.confidence)}")
        
        # Clamp confidence to valid range
        self.confidence = max(0.0, min(1.0, float(self.confidence)))


@dataclass
class Conflict:
    """Detected conflict between claims"""
    claim_a: str
    claim_b: str
    source_a: str
    source_b: str
    confidence_a: float
    confidence_b: float
    conflict_type: str = "semantic"  # "semantic" or "explicit"


@dataclass
class ReducedOutputs:
    """Outputs after reduction phase"""
    outputs: List[StructuredOutput]
    conflicts: List[Conflict]
    filtered_count: int
    original_count: int


@dataclass
class FinalAnswer:
    """Final synthesized answer"""
    answer: str
    citations: List[Dict[str, Any]]
    confidence: float
    conflicts_resolved: List[Dict[str, Any]] = field(default_factory=list)
    sources_used: int = 0
