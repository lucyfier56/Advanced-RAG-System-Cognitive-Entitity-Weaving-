"""Data models for ingestion pipeline"""
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional


@dataclass
class RawDocument:
    """Raw document before processing"""
    id: str
    title: str
    content: str
    source_path: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    format: str = "txt"  # "txt", "pdf", "html"
    
    def __post_init__(self):
        if not self.id:
            raise ValueError("Document ID cannot be empty")
        if not self.content:
            raise ValueError("Document content cannot be empty")


@dataclass
class Section:
    """Document section"""
    title: str
    content: str
    level: int
    position: int


@dataclass
class DocumentStructure:
    """Document structure information"""
    sections: List[Section] = field(default_factory=list)
    headings: List[str] = field(default_factory=list)
    has_toc: bool = False


@dataclass
class ParsedDocument:
    """Document after parsing"""
    id: str
    title: str
    content: str
    structure: DocumentStructure
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """Semantic chunk"""
    id: str
    document_id: str
    text: str
    position: int
    start_char: int
    end_char: int
    token_count: int
    overlap_prev: int = 0
    overlap_next: int = 0
    section_title: Optional[str] = None
    
    def __post_init__(self):
        if not self.text:
            raise ValueError("Chunk text cannot be empty")
        if self.token_count <= 0:
            raise ValueError("Token count must be positive")


@dataclass
class ExtractedEntity:
    """Entity extracted from text"""
    name: str
    type: str  # PERSON, ORGANIZATION, LOCATION, PRODUCT, CONCEPT, OTHER
    confidence: float
    positions: List[int] = field(default_factory=list)
    aliases: List[str] = field(default_factory=list)
    canonical_form: str = ""
    
    def __post_init__(self):
        if not self.name:
            raise ValueError("Entity name cannot be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Confidence must be between 0.0 and 1.0")
        if not self.canonical_form:
            self.canonical_form = self.name.lower().strip()


@dataclass
class EnrichedChunk:
    """Chunk with all enrichments"""
    chunk: Chunk
    entities: List[ExtractedEntity] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    embedding: List[float] = field(default_factory=list)
    importance_score: float = 0.0
    entity_density: float = 0.0
    chunk_type: str = "body"  # "introduction", "body", "conclusion"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not 0.0 <= self.importance_score <= 1.0:
            raise ValueError("Importance score must be between 0.0 and 1.0")


@dataclass
class GraphNode:
    """Node for knowledge graph"""
    id: str
    type: str  # "Entity", "Document", "Chunk", "Concept"
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.id:
            raise ValueError("Node ID cannot be empty")
        if self.type not in ["Entity", "Document", "Chunk", "Concept", "Alias"]:
            raise ValueError(f"Invalid node type: {self.type}")


@dataclass
class GraphRelationship:
    """Relationship for knowledge graph"""
    type: str  # "MENTIONS", "RELATED_TO", "SAME_AS", "BELONGS_TO", "CO_OCCURS"
    source_id: str
    target_id: str
    properties: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.source_id or not self.target_id:
            raise ValueError("Source and target IDs cannot be empty")


@dataclass
class IngestionResult:
    """Result of ingestion process"""
    document_id: str
    chunks_created: int = 0
    entities_extracted: int = 0
    graph_nodes_created: int = 0
    graph_relationships_created: int = 0
    processing_time_seconds: float = 0.0
    errors: List[str] = field(default_factory=list)
    success: bool = True


@dataclass
class IngestionMetrics:
    """Metrics for ingestion process"""
    documents_processed: int = 0
    documents_failed: int = 0
    chunks_created: int = 0
    entities_extracted: int = 0
    graph_nodes_created: int = 0
    graph_relationships_created: int = 0
    total_processing_time: float = 0.0
    avg_processing_time: float = 0.0
    
    def update(self, result: IngestionResult):
        """Update metrics with result"""
        if result.success:
            self.documents_processed += 1
        else:
            self.documents_failed += 1
        
        self.chunks_created += result.chunks_created
        self.entities_extracted += result.entities_extracted
        self.graph_nodes_created += result.graph_nodes_created
        self.graph_relationships_created += result.graph_relationships_created
        self.total_processing_time += result.processing_time_seconds
        
        if self.documents_processed > 0:
            self.avg_processing_time = (
                self.total_processing_time / self.documents_processed
            )


# Store-specific models

@dataclass
class QdrantPayload:
    """Payload for Qdrant"""
    chunk_id: str
    document_id: str
    text: str
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    importance_score: float = 0.0
    entity_density: float = 0.0
    section_title: Optional[str] = None
    position: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ElasticsearchDocument:
    """Document for Elasticsearch"""
    chunk_id: str
    document_id: str
    text: str
    entities: List[str] = field(default_factory=list)
    keywords: List[str] = field(default_factory=list)
    importance_score: float = 0.0
    section_title: Optional[str] = None
    position: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Neo4jNode:
    """Node for Neo4j"""
    labels: List[str] = field(default_factory=list)
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Neo4jRelationship:
    """Relationship for Neo4j"""
    type: str
    start_node: str
    end_node: str
    properties: Dict[str, Any] = field(default_factory=dict)
