"""
Advanced RAG System Configuration
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMConfig:
    """LLM configuration"""

    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    max_tokens: int = int(os.getenv("MAX_TOKENS", "2048"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.0"))

    # Embedding model
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_dim: int = int(os.getenv("EMBEDDING_DIM", "384"))

    # Cross-encoder for re-ranking
    rerank_model: str = os.getenv(
        "RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
    )


@dataclass
class DatabaseConfig:
    """Database configuration"""

    # Vector Database (Qdrant)
    qdrant_url: str = os.getenv("QDRANT_URL", "http://localhost:6333")
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "advanced_rag")

    # Search Engine (Elasticsearch)
    elasticsearch_url: str = os.getenv("ELASTICSEARCH_URL", "http://localhost:9200")
    elasticsearch_index: str = os.getenv("ELASTICSEARCH_INDEX", "documents")

    # Knowledge Graph (Neo4j)
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "password")


@dataclass
class QualityConfig:
    """Quality thresholds and evaluation settings"""

    # Core quality thresholds
    groundedness_threshold: float = float(os.getenv("GROUNDEDNESS_THRESHOLD", "0.85"))
    completeness_threshold: float = float(os.getenv("COMPLETENESS_THRESHOLD", "0.75"))
    citation_threshold: float = float(os.getenv("CITATION_THRESHOLD", "0.95"))
    factual_accuracy_threshold: float = float(
        os.getenv("FACTUAL_ACCURACY_THRESHOLD", "0.85")
    )

    # Self-correction settings
    max_correction_iterations: int = int(os.getenv("MAX_CORRECTION_ITERATIONS", "3"))
    enable_self_correction: bool = (
        os.getenv("ENABLE_SELF_CORRECTION", "true").lower() == "true"
    )

    # Attribution requirements
    require_per_sentence_citation: bool = (
        os.getenv("REQUIRE_PER_SENTENCE_CITATION", "true").lower() == "true"
    )
    block_unsupported_claims: bool = (
        os.getenv("BLOCK_UNSUPPORTED_CLAIMS", "true").lower() == "true"
    )


@dataclass
class RetrievalConfig:
    """Retrieval system configuration"""

    # Search parameters
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "12"))
    dense_top_k: int = int(os.getenv("DENSE_TOP_K", "20"))
    sparse_top_k: int = int(os.getenv("SPARSE_TOP_K", "20"))
    rerank_top_k: int = int(os.getenv("RERANK_TOP_K", "12"))

    # Graph traversal
    max_graph_hops: int = int(os.getenv("MAX_GRAPH_HOPS", "3"))
    graph_expansion_factor: float = float(os.getenv("GRAPH_EXPANSION_FACTOR", "1.5"))

    # Query routing
    enable_query_routing: bool = (
        os.getenv("ENABLE_QUERY_ROUTING", "true").lower() == "true"
    )
    routing_confidence_threshold: float = float(
        os.getenv("ROUTING_CONFIDENCE_THRESHOLD", "0.7")
    )


@dataclass
class PerformanceConfig:
    """Performance and caching configuration"""

    # Context limits
    max_context_length: int = int(os.getenv("MAX_CONTEXT_LENGTH", "8192"))
    max_tokens_per_document: int = int(os.getenv("MAX_TOKENS_PER_DOCUMENT", "1024"))

    # Caching
    enable_semantic_cache: bool = (
        os.getenv("ENABLE_SEMANTIC_CACHE", "true").lower() == "true"
    )
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    cache_similarity_threshold: float = float(
        os.getenv("CACHE_SIMILARITY_THRESHOLD", "0.95")
    )

    # Rate limiting
    requests_per_minute: int = int(os.getenv("REQUESTS_PER_MINUTE", "60"))
    burst_limit: int = int(os.getenv("BURST_LIMIT", "10"))


@dataclass
class SecurityConfig:
    """Security and safety configuration"""

    # Input validation
    max_query_length: int = int(os.getenv("MAX_QUERY_LENGTH", "1000"))
    enable_prompt_injection_detection: bool = (
        os.getenv("ENABLE_PROMPT_INJECTION_DETECTION", "true").lower() == "true"
    )

    # Output filtering
    enable_pii_redaction: bool = (
        os.getenv("ENABLE_PII_REDACTION", "true").lower() == "true"
    )
    enable_content_filtering: bool = (
        os.getenv("ENABLE_CONTENT_FILTERING", "true").lower() == "true"
    )

    # Access control
    require_api_key: bool = os.getenv("REQUIRE_API_KEY", "false").lower() == "true"
    api_key_header: str = os.getenv("API_KEY_HEADER", "X-API-Key")

    # Audit logging
    enable_audit_logging: bool = (
        os.getenv("ENABLE_AUDIT_LOGGING", "true").lower() == "true"
    )
    audit_log_level: str = os.getenv("AUDIT_LOG_LEVEL", "INFO")


@dataclass
class ObservabilityConfig:
    """Observability and monitoring configuration"""

    # Tracing
    enable_tracing: bool = os.getenv("ENABLE_TRACING", "true").lower() == "true"
    jaeger_endpoint: str = os.getenv(
        "JAEGER_ENDPOINT", "http://localhost:14268/api/traces"
    )

    # Metrics
    enable_metrics: bool = os.getenv("ENABLE_METRICS", "true").lower() == "true"
    prometheus_port: int = int(os.getenv("PROMETHEUS_PORT", "8001"))

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_format: str = os.getenv("LOG_FORMAT", "json")

    # Health checks
    health_check_interval: int = int(os.getenv("HEALTH_CHECK_INTERVAL", "30"))


@dataclass
class ParallelPipelineConfig:
    """Parallel pipeline configuration"""

    # Feature flag
    use_parallel_pipeline: bool = (
        os.getenv("USE_PARALLEL_PIPELINE", "false").lower() == "true"
    )

    # Query understanding
    graph_traversal_max_hops: int = int(os.getenv("GRAPH_TRAVERSAL_MAX_HOPS", "2"))

    # Retrieval
    parallel_llm_top_k: int = int(os.getenv("PARALLEL_LLM_TOP_K", "5"))

    # RRF ranking
    rrf_k_parameter: int = int(os.getenv("RRF_K_PARAMETER", "60"))

    # Parallel LLM processing
    parallel_llm_max_concurrency: int = int(
        os.getenv("PARALLEL_LLM_MAX_CONCURRENCY", "5")
    )
    parallel_llm_timeout_seconds: float = float(
        os.getenv("PARALLEL_LLM_TIMEOUT_SECONDS", "30.0")
    )

    # Reduction
    reduction_confidence_threshold: float = float(
        os.getenv("REDUCTION_CONFIDENCE_THRESHOLD", "0.5")
    )


@dataclass
class IngestionConfig:
    """Ingestion pipeline configuration"""

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "400"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # Entity extraction
    entity_extraction_enabled: bool = (
        os.getenv("ENTITY_EXTRACTION_ENABLED", "true").lower() == "true"
    )
    entity_confidence_threshold: float = float(
        os.getenv("ENTITY_CONFIDENCE_THRESHOLD", "0.5")
    )

    # Graph construction
    graph_enabled: bool = os.getenv("GRAPH_ENABLED", "true").lower() == "true"
    max_aliases_per_entity: int = int(os.getenv("MAX_ALIASES_PER_ENTITY", "5"))

    # Metadata enrichment
    extract_keywords: bool = os.getenv("EXTRACT_KEYWORDS", "true").lower() == "true"
    keyword_count: int = int(os.getenv("KEYWORD_COUNT", "10"))
    compute_importance: bool = (
        os.getenv("COMPUTE_IMPORTANCE", "true").lower() == "true"
    )

    # Embedding
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_batch_size: int = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))

    # Performance
    batch_size: int = int(os.getenv("INGESTION_BATCH_SIZE", "10"))
    max_concurrent_documents: int = int(os.getenv("MAX_CONCURRENT_DOCUMENTS", "5"))

    # Error handling
    continue_on_error: bool = (
        os.getenv("CONTINUE_ON_ERROR", "true").lower() == "true"
    )
    retry_failed: bool = os.getenv("RETRY_FAILED", "true").lower() == "true"
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))





@dataclass
class AdvancedRAGConfig:
    """Main configuration class"""

    llm: LLMConfig = field(default_factory=LLMConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    parallel_pipeline: ParallelPipelineConfig = field(default_factory=ParallelPipelineConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)

    def validate(self) -> None:
        """Validate configuration"""
        if not self.llm.groq_api_key:
            raise ValueError("GROQ_API_KEY is required")

        if (
            self.quality.groundedness_threshold < 0
            or self.quality.groundedness_threshold > 1
        ):
            raise ValueError("Groundedness threshold must be between 0 and 1")

        if (
            self.quality.completeness_threshold < 0
            or self.quality.completeness_threshold > 1
        ):
            raise ValueError("Completeness threshold must be between 0 and 1")

        if self.retrieval.default_top_k <= 0:
            raise ValueError("Top-k must be positive")

        if self.performance.max_context_length <= 0:
            raise ValueError("Max context length must be positive")

        # Validate parallel pipeline config
        if self.parallel_pipeline.parallel_llm_top_k <= 0:
            raise ValueError("Parallel LLM top-k must be positive")

        if self.parallel_pipeline.rrf_k_parameter <= 0:
            raise ValueError("RRF k parameter must be positive")

        if not 0.0 <= self.parallel_pipeline.reduction_confidence_threshold <= 1.0:
            raise ValueError("Reduction confidence threshold must be between 0 and 1")

        if self.parallel_pipeline.graph_traversal_max_hops <= 0:
            raise ValueError("Graph traversal max hops must be positive")

        if self.parallel_pipeline.parallel_llm_max_concurrency <= 0:
            raise ValueError("Parallel LLM max concurrency must be positive")

        if self.parallel_pipeline.parallel_llm_timeout_seconds <= 0:
            raise ValueError("Parallel LLM timeout must be positive")


# Global configuration instance
config = AdvancedRAGConfig()


def get_config() -> AdvancedRAGConfig:
    """Get the global configuration instance"""
    return config


def update_config(**kwargs) -> None:
    """Update configuration values"""
    global config
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
        else:
            raise ValueError(f"Unknown configuration key: {key}")


def load_config_from_file(file_path: str) -> None:
    """Load configuration from YAML file"""
    import yaml

    with open(file_path, "r") as f:
        config_dict = yaml.safe_load(f)

    # Update configuration with loaded values
    for section, values in config_dict.items():
        if hasattr(config, section):
            section_config = getattr(config, section)
            for key, value in values.items():
                if hasattr(section_config, key):
                    setattr(section_config, key, value)
