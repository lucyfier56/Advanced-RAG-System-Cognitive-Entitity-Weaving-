"""Error handling and validation for ingestion pipeline"""
import logging
from typing import List, Dict, Any
from dataclasses import dataclass, field
from src.ingestion.models import IngestionResult

logger = logging.getLogger(__name__)


@dataclass
class FailedDocument:
    """Record of a failed document"""
    document_id: str
    stage: str
    error: str
    retry_count: int = 0


class ErrorHandler:
    """Handle errors during ingestion"""
    
    def __init__(self, continue_on_error: bool = True, retry_failed: bool = True, max_retries: int = 3):
        self.continue_on_error = continue_on_error
        self.retry_failed = retry_failed
        self.max_retries = max_retries
        self.failed_documents: List[FailedDocument] = []
    
    def handle_error(self, document_id: str, stage: str, error: Exception) -> None:
        """Handle an error during ingestion"""
        error_msg = str(error)
        logger.error(f"Error in {stage} for document {document_id}: {error_msg}")
        
        # Record failure
        self.failed_documents.append(FailedDocument(
            document_id=document_id,
            stage=stage,
            error=error_msg
        ))
        
        # Re-raise if not continuing on error
        if not self.continue_on_error:
            raise error
    
    def should_retry(self, document_id: str) -> bool:
        """Check if document should be retried"""
        if not self.retry_failed:
            return False
        
        # Find document in failed list
        for doc in self.failed_documents:
            if doc.document_id == document_id:
                return doc.retry_count < self.max_retries
        
        return False
    
    def increment_retry(self, document_id: str) -> None:
        """Increment retry count for document"""
        for doc in self.failed_documents:
            if doc.document_id == document_id:
                doc.retry_count += 1
                break
    
    def get_failed_documents(self) -> List[FailedDocument]:
        """Get list of failed documents"""
        return self.failed_documents
    
    def clear_failures(self) -> None:
        """Clear failed documents list"""
        self.failed_documents.clear()


class IngestionValidator:
    """Validate ingestion results"""
    
    def __init__(self, qdrant_client, elasticsearch_client, neo4j_driver):
        self.qdrant = qdrant_client
        self.elastic = elasticsearch_client
        self.neo4j = neo4j_driver
    
    def validate_result(self, result: IngestionResult) -> Dict[str, Any]:
        """Validate ingestion result"""
        validation = {
            "document_id": result.document_id,
            "valid": True,
            "errors": []
        }
        
        if not result.success:
            validation["valid"] = False
            validation["errors"].extend(result.errors)
            return validation
        
        # Check chunk count consistency
        if result.chunks_created == 0:
            validation["valid"] = False
            validation["errors"].append("No chunks created")
        
        # Check entity extraction
        if result.entities_extracted == 0:
            logger.warning(f"No entities extracted for {result.document_id}")
        
        # Check graph construction
        if result.graph_nodes_created == 0:
            validation["valid"] = False
            validation["errors"].append("No graph nodes created")
        
        return validation
    
    def validate_store_consistency(self, document_id: str) -> Dict[str, Any]:
        """Validate data consistency across stores"""
        validation = {
            "document_id": document_id,
            "consistent": True,
            "errors": []
        }
        
        try:
            # Count chunks in Qdrant
            qdrant_count = self._count_qdrant_chunks(document_id)
            
            # Count chunks in Elasticsearch
            es_count = self._count_es_chunks(document_id)
            
            # Count chunks in Neo4j
            neo4j_count = self._count_neo4j_chunks(document_id)
            
            # Check consistency
            if qdrant_count != es_count or qdrant_count != neo4j_count:
                validation["consistent"] = False
                validation["errors"].append(
                    f"Chunk count mismatch: Qdrant={qdrant_count}, "
                    f"ES={es_count}, Neo4j={neo4j_count}"
                )
            
            validation["counts"] = {
                "qdrant": qdrant_count,
                "elasticsearch": es_count,
                "neo4j": neo4j_count
            }
            
        except Exception as e:
            validation["consistent"] = False
            validation["errors"].append(f"Validation error: {str(e)}")
        
        return validation
    
    def _count_qdrant_chunks(self, document_id: str) -> int:
        """Count chunks in Qdrant for document"""
        try:
            # This is a simplified version - actual implementation depends on Qdrant API
            result = self.qdrant.scroll(
                collection_name="advanced_rag",
                scroll_filter={
                    "must": [
                        {
                            "key": "document_id",
                            "match": {"value": document_id}
                        }
                    ]
                },
                limit=1000
            )
            return len(result[0]) if result else 0
        except Exception as e:
            logger.error(f"Error counting Qdrant chunks: {e}")
            return 0
    
    def _count_es_chunks(self, document_id: str) -> int:
        """Count chunks in Elasticsearch for document"""
        try:
            result = self.elastic.count(
                index="documents",
                body={
                    "query": {
                        "term": {"document_id": document_id}
                    }
                }
            )
            return result.get("count", 0)
        except Exception as e:
            logger.error(f"Error counting ES chunks: {e}")
            return 0
    
    def _count_neo4j_chunks(self, document_id: str) -> int:
        """Count chunks in Neo4j for document"""
        try:
            with self.neo4j.session() as session:
                result = session.run(
                    """
                    MATCH (d:Document {id: $doc_id})<-[:BELONGS_TO]-(c:Chunk)
                    RETURN count(c) as count
                    """,
                    doc_id=document_id
                )
                record = result.single()
                return record["count"] if record else 0
        except Exception as e:
            logger.error(f"Error counting Neo4j chunks: {e}")
            return 0
