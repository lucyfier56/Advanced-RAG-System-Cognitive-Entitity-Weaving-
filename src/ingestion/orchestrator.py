"""Ingestion orchestrator for Advanced RAG System"""
import logging
import time
import asyncio
from typing import List
from src.ingestion.models import RawDocument, IngestionResult, IngestionMetrics
from src.ingestion.parser import DocumentParser
from src.ingestion.chunker import SemanticChunker
from src.ingestion.entity_extractor import EntityExtractor
from src.ingestion.graph_builder import GraphBuilder
from src.ingestion.enricher import MetadataEnricher
from src.ingestion.embedder import EmbeddingGenerator
from src.ingestion.writers import MultiStoreWriter

logger = logging.getLogger(__name__)


class IngestionOrchestrator:
    """Orchestrate the ingestion pipeline"""
    
    def __init__(
        self,
        llm_client,
        qdrant_client,
        elasticsearch_client,
        neo4j_driver,
        config
    ):
        """Initialize orchestrator with all components"""
        self.parser = DocumentParser()
        self.chunker = SemanticChunker(
            chunk_size=config.get('chunk_size', 400),
            overlap=config.get('chunk_overlap', 50)
        )
        self.entity_extractor = EntityExtractor(llm_client)
        self.graph_builder = GraphBuilder()
        self.enricher = MetadataEnricher()
        self.embedder = EmbeddingGenerator(
            config.get('embedding_model', 'sentence-transformers/all-MiniLM-L6-v2')
        )
        self.writer = MultiStoreWriter(
            qdrant_client,
            elasticsearch_client,
            neo4j_driver
        )
        self.metrics = IngestionMetrics()
    
    async def ingest_document(self, raw_doc: RawDocument) -> IngestionResult:
        """Ingest single document through pipeline"""
        start_time = time.time()
        
        try:
            # Stage 1: Parse
            logger.info(f"[Stage 1/7] Parsing document {raw_doc.id}")
            parsed_doc = self.parser.parse(raw_doc)
            
            # Stage 2: Chunk
            logger.info(f"[Stage 2/7] Chunking document {raw_doc.id}")
            chunks = self.chunker.chunk(parsed_doc)
            logger.info(f"Created {len(chunks)} chunks")
            
            # Stage 3: Extract entities & Stage 5: Enrich & Stage 6: Embed
            logger.info(f"[Stage 3-6/7] Processing chunks")
            enriched_chunks = []
            for i, chunk in enumerate(chunks):
                # Extract entities
                entities = await self.entity_extractor.extract(chunk)
                
                # Enrich
                enriched = self.enricher.enrich(chunk, entities)
                
                # Generate embedding
                enriched = self.embedder.generate(enriched)
                
                enriched_chunks.append(enriched)
                
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(chunks)} chunks")
            
            # Stage 4: Build graph
            logger.info(f"[Stage 4/7] Building knowledge graph")
            nodes, relationships = self.graph_builder.build(
                enriched_chunks, parsed_doc
            )
            logger.info(
                f"Created {len(nodes)} nodes, {len(relationships)} relationships"
            )
            
            # Stage 7: Write to stores
            logger.info(f"[Stage 7/7] Writing to stores")
            result = await self.writer.write(
                enriched_chunks, nodes, relationships
            )
            
            # Set processing time
            result.processing_time_seconds = time.time() - start_time
            
            # Update metrics
            self.metrics.update(result)
            
            logger.info(
                f"✅ Ingestion complete: {result.chunks_created} chunks, "
                f"{result.entities_extracted} entities in "
                f"{result.processing_time_seconds:.2f}s"
            )
            
            return result
            
        except Exception as e:
            logger.error(f"❌ Ingestion failed for {raw_doc.id}: {e}")
            result = IngestionResult(
                document_id=raw_doc.id,
                chunks_created=0,
                entities_extracted=0,
                graph_nodes_created=0,
                graph_relationships_created=0,
                processing_time_seconds=time.time() - start_time,
                errors=[str(e)],
                success=False
            )
            self.metrics.update(result)
            return result
    
    async def ingest_batch(
        self,
        raw_docs: List[RawDocument],
        max_concurrent: int = 5
    ) -> List[IngestionResult]:
        """Ingest multiple documents in parallel"""
        logger.info(f"Starting batch ingestion of {len(raw_docs)} documents")
        
        # Process in batches to limit concurrency
        results = []
        for i in range(0, len(raw_docs), max_concurrent):
            batch = raw_docs[i:i + max_concurrent]
            logger.info(
                f"Processing batch {i // max_concurrent + 1} "
                f"({len(batch)} documents)"
            )
            
            tasks = [self.ingest_document(doc) for doc in batch]
            batch_results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # Handle exceptions
            for result in batch_results:
                if isinstance(result, Exception):
                    logger.error(f"Batch processing error: {result}")
                    results.append(IngestionResult(
                        document_id="unknown",
                        errors=[str(result)],
                        success=False
                    ))
                else:
                    results.append(result)
        
        logger.info(
            f"Batch ingestion complete: {self.metrics.documents_processed} "
            f"succeeded, {self.metrics.documents_failed} failed"
        )
        
        return results
    
    def get_metrics(self) -> IngestionMetrics:
        """Get current metrics"""
        return self.metrics
