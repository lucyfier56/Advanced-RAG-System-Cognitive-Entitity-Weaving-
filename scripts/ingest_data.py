#!/usr/bin/env python3
"""
Data ingestion script for Advanced RAG System
"""
import argparse
import sys
import logging
import asyncio
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config
from src.ingestion.models import RawDocument
from src.ingestion.orchestrator import IngestionOrchestrator
from src.core.generation import LLMClient
from qdrant_client import QdrantClient
from elasticsearch import Elasticsearch
from neo4j import GraphDatabase

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_documents_from_directory(data_dir: str) -> list[RawDocument]:
    """Load documents from directory"""
    documents = []
    data_path = Path(data_dir)
    
    if not data_path.exists():
        logger.error(f"Data directory does not exist: {data_dir}")
        return documents
    
    for file_path in data_path.rglob("*.txt"):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if content.strip():
                doc = RawDocument(
                    id=str(abs(hash(str(file_path))) % (10 ** 10)),
                    title=file_path.name,
                    content=content,
                    source_path=str(file_path),
                    metadata={
                        "path": str(file_path),
                        "size": len(content),
                        "type": "text"
                    },
                    format="txt"
                )
                documents.append(doc)
                
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
    
    logger.info(f"Loaded {len(documents)} documents")
    return documents


async def main_async(args):
    """Async main function"""
    try:
        # Load configuration
        config = get_config()
        config.validate()
        
        # Initialize clients
        logger.info("Initializing clients...")
        llm_client = LLMClient(config)
        qdrant_client = QdrantClient(url=config.database.qdrant_url)
        es_client = Elasticsearch([config.database.elasticsearch_url])
        neo4j_driver = GraphDatabase.driver(
            config.database.neo4j_uri,
            auth=(config.database.neo4j_user, config.database.neo4j_password)
        )
        
        # Initialize orchestrator
        logger.info("Initializing Ingestion Orchestrator...")
        orchestrator = IngestionOrchestrator(
            llm_client=llm_client,
            qdrant_client=qdrant_client,
            elasticsearch_client=es_client,
            neo4j_driver=neo4j_driver,
            config={
                'chunk_size': config.ingestion.chunk_size,
                'chunk_overlap': config.ingestion.chunk_overlap,
                'embedding_model': config.ingestion.embedding_model
            }
        )
        
        # Load documents
        logger.info(f"Loading documents from {args.data_dir}...")
        documents = load_documents_from_directory(args.data_dir)
        
        if not documents:
            logger.error("No documents found to ingest")
            sys.exit(1)
        
        # Ingest documents
        if args.batch:
            logger.info(f"Starting batch ingestion of {len(documents)} documents...")
            results = await orchestrator.ingest_batch(
                documents,
                max_concurrent=config.ingestion.max_concurrent_documents
            )
        else:
            logger.info("Starting sequential ingestion...")
            results = []
            for doc in documents:
                result = await orchestrator.ingest_document(doc)
                results.append(result)
        
        # Print metrics
        metrics = orchestrator.get_metrics()
        logger.info("\n" + "="*60)
        logger.info("INGESTION COMPLETE")
        logger.info("="*60)
        logger.info(f"Documents processed: {metrics.documents_processed}")
        logger.info(f"Documents failed: {metrics.documents_failed}")
        logger.info(f"Chunks created: {metrics.chunks_created}")
        logger.info(f"Entities extracted: {metrics.entities_extracted}")
        logger.info(f"Graph nodes created: {metrics.graph_nodes_created}")
        logger.info(f"Graph relationships created: {metrics.graph_relationships_created}")
        logger.info(f"Average processing time: {metrics.avg_processing_time:.2f}s")
        logger.info("="*60)
        
        # Cleanup
        neo4j_driver.close()
        
        if metrics.documents_failed > 0:
            logger.warning(f"⚠️  {metrics.documents_failed} documents failed")
            sys.exit(1)
        else:
            logger.info("✅ All documents ingested successfully!")
        
    except Exception as e:
        logger.error(f"Data ingestion failed: {e}", exc_info=True)
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Ingest data into Advanced RAG System"
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        help="Directory containing documents"
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Use batch ingestion (parallel processing)"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Validate ingestion results"
    )
    
    args = parser.parse_args()
    
    # Run async main
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()