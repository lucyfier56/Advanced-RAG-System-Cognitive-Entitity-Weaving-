#!/usr/bin/env python3
"""
Validation script for ingestion pipeline
"""
import argparse
import sys
import logging
from pathlib import Path
from tabulate import tabulate

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config
from qdrant_client import QdrantClient
from elasticsearch import Elasticsearch
from neo4j import GraphDatabase
from src.ingestion.error_handler import IngestionValidator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def validate_stores(validator: IngestionValidator, document_ids: list):
    """Validate data consistency across stores"""
    results = []
    
    for doc_id in document_ids:
        logger.info(f"Validating document: {doc_id}")
        validation = validator.validate_store_consistency(doc_id)
        results.append(validation)
    
    return results


def print_validation_results(results: list):
    """Print validation results in table format"""
    table_data = []
    
    for result in results:
        status = "✅ PASS" if result["consistent"] else "❌ FAIL"
        counts = result.get("counts", {})
        
        table_data.append([
            result["document_id"],
            status,
            counts.get("qdrant", 0),
            counts.get("elasticsearch", 0),
            counts.get("neo4j", 0),
            ", ".join(result.get("errors", []))
        ])
    
    headers = ["Document ID", "Status", "Qdrant", "Elasticsearch", "Neo4j", "Errors"]
    print("\n" + "="*80)
    print("VALIDATION RESULTS")
    print("="*80)
    print(tabulate(table_data, headers=headers, tablefmt="grid"))
    print()


def get_all_document_ids(qdrant_client, collection_name: str) -> list:
    """Get all document IDs from Qdrant"""
    try:
        result = qdrant_client.scroll(
            collection_name=collection_name,
            limit=1000
        )
        
        doc_ids = set()
        if result and len(result) > 0:
            for point in result[0]:
                if hasattr(point, 'payload') and 'document_id' in point.payload:
                    doc_ids.add(point.payload['document_id'])
        
        return list(doc_ids)
    except Exception as e:
        logger.error(f"Error getting document IDs: {e}")
        return []


def main():
    parser = argparse.ArgumentParser(
        description="Validate ingestion pipeline data"
    )
    parser.add_argument(
        "--document-id",
        help="Specific document ID to validate"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Validate all documents"
    )
    
    args = parser.parse_args()
    
    try:
        # Load configuration
        config = get_config()
        
        # Initialize clients
        logger.info("Connecting to stores...")
        qdrant_client = QdrantClient(url=config.database.qdrant_url)
        es_client = Elasticsearch([config.database.elasticsearch_url])
        neo4j_driver = GraphDatabase.driver(
            config.database.neo4j_uri,
            auth=(config.database.neo4j_user, config.database.neo4j_password)
        )
        
        # Create validator
        validator = IngestionValidator(
            qdrant_client=qdrant_client,
            elasticsearch_client=es_client,
            neo4j_driver=neo4j_driver
        )
        
        # Get document IDs to validate
        if args.document_id:
            document_ids = [args.document_id]
        elif args.all:
            logger.info("Fetching all document IDs...")
            document_ids = get_all_document_ids(
                qdrant_client,
                config.database.qdrant_collection
            )
            logger.info(f"Found {len(document_ids)} documents")
        else:
            logger.error("Please specify --document-id or --all")
            sys.exit(1)
        
        if not document_ids:
            logger.error("No documents found to validate")
            sys.exit(1)
        
        # Validate
        results = validate_stores(validator, document_ids)
        
        # Print results
        print_validation_results(results)
        
        # Summary
        total = len(results)
        passed = sum(1 for r in results if r["consistent"])
        failed = total - passed
        
        print(f"Summary: {passed}/{total} documents passed validation")
        
        # Cleanup
        neo4j_driver.close()
        
        # Exit with error if any failed
        if failed > 0:
            sys.exit(1)
        
    except Exception as e:
        logger.error(f"Validation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
