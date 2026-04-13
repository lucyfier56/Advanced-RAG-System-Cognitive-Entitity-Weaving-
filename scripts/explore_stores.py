#!/usr/bin/env python3
"""
Explore what's stored in each data store
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config
from qdrant_client import QdrantClient
from elasticsearch import Elasticsearch
from neo4j import GraphDatabase
import json


def explore_qdrant():
    """Explore Qdrant vector store"""
    print("\n" + "="*80)
    print("🔵 QDRANT VECTOR STORE")
    print("="*80)
    
    config = get_config()
    client = QdrantClient(url=config.database.qdrant_url)
    
    # Get collection info
    try:
        collection_info = client.get_collection("advanced_rag")
        print(f"\n📊 Collection: advanced_rag")
        print(f"   Points count: {collection_info.points_count}")
        print(f"   Vector size: {collection_info.config.params.vectors.size}")
        
        # Sample some points
        points = client.scroll(
            collection_name="advanced_rag",
            limit=3,
            with_payload=True,
            with_vectors=False
        )[0]
        
        print(f"\n📝 Sample Points:")
        for i, point in enumerate(points, 1):
            print(f"\n   Point {i}:")
            print(f"   - ID: {point.id}")
            print(f"   - Chunk ID: {point.payload.get('chunk_id', 'N/A')}")
            print(f"   - Document ID: {point.payload.get('document_id', 'N/A')}")
            print(f"   - Text preview: {point.payload.get('text', '')[:100]}...")
            print(f"   - Entities: {point.payload.get('entities', [])}")
            print(f"   - Keywords: {point.payload.get('keywords', [])}")
            print(f"   - Importance: {point.payload.get('importance_score', 0):.2f}")
    
    except Exception as e:
        print(f"❌ Error: {e}")


def explore_elasticsearch():
    """Explore Elasticsearch BM25 store"""
    print("\n" + "="*80)
    print("🟡 ELASTICSEARCH BM25 STORE")
    print("="*80)
    
    config = get_config()
    client = Elasticsearch([config.database.elasticsearch_url])
    
    try:
        # Get index stats
        stats = client.indices.stats(index="documents")
        doc_count = stats['indices']['documents']['total']['docs']['count']
        
        print(f"\n📊 Index: documents")
        print(f"   Document count: {doc_count}")
        
        # Sample documents
        results = client.search(
            index="documents",
            body={"query": {"match_all": {}}, "size": 3}
        )
        
        print(f"\n📝 Sample Documents:")
        for i, hit in enumerate(results['hits']['hits'], 1):
            doc = hit['_source']
            print(f"\n   Document {i}:")
            print(f"   - ID: {hit['_id']}")
            print(f"   - Chunk ID: {doc.get('chunk_id', 'N/A')}")
            print(f"   - Text preview: {doc.get('text', '')[:100]}...")
            print(f"   - Entities: {doc.get('entities', [])}")
            print(f"   - Keywords: {doc.get('keywords', [])}")
    
    except Exception as e:
        print(f"❌ Error: {e}")


def explore_neo4j():
    """Explore Neo4j knowledge graph"""
    print("\n" + "="*80)
    print("🔴 NEO4J KNOWLEDGE GRAPH")
    print("="*80)
    
    config = get_config()
    driver = GraphDatabase.driver(
        config.database.neo4j_uri,
        auth=(config.database.neo4j_user, config.database.neo4j_password)
    )
    
    try:
        with driver.session() as session:
            # Count nodes by type
            result = session.run("""
                MATCH (n)
                RETURN labels(n)[0] as type, count(n) as count
                ORDER BY count DESC
            """)
            
            print(f"\n📊 Node Counts by Type:")
            for record in result:
                print(f"   - {record['type']}: {record['count']}")
            
            # Count relationships by type
            result = session.run("""
                MATCH ()-[r]->()
                RETURN type(r) as type, count(r) as count
                ORDER BY count DESC
            """)
            
            print(f"\n🔗 Relationship Counts by Type:")
            for record in result:
                print(f"   - {record['type']}: {record['count']}")
            
            # Sample entities
            result = session.run("""
                MATCH (n:Entity)
                RETURN n.id as id, n.name as name, n.type as type
                LIMIT 10
            """)
            
            print(f"\n📝 Sample Entities:")
            for i, record in enumerate(result, 1):
                print(f"   {i}. {record['name']} ({record['type']})")
            
            # Sample relationships
            result = session.run("""
                MATCH (a)-[r]->(b)
                RETURN a.name as source, type(r) as rel, b.name as target
                LIMIT 10
            """)
            
            print(f"\n🔗 Sample Relationships:")
            for i, record in enumerate(result, 1):
                print(f"   {i}. {record['source']} --[{record['rel']}]--> {record['target']}")
    
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        driver.close()


def main():
    print("\n🔍 EXPLORING DATA STORES")
    print("="*80)
    
    explore_qdrant()
    explore_elasticsearch()
    explore_neo4j()
    
    print("\n" + "="*80)
    print("✅ Exploration complete!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
