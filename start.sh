#!/bin/bash

# Advanced RAG System Startup Script
# This script sets up and starts the Advanced RAG System

set -e  # Exit on error

echo "🚀 Advanced RAG System Startup"
echo "================================"
echo ""

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

# Check if we're in the right directory
if [ ! -f "requirements.txt" ]; then
    echo -e "${RED}❌ Error: requirements.txt not found${NC}"
    echo "Please run this script from the advanced_rag_system directory"
    exit 1
fi

# Activate virtual environment if it exists
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
fi

PYTHON=".venv/bin/python3"
PIP=".venv/bin/pip3"

# Step 1: Check Docker services
echo -e "${YELLOW}📦 Step 1: Checking Docker services...${NC}"
if ! docker ps | grep -q "advanced-rag"; then
    echo -e "${RED}❌ Docker services not running${NC}"
    echo "Starting Docker services..."
    docker-compose -f docker/docker-compose.yml up -d
    echo "Waiting for services to be healthy (30 seconds)..."
    sleep 30
else
    echo -e "${GREEN}✅ Docker services are running${NC}"
fi
echo ""

# Step 2: Check Python dependencies
echo -e "${YELLOW}📚 Step 2: Checking Python dependencies...${NC}"
if ! $PYTHON -c "import qdrant_client, elasticsearch, neo4j, groq, sentence_transformers, fastapi" 2>/dev/null; then
    echo -e "${YELLOW}⚠️  Installing Python dependencies...${NC}"
    $PIP install -r requirements.txt
    echo -e "${GREEN}✅ Dependencies installed${NC}"
else
    echo -e "${GREEN}✅ Dependencies already installed${NC}"
fi
echo ""

# Step 3: Check if data is ingested
echo -e "${YELLOW}💾 Step 3: Checking data ingestion...${NC}"
# Simple check - if Qdrant collection exists and has documents
if $PYTHON -c "
from qdrant_client import QdrantClient
try:
    client = QdrantClient(url='http://localhost:6333')
    collections = [c.name for c in client.get_collections().collections]
    if 'advanced_rag' in collections:
        info = client.get_collection('advanced_rag')
        if info.points_count > 0:
            print('EXISTS')
except:
    pass
" | grep -q "EXISTS"; then
    echo -e "${GREEN}✅ Data already ingested ($(${PYTHON} -c "from qdrant_client import QdrantClient; client = QdrantClient(url='http://localhost:6333'); print(client.get_collection('advanced_rag').points_count)") documents)${NC}"
else
    echo -e "${YELLOW}⚠️  No data found. Ingesting sample data...${NC}"
    export PYTHONPATH="${PYTHONPATH}:$(pwd)"
    $PYTHON scripts/ingest_data.py --data-dir ./data
    echo -e "${GREEN}✅ Data ingested successfully${NC}"
fi
echo ""

# Step 4: Start the API server
echo -e "${YELLOW}🌐 Step 4: Starting API server...${NC}"
echo ""
echo -e "${GREEN}================================${NC}"
echo -e "${GREEN}✅ System Ready!${NC}"
echo -e "${GREEN}================================${NC}"
echo ""
echo "API Server: http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"
echo "Health Check: http://localhost:8000/health"
echo ""
echo "Monitoring:"
echo "  - Jaeger Tracing: http://localhost:16686"
echo "  - Prometheus: http://localhost:9091"
echo "  - Grafana: http://localhost:3002 (admin/admin)"
echo "  - Neo4j Browser: http://localhost:7474 (neo4j/password)"
echo "  - Qdrant Dashboard: http://localhost:6333/dashboard"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

# Start the server
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
.venv/bin/uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
