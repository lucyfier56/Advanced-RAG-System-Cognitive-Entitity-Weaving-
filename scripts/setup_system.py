#!/usr/bin/env python3
"""
Setup script for Advanced RAG System
"""

import logging
import subprocess
import sys
import time
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_command(command, cwd=None):
    """Run shell command"""
    try:
        result = subprocess.run(
            command, shell=True, capture_output=True, text=True, cwd=cwd
        )
        return result.returncode == 0, result.stdout, result.stderr
    except Exception as e:
        return False, "", str(e)


def check_docker():
    """Check if Docker is available"""
    success, stdout, stderr = run_command("docker --version")
    if not success:
        logger.error("Docker is not installed or not available")
        return False

    success, stdout, stderr = run_command("docker info")
    if not success:
        logger.error("Docker daemon is not running")
        return False

    logger.info("✅ Docker is available")
    return True


def start_services():
    """Start all services using docker-compose"""
    logger.info("🚀 Starting services...")

    success, stdout, stderr = run_command(
        "docker-compose -f docker/docker-compose.yml up -d"
    )

    if not success:
        logger.error(f"Failed to start services: {stderr}")
        return False

    logger.info("✅ Services started")
    return True


def wait_for_service(name, url, max_attempts=30):
    """Wait for service to be ready"""
    logger.info(f"⏳ Waiting for {name}...")

    for attempt in range(max_attempts):
        try:
            response = requests.get(url, timeout=5)
            if response.status_code == 200:
                logger.info(f"✅ {name} is ready")
                return True
        except:
            pass

        time.sleep(2)

    logger.error(f"❌ {name} failed to start")
    return False


def install_dependencies():
    """Install Python dependencies"""
    logger.info("📦 Installing dependencies...")

    success, stdout, stderr = run_command(
        f"{sys.executable} -m pip install -r requirements.txt"
    )

    if not success:
        logger.error(f"Failed to install dependencies: {stderr}")
        return False

    logger.info("✅ Dependencies installed")
    return True


def setup_environment():
    """Setup environment configuration"""
    logger.info("⚙️ Setting up environment...")

    env_example = Path("config/.env.example")
    env_file = Path("config/.env")

    if not env_file.exists() and env_example.exists():
        import shutil

        shutil.copy(env_example, env_file)
        logger.info("✅ Environment file created")
        logger.warning("⚠️  Please edit config/.env and add your OpenAI API key")

    return True


def main():
    """Main setup function"""
    logger.info("🔧 Advanced RAG System Setup")
    logger.info("=" * 50)

    # Check Docker
    if not check_docker():
        sys.exit(1)

    # Install dependencies
    if not install_dependencies():
        sys.exit(1)

    # Setup environment
    setup_environment()

    # Start services
    if not start_services():
        sys.exit(1)

    # Wait for services
    services = [
        ("Qdrant", "http://localhost:6333"),
        ("Elasticsearch", "http://localhost:9200/_cluster/health"),
        ("Neo4j", "http://localhost:7474"),
        ("Jaeger", "http://localhost:16686"),
        ("Prometheus", "http://localhost:9090/-/healthy"),
    ]

    all_ready = True
    for name, url in services:
        if not wait_for_service(name, url):
            all_ready = False

    if not all_ready:
        logger.error("❌ Some services failed to start")
        sys.exit(1)

    logger.info("\n🎉 Setup completed successfully!")
    logger.info("\nServices running:")
    logger.info("- API Server: http://localhost:8000")
    logger.info("- Qdrant: http://localhost:6333")
    logger.info("- Elasticsearch: http://localhost:9200")
    logger.info("- Neo4j: http://localhost:7474")
    logger.info("- Jaeger UI: http://localhost:16686")
    logger.info("- Prometheus: http://localhost:9090")
    logger.info("- Grafana: http://localhost:3000 (admin/admin)")

    logger.info("\nNext steps:")
    logger.info("1. Edit config/.env and add your OpenAI API key")
    logger.info("2. Run: python scripts/ingest_data.py --data-dir ./data")
    logger.info("3. Start API: uvicorn src.api.main:app --reload")


if __name__ == "__main__":
    main()
