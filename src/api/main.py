"""
FastAPI main application for Advanced RAG System
"""
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
import time
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config.settings import get_config
from src.core.orchestrator import RAGOrchestrator
from src.security.input_validator import InputValidator
from src.security.output_sanitizer import OutputSanitizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Advanced RAG System",
    description="Production-grade RAG with verifiable generation",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
orchestrator: Optional[RAGOrchestrator] = None
input_validator: Optional[InputValidator] = None
output_sanitizer: Optional[OutputSanitizer] = None

@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    global orchestrator, input_validator, output_sanitizer
    
    try:
        logger.info("Initializing Advanced RAG System...")
        
        # Load configuration
        config = get_config()
        config.validate()
        
        # Initialize security components
        input_validator = InputValidator()
        output_sanitizer = OutputSanitizer()
        
        # Initialize orchestrator
        orchestrator = RAGOrchestrator(config)
        await orchestrator.initialize()
        
        logger.info("✅ System initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize system: {e}")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    global orchestrator
    if orchestrator:
        await orchestrator.cleanup()
        logger.info("System shutdown complete")

# Request/Response Models
class QueryRequest(BaseModel):
    question: str = Field(..., description="The question to ask")
    groundedness_threshold: float = Field(0.85, ge=0.0, le=1.0)
    completeness_threshold: float = Field(0.75, ge=0.0, le=1.0)
    citation_threshold: float = Field(0.95, ge=0.0, le=1.0)
    top_k: int = Field(12, ge=1, le=50)
    enable_self_correction: bool = Field(True)
    max_correction_iterations: int = Field(3, ge=1, le=10)
    allow_web_expansion: bool = Field(False)
    query_type: Optional[str] = Field(None, description="lookup, graph_local, or graph_global")
    use_parallel: Optional[bool] = Field(None, description="Use parallel pipeline (overrides config)")
    parallel_llm_top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of documents for parallel LLM processing")
    reduction_confidence_threshold: Optional[float] = Field(None, ge=0.0, le=1.0, description="Confidence threshold for reduction phase")

class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict]
    quality_report: Dict
    processing_time_seconds: float
    request_id: str

@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """Ask a question and get a verifiable answer"""
    start_time = time.time()
    request_id = f"req_{int(time.time() * 1000)}"
    
    try:
        if not orchestrator:
            raise HTTPException(status_code=503, detail="System not initialized")
        
        # Validate input
        sanitized_question = input_validator.validate_and_sanitize(request.question)
        if not sanitized_question:
            raise HTTPException(status_code=400, detail="Invalid or malicious query detected")
        
        # Process query
        result = await orchestrator.process_query(
            question=sanitized_question,
            groundedness_threshold=request.groundedness_threshold,
            completeness_threshold=request.completeness_threshold,
            citation_threshold=request.citation_threshold,
            top_k=request.top_k,
            enable_self_correction=request.enable_self_correction,
            max_correction_iterations=request.max_correction_iterations,
            allow_web_expansion=request.allow_web_expansion,
            query_type=request.query_type,
            request_id=request_id,
            use_parallel=request.use_parallel,
            parallel_llm_top_k=request.parallel_llm_top_k,
            reduction_confidence_threshold=request.reduction_confidence_threshold
        )
        
        # Sanitize output
        result["answer"] = output_sanitizer.sanitize(result["answer"])
        
        return QueryResponse(**result)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """System health check"""
    if not orchestrator:
        return {"status": "initializing", "timestamp": time.time()}
    
    try:
        health = await orchestrator.health_check()
        return {
            "status": "healthy" if all(v == "healthy" for v in health.values()) else "degraded",
            "components": health,
            "timestamp": time.time()
        }
    except Exception as e:
        return {"status": "unhealthy", "error": str(e), "timestamp": time.time()}

@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        stats = await orchestrator.get_system_stats()
        return stats
    except Exception as e:
        logger.error(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/validate")
async def validate_system():
    """Validate system components"""
    if not orchestrator:
        raise HTTPException(status_code=503, detail="System not initialized")
    
    try:
        validation = await orchestrator.validate_system()
        return validation
    except Exception as e:
        logger.error(f"Error validating system: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)