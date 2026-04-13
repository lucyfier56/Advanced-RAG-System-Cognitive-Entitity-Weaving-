"""
Main orchestrator that coordinates all system components
"""
from typing import Dict, Any, Optional
import logging
import time

from .knowledge_fabric import KnowledgeFabric
from .retrieval import AdaptiveRetriever
from .generation import VerifiableGenerator
from .reflection import SelfCorrectingLoop

logger = logging.getLogger(__name__)


class RAGOrchestrator:
    """Main orchestrator for the Advanced RAG System"""
    
    def __init__(self, config):
        self.config = config
        self.knowledge_fabric = None
        self.adaptive_retriever = None
        self.verifiable_generator = None
        self.self_correcting_loop = None

        # New parallel architecture components
        self.entity_extractor = None
        self.graph_expander = None
        self.cognitive_expander = None
        self.dual_retrieval_layer = None
        self.rrf_ranker = None
        self.parallel_llm_executor = None
        self.reduction_engine = None
        self.agent_synthesizer = None

        self.initialized = False
    
    async def initialize(self):
        """Initialize all system components"""
        try:
            logger.info("Initializing Knowledge Fabric...")
            self.knowledge_fabric = KnowledgeFabric(self.config)

            logger.info("Initializing Adaptive Retriever...")
            self.adaptive_retriever = AdaptiveRetriever(self.knowledge_fabric, self.config)

            logger.info("Initializing Verifiable Generator...")
            self.verifiable_generator = VerifiableGenerator(self.config)

            logger.info("Initializing Self-Correcting Loop...")
            self.self_correcting_loop = SelfCorrectingLoop(
                self.adaptive_retriever,
                self.verifiable_generator,
                self.config
            )

            # Initialize new parallel architecture components
            logger.info("Initializing parallel architecture components...")
            from .entity_extractor import EntityExtractor
            from .graph_expander import GraphExpander
            from .cognitive_expander import CognitiveExpander
            from .retrieval import DualRetrievalLayer
            from .rrf_ranker import RRFRanker
            from .parallel_llm_executor import ParallelLLMExecutor
            from .reduction_engine import ReductionEngine
            from .agent_synthesizer import AgentSynthesizer

            self.entity_extractor = EntityExtractor(self.verifiable_generator.llm)
            self.graph_expander = GraphExpander(self.knowledge_fabric.knowledge_graph)
            self.cognitive_expander = CognitiveExpander(self.verifiable_generator.llm)
            self.dual_retrieval_layer = DualRetrievalLayer(self.knowledge_fabric)
            self.rrf_ranker = RRFRanker(k=self.config.parallel_pipeline.rrf_k_parameter)
            self.parallel_llm_executor = ParallelLLMExecutor(self.verifiable_generator.llm)
            self.reduction_engine = ReductionEngine()
            self.agent_synthesizer = AgentSynthesizer(self.verifiable_generator.llm)

            self.initialized = True

            # Log which pipeline is active
            if self.config.parallel_pipeline.use_parallel_pipeline:
                logger.info("✅ RAG Orchestrator initialized with PARALLEL PIPELINE")
            else:
                logger.info("✅ RAG Orchestrator initialized with LEGACY PIPELINE")

        except Exception as e:
            logger.error(f"Failed to initialize RAG Orchestrator: {e}")
            raise
    
    async def process_query(self, 
                          question: str,
                          groundedness_threshold: float,
                          completeness_threshold: float,
                          citation_threshold: float,
                          top_k: int,
                          enable_self_correction: bool,
                          max_correction_iterations: int,
                          allow_web_expansion: bool,
                          query_type: Optional[str],
                          request_id: str,
                          use_parallel: Optional[bool] = None,
                          parallel_llm_top_k: Optional[int] = None,
                          reduction_confidence_threshold: Optional[float] = None) -> Dict[str, Any]:
        """
        Process a query through the complete pipeline.

        Routes to either the legacy pipeline or the new parallel pipeline
        based on configuration or explicit parameter.
        """

        if not self.initialized:
            raise RuntimeError("Orchestrator not initialized")

        # Determine which pipeline to use
        if use_parallel is None:
            use_parallel = self.config.parallel_pipeline.use_parallel_pipeline

        # Route to appropriate pipeline
        if use_parallel:
            logger.info(f"[{request_id}] Using PARALLEL pipeline")
            
            # Use provided parameters or fall back to config
            llm_top_k = parallel_llm_top_k if parallel_llm_top_k is not None else self.config.parallel_pipeline.parallel_llm_top_k
            conf_threshold = reduction_confidence_threshold if reduction_confidence_threshold is not None else self.config.parallel_pipeline.reduction_confidence_threshold
            
            return await self.process_query_parallel(
                question=question,
                top_k=llm_top_k,
                confidence_threshold=conf_threshold,
                max_concurrency=self.config.parallel_pipeline.parallel_llm_max_concurrency,
                request_id=request_id
            )
        else:
            logger.info(f"[{request_id}] Using LEGACY pipeline")
            return await self._process_query_legacy(
                question=question,
                groundedness_threshold=groundedness_threshold,
                completeness_threshold=completeness_threshold,
                citation_threshold=citation_threshold,
                top_k=top_k,
                enable_self_correction=enable_self_correction,
                max_correction_iterations=max_correction_iterations,
                allow_web_expansion=allow_web_expansion,
                query_type=query_type,
                request_id=request_id
            )

    async def _process_query_legacy(self, 
                          question: str,
                          groundedness_threshold: float,
                          completeness_threshold: float,
                          citation_threshold: float,
                          top_k: int,
                          enable_self_correction: bool,
                          max_correction_iterations: int,
                          allow_web_expansion: bool,
                          query_type: Optional[str],
                          request_id: str) -> Dict[str, Any]:
        """Process a query through the legacy pipeline (original implementation)"""

        start_time = time.time()

        try:
            # Step 1: Adaptive Retrieval
            logger.info(f"[{request_id}] Starting retrieval for: {question[:50]}...")
            retrieval_context = self.adaptive_retriever.retrieve(
                question, top_k=top_k, query_type=query_type
            )

            # Step 2: Verifiable Generation
            logger.info(f"[{request_id}] Generating answer...")
            generation_result = self.verifiable_generator.generate_with_verification(
                question,
                retrieval_context,
                groundedness_threshold,
                completeness_threshold,
                citation_threshold
            )

            # Step 3: Self-Correction (if enabled and needed)
            if enable_self_correction and not generation_result.quality_report.passed_quality_gates:
                logger.info(f"[{request_id}] Starting self-correction loop...")
                generation_result = self.self_correcting_loop.self_correct(
                    question,
                    retrieval_context,
                    generation_result,
                    groundedness_threshold,
                    completeness_threshold,
                    citation_threshold,
                    max_correction_iterations
                )

            # Build response
            processing_time = time.time() - start_time

            response = {
                "answer": generation_result.answer,
                "citations": [
                    {
                        "source_id": c.source_id,
                        "source_title": c.source_title,
                        "source_path": c.source_path,
                        "excerpt": c.excerpt,
                        "confidence": c.confidence
                    }
                    for c in generation_result.citations
                ],
                "quality_report": {
                    "groundedness_score": generation_result.quality_report.groundedness_score,
                    "completeness_score": generation_result.quality_report.completeness_score,
                    "citation_coverage": generation_result.quality_report.citation_coverage,
                    "has_attribution": generation_result.quality_report.has_attribution,
                    "passed_quality_gates": generation_result.quality_report.passed_quality_gates,
                    "correction_iterations": generation_result.quality_report.correction_iterations,
                    "retrieval_intent": generation_result.quality_report.retrieval_intent,
                    "evidence_count": generation_result.quality_report.evidence_count,
                    "issues": generation_result.quality_report.issues
                },
                "processing_time_seconds": processing_time,
                "request_id": request_id,
                "pipeline": "legacy"
            }

            logger.info(f"[{request_id}] Query processed successfully in {processing_time:.2f}s")
            return response

        except Exception as e:
            logger.error(f"[{request_id}] Error processing query: {e}")
            raise
    async def process_query_parallel(
        self,
        question: str,
        top_k: int,
        confidence_threshold: float,
        max_concurrency: int,
        request_id: str
    ) -> Dict[str, Any]:
        """
        Process query through parallel architecture.

        Stages:
        1. Query Understanding
        2. Dual Retrieval
        3. RRF Ranking
        4. Parallel LLM Processing
        5. Reduction
        6. Synthesis
        """
        if not self.initialized:
            raise RuntimeError("Orchestrator not initialized")

        start_time = time.time()
        stage_times = {}

        try:
            # Stage 1: Query Understanding
            stage_start = time.time()
            logger.info(f"[{request_id}] Stage 1: Query Understanding")

            try:
                entities = await self.entity_extractor.extract_entities(question)
                entity_expansion = await self.graph_expander.expand_entities(
                    entities,
                    max_hops=getattr(self.config, 'graph_traversal_max_hops', 2)
                )
                expanded_query = await self.cognitive_expander.expand_query(
                    question,
                    entity_expansion
                )
                query_to_use = expanded_query.expanded
                logger.info(f"[{request_id}] Query expanded: {len(entities)} entities, "
                           f"query: '{query_to_use[:100]}...'")
            except Exception as e:
                logger.error(f"[{request_id}] Query understanding failed: {e}, using original query")
                query_to_use = question
                entities = []
                expanded_query = None

            stage_times["query_understanding"] = time.time() - stage_start

            # Stage 2: Dual Retrieval (Parallel)
            stage_start = time.time()
            logger.info(f"[{request_id}] Stage 2: Dual Retrieval")

            try:
                bm25_list, vector_list = await self.dual_retrieval_layer.retrieve(
                    query_to_use,
                    top_k * 2
                )
                logger.info(f"[{request_id}] Retrieved: BM25={len(bm25_list)}, Vector={len(vector_list)}")
            except Exception as e:
                logger.error(f"[{request_id}] Dual retrieval failed: {e}")
                raise RuntimeError("Both retrievers failed")

            stage_times["dual_retrieval"] = time.time() - stage_start

            # Stage 3: RRF Ranking
            stage_start = time.time()
            logger.info(f"[{request_id}] Stage 3: RRF Ranking")

            unified_list = self.rrf_ranker.fuse_rankings(bm25_list, vector_list)
            top_5_ids = [doc.id for doc in unified_list.get_top_k(5)]
            logger.info(f"[{request_id}] Unified: {len(unified_list)} docs, top 5: {top_5_ids}")

            stage_times["rrf_ranking"] = time.time() - stage_start

            # Stage 4: Parallel LLM Processing
            stage_start = time.time()
            logger.info(f"[{request_id}] Stage 4: Parallel LLM Processing")

            structured_outputs = await self.parallel_llm_executor.process_documents(
                question,
                unified_list,
                top_k,
                max_concurrency=max_concurrency,
                timeout_seconds=getattr(self.config, 'parallel_llm_timeout_seconds', 30.0)
            )

            if not structured_outputs:
                logger.error(f"[{request_id}] All parallel LLM calls failed")
                raise RuntimeError("All parallel LLM processing failed")

            avg_confidence = sum(o.confidence for o in structured_outputs) / len(structured_outputs)
            logger.info(f"[{request_id}] Processed: {len(structured_outputs)} outputs, "
                       f"avg confidence: {avg_confidence:.2f}")

            stage_times["parallel_llm"] = time.time() - stage_start

            # Stage 5: Reduction
            stage_start = time.time()
            logger.info(f"[{request_id}] Stage 5: Reduction")

            try:
                reduced_outputs = self.reduction_engine.reduce_outputs(
                    structured_outputs,
                    confidence_threshold=confidence_threshold
                )
                logger.info(f"[{request_id}] Reduced: {len(reduced_outputs.outputs)} outputs retained, "
                           f"{reduced_outputs.filtered_count} filtered, "
                           f"{len(reduced_outputs.conflicts)} conflicts")
            except Exception as e:
                logger.error(f"[{request_id}] Reduction failed: {e}, using unfiltered outputs")
                from .data_models import ReducedOutputs
                reduced_outputs = ReducedOutputs(
                    outputs=structured_outputs,
                    conflicts=[],
                    filtered_count=0,
                    original_count=len(structured_outputs)
                )

            stage_times["reduction"] = time.time() - stage_start

            # Stage 6: Synthesis
            stage_start = time.time()
            logger.info(f"[{request_id}] Stage 6: Synthesis")

            try:
                final_answer = await self.agent_synthesizer.synthesize_answer(
                    question,
                    reduced_outputs
                )
                logger.info(f"[{request_id}] Synthesized: {len(final_answer.answer)} chars, "
                           f"{len(final_answer.citations)} citations, "
                           f"confidence: {final_answer.confidence:.2f}")
            except Exception as e:
                logger.error(f"[{request_id}] Synthesis failed: {e}, using fallback")
                # Fallback: return highest confidence output
                if reduced_outputs.outputs:
                    best_output = max(reduced_outputs.outputs, key=lambda x: x.confidence)
                    from .data_models import FinalAnswer
                    final_answer = FinalAnswer(
                        answer=best_output.answer,
                        citations=[{
                            "source_id": best_output.source_document_id,
                            "excerpt": c,
                            "confidence": best_output.confidence
                        } for c in best_output.citations],
                        confidence=best_output.confidence,
                        sources_used=1
                    )
                else:
                    raise RuntimeError("Synthesis failed and no outputs available")

            stage_times["synthesis"] = time.time() - stage_start

            # Build response
            processing_time = time.time() - start_time

            response = {
                "answer": final_answer.answer,
                "citations": final_answer.citations,
                "confidence": final_answer.confidence,
                "sources_used": final_answer.sources_used,
                "conflicts_resolved": final_answer.conflicts_resolved,
                "processing_time_seconds": processing_time,
                "request_id": request_id,
                "pipeline": "parallel",
                "pipeline_stats": {
                    "entities_extracted": len(entities) if entities else 0,
                    "query_expanded": expanded_query is not None and expanded_query.expanded != question,
                    "bm25_results": len(bm25_list),
                    "vector_results": len(vector_list),
                    "parallel_outputs": len(structured_outputs),
                    "filtered_outputs": reduced_outputs.filtered_count,
                    "conflicts_detected": len(reduced_outputs.conflicts),
                    "stage_times": stage_times
                }
            }

            logger.info(f"[{request_id}] Parallel pipeline completed in {processing_time:.2f}s")
            return response

        except Exception as e:
            logger.error(f"[{request_id}] Parallel pipeline failed: {e}")
            raise

    
    async def health_check(self) -> Dict[str, str]:
        """Check health of all system components"""
        health_status = {}
        
        try:
            # Check Knowledge Fabric
            if self.knowledge_fabric:
                # Try a simple search
                test_results = self.knowledge_fabric.hybrid_search("test", top_k=1)
                health_status["knowledge_fabric"] = "healthy" if test_results is not None else "unhealthy"
            else:
                health_status["knowledge_fabric"] = "not_initialized"
            
            # Check other components
            health_status["adaptive_retriever"] = "healthy" if self.adaptive_retriever else "not_initialized"
            health_status["verifiable_generator"] = "healthy" if self.verifiable_generator else "not_initialized"
            health_status["self_correcting_loop"] = "healthy" if self.self_correcting_loop else "not_initialized"
            
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            health_status["error"] = str(e)
        
        return health_status
    
    async def get_system_stats(self) -> Dict[str, Any]:
        """Get system statistics"""
        # In a real implementation, these would be tracked metrics
        return {
            "total_queries": 0,
            "avg_quality_score": 0.0,
            "avg_processing_time_ms": 0.0,
            "cache_hit_rate": 0.0,
            "correction_rate": 0.0
        }
    
    async def validate_system(self) -> Dict[str, Any]:
        """Validate system components"""
        validation_results = {}
        
        try:
            # Validate configuration
            self.config.validate()
            validation_results["config"] = "valid"
            
            # Test retrieval
            if self.adaptive_retriever:
                test_context = self.adaptive_retriever.retrieve("test query", top_k=1)
                validation_results["retrieval"] = "working" if test_context else "failed"
            
            # Test generation
            if self.verifiable_generator:
                validation_results["generation"] = "available"
            
            validation_results["overall"] = "passed"
            
        except Exception as e:
            validation_results["error"] = str(e)
            validation_results["overall"] = "failed"
        
        return validation_results
    
    async def cleanup(self):
        """Cleanup resources"""
        try:
            if self.knowledge_fabric:
                self.knowledge_fabric.close()
            logger.info("RAG Orchestrator cleanup completed")
        except Exception as e:
            logger.error(f"Error during cleanup: {e}")