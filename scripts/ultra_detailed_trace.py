#!/usr/bin/env python3
"""
Ultra-detailed trace - captures ALL intermediate data at every step
"""
import sys
import asyncio
import json
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config
from src.core.orchestrator import RAGOrchestrator
from src.core.entity_extractor import EntityExtractor
from src.core.graph_expander import GraphExpander
from src.core.cognitive_expander import CognitiveExpander
from src.core.retrieval import DualRetrievalLayer
from src.core.rrf_ranker import RRFRanker
from src.core.generation import LLMClient


class UltraDetailedLogger:
    def __init__(self, filepath):
        self.filepath = filepath
        self.content = []
    
    def header(self, text, level=1):
        self.content.append(f"\n{'#' * level} {text}\n")
    
    def text(self, text):
        self.content.append(f"{text}\n")
    
    def code(self, code, language=""):
        self.content.append(f"```{language}\n{code}\n```\n")
    
    def json_block(self, data):
        self.code(json.dumps(data, indent=2, default=str), "json")
    
    def separator(self):
        self.content.append("\n" + "-"*80 + "\n")
    
    def save(self):
        with open(self.filepath, 'w') as f:
            f.write(''.join(self.content))


async def ultra_detailed_trace(query: str):
    """Trace every single step with all data"""
    logger = UltraDetailedLogger("ULTRA_DETAILED_TRACE.md")
    
    logger.header("🔬 ULTRA-DETAILED SYSTEM TRACE", 1)
    logger.text(f"**Execution Time**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.text(f"**Query**: {query}")
    logger.separator()
    
    # Initialize
    config = get_config()
    logger.header("⚙️ Configuration", 2)
    logger.json_block({
        "llm_model": config.llm.groq_model,
        "embedding_model": config.llm.embedding_model,
        "parallel_pipeline": config.parallel_pipeline.use_parallel_pipeline,
        "rrf_k": config.parallel_pipeline.rrf_k_parameter
    })
    logger.separator()
    
    # Initialize components
    rag_orch = RAGOrchestrator(config)
    await rag_orch.initialize()
    
    llm = rag_orch.verifiable_generator.llm
    entity_extractor = rag_orch.entity_extractor
    graph_expander = rag_orch.graph_expander
    cognitive_expander = rag_orch.cognitive_expander
    dual_retrieval = rag_orch.dual_retrieval_layer
    rrf_ranker = rag_orch.rrf_ranker
    
    logger.header("✅ System Initialized", 2)
    logger.separator()
    
    # STAGE 1: Entity Extraction
    logger.header("🔵 STAGE 1: ENTITY EXTRACTION", 1)
    logger.text(f"**Input Query**: {query}")
    logger.separator()
    
    entities = await entity_extractor.extract_entities(query)
    
    logger.header("Extracted Entities", 3)
    logger.text(f"**Count**: {len(entities)}")
    if entities:
        for i, entity in enumerate(entities, 1):
            logger.text(f"\n**Entity {i}:**")
            logger.json_block({
                "name": entity.name,
                "type": entity.type,
                "confidence": entity.confidence
            })
    else:
        logger.text("No entities extracted")
    logger.separator()
    
    # STAGE 2: Graph Expansion
    logger.header("🟢 STAGE 2: GRAPH EXPANSION", 1)
    
    entity_expansion = await graph_expander.expand_entities(entities, max_hops=2)
    
    logger.header("Graph Expansion Results", 3)
    logger.text(f"**Resolved Entities**: {len(entity_expansion.resolved_entities)}")
    logger.text(f"**Aliases Found**: {len(entity_expansion.aliases)}")
    logger.text(f"**Synonyms Found**: {len(entity_expansion.synonyms)}")
    logger.text(f"**Related Entities**: {len(entity_expansion.related_entities)}")
    
    if entity_expansion.resolved_entities:
        logger.text("\n**Resolved Entities:**")
        for entity in entity_expansion.resolved_entities[:5]:
            logger.json_block(entity)
    
    if entity_expansion.aliases:
        logger.text("\n**Aliases:**")
        for alias in entity_expansion.aliases[:10]:
            logger.json_block(alias)
    
    if entity_expansion.related_entities:
        logger.text("\n**Related Entities:**")
        for related in entity_expansion.related_entities[:10]:
            logger.json_block(related)
    
    logger.separator()
    
    # STAGE 3: Cognitive Expansion
    logger.header("🟡 STAGE 3: COGNITIVE EXPANSION", 1)
    
    expanded_query_obj = await cognitive_expander.expand_query(query, entity_expansion)
    
    logger.header("Query Expansion", 3)
    logger.text(f"**Original Query**: {query}")
    logger.text(f"\n**Expanded Query**: {expanded_query_obj.expanded}")
    logger.text(f"\n**Reasoning**: {expanded_query_obj.reasoning}")
    logger.text(f"\n**Added Terms**: {expanded_query_obj.added_terms}")
    logger.separator()
    
    # STAGE 4: Dual Retrieval
    logger.header("🔴 STAGE 4: DUAL RETRIEVAL", 1)
    
    query_to_use = expanded_query_obj.expanded
    logger.text(f"**Query Used for Retrieval**: {query_to_use}")
    logger.separator()
    
    bm25_list, vector_list = await dual_retrieval.retrieve(query_to_use, top_k=10)
    
    logger.header("BM25 Results (Elasticsearch)", 3)
    logger.text(f"**Count**: {len(bm25_list)}")
    for i, doc in enumerate(bm25_list.get_top_k(5), 1):
        logger.text(f"\n**Result {i}:**")
        logger.json_block({
            "id": doc.id,
            "title": doc.title[:100] if doc.title else "N/A",
            "content_preview": doc.content[:200] + "...",
            "score": doc.score,
            "rank": doc.rank
        })
    
    logger.separator()
    
    logger.header("Vector Results (Qdrant)", 3)
    logger.text(f"**Count**: {len(vector_list)}")
    for i, doc in enumerate(vector_list.get_top_k(5), 1):
        logger.text(f"\n**Result {i}:**")
        logger.json_block({
            "id": doc.id,
            "title": doc.title[:100] if doc.title else "N/A",
            "content_preview": doc.content[:200] + "...",
            "score": doc.score,
            "rank": doc.rank
        })
    
    logger.separator()
    
    # STAGE 5: RRF Ranking
    logger.header("🟣 STAGE 5: RRF RANKING", 1)
    
    unified_list = rrf_ranker.fuse_rankings(bm25_list, vector_list)
    
    logger.header("Unified Ranking", 3)
    logger.text(f"**Total Documents**: {len(unified_list)}")
    logger.text(f"**RRF K Parameter**: {rrf_ranker.k}")
    
    logger.text("\n**Top 5 After RRF Fusion:**")
    for i, doc in enumerate(unified_list.get_top_k(5), 1):
        logger.text(f"\n**Rank {i}:**")
        logger.json_block({
            "id": doc.id,
            "rrf_score": doc.score,
            "sources": doc.metadata.get("sources", []),
            "bm25_rank": doc.metadata.get("bm25_rank", "N/A"),
            "vector_rank": doc.metadata.get("vector_rank", "N/A"),
            "content_preview": doc.content[:300] + "..."
        })
    
    logger.separator()
    
    # STAGE 6: Parallel LLM Processing
    logger.header("🟠 STAGE 6: PARALLEL LLM PROCESSING", 1)
    
    top_docs = unified_list.get_top_k(3)  # Process top 3
    logger.text(f"**Processing {len(top_docs)} documents in parallel**")
    logger.separator()
    
    from src.core.parallel_llm_executor import ParallelLLMExecutor
    parallel_executor = ParallelLLMExecutor(llm)
    
    structured_outputs = await parallel_executor.process_documents(
        query,
        unified_list,
        top_k=3,
        max_concurrency=3,
        timeout_seconds=30.0
    )
    
    logger.header("LLM Outputs", 3)
    logger.text(f"**Successful Outputs**: {len(structured_outputs)}")
    
    for i, output in enumerate(structured_outputs, 1):
        logger.text(f"\n**Output {i}:**")
        logger.json_block({
            "source_document_id": output.source_document_id,
            "answer": output.answer,
            "claims": output.claims,
            "citations": output.citations,
            "confidence": output.confidence
        })
    
    logger.separator()
    
    # STAGE 7: Reduction
    logger.header("🔵 STAGE 7: REDUCTION", 1)
    
    from src.core.reduction_engine import ReductionEngine
    reduction_engine = ReductionEngine()
    
    reduced_outputs = reduction_engine.reduce_outputs(
        structured_outputs,
        confidence_threshold=0.5
    )
    
    logger.header("Reduction Results", 3)
    logger.text(f"**Original Outputs**: {reduced_outputs.original_count}")
    logger.text(f"**Filtered Out**: {reduced_outputs.filtered_count}")
    logger.text(f"**Retained**: {len(reduced_outputs.outputs)}")
    logger.text(f"**Conflicts Detected**: {len(reduced_outputs.conflicts)}")
    
    if reduced_outputs.conflicts:
        logger.text("\n**Conflicts:**")
        for conflict in reduced_outputs.conflicts:
            logger.json_block(conflict)
    
    logger.text("\n**Retained Outputs:**")
    for i, output in enumerate(reduced_outputs.outputs, 1):
        logger.text(f"\n**Output {i}:**")
        logger.json_block({
            "answer": output.answer[:200] + "...",
            "confidence": output.confidence,
            "claims_count": len(output.claims)
        })
    
    logger.separator()
    
    # STAGE 8: Synthesis
    logger.header("🟢 STAGE 8: AGENT SYNTHESIS", 1)
    
    from src.core.agent_synthesizer import AgentSynthesizer
    agent_synthesizer = AgentSynthesizer(llm)
    
    final_answer = await agent_synthesizer.synthesize_answer(query, reduced_outputs)
    
    logger.header("Final Answer", 3)
    logger.json_block({
        "answer": final_answer.answer,
        "confidence": final_answer.confidence,
        "sources_used": final_answer.sources_used,
        "conflicts_resolved": final_answer.conflicts_resolved,
        "citations": final_answer.citations
    })
    
    logger.separator()
    
    # Summary
    logger.header("📊 EXECUTION SUMMARY", 1)
    logger.text("**Pipeline Stages Completed:**")
    logger.text("1. ✅ Entity Extraction")
    logger.text("2. ✅ Graph Expansion")
    logger.text("3. ✅ Cognitive Expansion")
    logger.text("4. ✅ Dual Retrieval (BM25 + Vector)")
    logger.text("5. ✅ RRF Ranking")
    logger.text("6. ✅ Parallel LLM Processing")
    logger.text("7. ✅ Reduction")
    logger.text("8. ✅ Agent Synthesis")
    
    logger.separator()
    logger.save()
    print(f"✅ Ultra-detailed trace saved to ULTRA_DETAILED_TRACE.md")


async def main():
    query = "What are the trademark registration numbers for Western Digital?"
    print(f"\n🚀 Running ultra-detailed trace for query:")
    print(f"   '{query}'")
    print()
    
    await ultra_detailed_trace(query)


if __name__ == "__main__":
    asyncio.run(main())
