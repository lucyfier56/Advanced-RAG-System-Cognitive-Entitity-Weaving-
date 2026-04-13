"""
End-to-End Validation Script for Parallel Pipeline

This script validates the parallel pipeline by:
1. Testing with sample queries
2. Comparing legacy vs parallel outputs
3. Measuring latency for both pipelines
4. Validating quality metrics
"""
import asyncio
import time
import json
from typing import Dict, Any, List
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_config
from src.core.orchestrator import RAGOrchestrator


class PipelineValidator:
    """Validate parallel pipeline against legacy pipeline"""
    
    def __init__(self):
        self.config = get_config()
        self.orchestrator = None
        self.results = []
    
    async def initialize(self):
        """Initialize orchestrator"""
        print("Initializing orchestrator...")
        self.orchestrator = RAGOrchestrator(self.config)
        await self.orchestrator.initialize()
        print("✅ Orchestrator initialized\n")
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.orchestrator:
            await self.orchestrator.cleanup()
    
    async def test_query(self, query: str, query_id: str) -> Dict[str, Any]:
        """Test a single query with both pipelines"""
        print(f"\n{'='*80}")
        print(f"Testing Query {query_id}: {query}")
        print(f"{'='*80}\n")
        
        result = {
            "query_id": query_id,
            "query": query,
            "legacy": None,
            "parallel": None,
            "comparison": {}
        }
        
        # Test Legacy Pipeline
        print("🔵 Testing LEGACY pipeline...")
        try:
            start_time = time.time()
            legacy_response = await self.orchestrator.process_query(
                question=query,
                groundedness_threshold=0.85,
                completeness_threshold=0.75,
                citation_threshold=0.95,
                top_k=12,
                enable_self_correction=True,
                max_correction_iterations=3,
                allow_web_expansion=False,
                query_type=None,
                request_id=f"legacy_{query_id}",
                use_parallel=False
            )
            legacy_time = time.time() - start_time
            
            result["legacy"] = {
                "success": True,
                "latency_seconds": legacy_time,
                "answer_length": len(legacy_response.get("answer", "")),
                "citation_count": len(legacy_response.get("citations", [])),
                "pipeline": legacy_response.get("pipeline", "legacy"),
                "quality_report": legacy_response.get("quality_report", {})
            }
            
            print(f"✅ Legacy completed in {legacy_time:.2f}s")
            print(f"   Answer length: {result['legacy']['answer_length']} chars")
            print(f"   Citations: {result['legacy']['citation_count']}")
            
        except Exception as e:
            print(f"❌ Legacy pipeline failed: {e}")
            result["legacy"] = {"success": False, "error": str(e)}
        
        # Test Parallel Pipeline
        print("\n🟢 Testing PARALLEL pipeline...")
        try:
            start_time = time.time()
            parallel_response = await self.orchestrator.process_query(
                question=query,
                groundedness_threshold=0.85,
                completeness_threshold=0.75,
                citation_threshold=0.95,
                top_k=12,
                enable_self_correction=True,
                max_correction_iterations=3,
                allow_web_expansion=False,
                query_type=None,
                request_id=f"parallel_{query_id}",
                use_parallel=True,
                parallel_llm_top_k=5,
                reduction_confidence_threshold=0.5
            )
            parallel_time = time.time() - start_time
            
            result["parallel"] = {
                "success": True,
                "latency_seconds": parallel_time,
                "answer_length": len(parallel_response.get("answer", "")),
                "citation_count": len(parallel_response.get("citations", [])),
                "confidence": parallel_response.get("confidence", 0.0),
                "sources_used": parallel_response.get("sources_used", 0),
                "pipeline": parallel_response.get("pipeline", "parallel"),
                "pipeline_stats": parallel_response.get("pipeline_stats", {})
            }
            
            print(f"✅ Parallel completed in {parallel_time:.2f}s")
            print(f"   Answer length: {result['parallel']['answer_length']} chars")
            print(f"   Citations: {result['parallel']['citation_count']}")
            print(f"   Confidence: {result['parallel']['confidence']:.2f}")
            print(f"   Sources used: {result['parallel']['sources_used']}")
            
        except Exception as e:
            print(f"❌ Parallel pipeline failed: {e}")
            result["parallel"] = {"success": False, "error": str(e)}
        
        # Compare Results
        if result["legacy"]["success"] and result["parallel"]["success"]:
            result["comparison"] = self._compare_results(result["legacy"], result["parallel"])
            self._print_comparison(result["comparison"])
        
        self.results.append(result)
        return result
    
    def _compare_results(self, legacy: Dict, parallel: Dict) -> Dict[str, Any]:
        """Compare legacy and parallel results"""
        comparison = {}
        
        # Latency comparison
        latency_diff = parallel["latency_seconds"] - legacy["latency_seconds"]
        latency_pct = (latency_diff / legacy["latency_seconds"]) * 100
        comparison["latency_diff_seconds"] = latency_diff
        comparison["latency_diff_percent"] = latency_pct
        comparison["parallel_faster"] = latency_diff < 0
        
        # Answer length comparison
        length_diff = parallel["answer_length"] - legacy["answer_length"]
        comparison["answer_length_diff"] = length_diff
        
        # Citation comparison
        citation_diff = parallel["citation_count"] - legacy["citation_count"]
        comparison["citation_count_diff"] = citation_diff
        
        return comparison
    
    def _print_comparison(self, comparison: Dict[str, Any]):
        """Print comparison results"""
        print(f"\n📊 COMPARISON:")
        
        # Latency
        latency_symbol = "🚀" if comparison["parallel_faster"] else "🐌"
        latency_text = "faster" if comparison["parallel_faster"] else "slower"
        print(f"   {latency_symbol} Parallel is {abs(comparison['latency_diff_seconds']):.2f}s "
              f"({abs(comparison['latency_diff_percent']):.1f}%) {latency_text}")
        
        # Answer length
        if comparison["answer_length_diff"] > 0:
            print(f"   📝 Parallel answer is {comparison['answer_length_diff']} chars longer")
        elif comparison["answer_length_diff"] < 0:
            print(f"   📝 Parallel answer is {abs(comparison['answer_length_diff'])} chars shorter")
        else:
            print(f"   📝 Answers are same length")
        
        # Citations
        if comparison["citation_count_diff"] > 0:
            print(f"   📚 Parallel has {comparison['citation_count_diff']} more citations")
        elif comparison["citation_count_diff"] < 0:
            print(f"   📚 Parallel has {abs(comparison['citation_count_diff'])} fewer citations")
        else:
            print(f"   📚 Same number of citations")
    
    def generate_report(self) -> str:
        """Generate final validation report"""
        report = []
        report.append("\n" + "="*80)
        report.append("VALIDATION REPORT")
        report.append("="*80 + "\n")
        
        # Summary statistics
        total_queries = len(self.results)
        legacy_successes = sum(1 for r in self.results if r["legacy"]["success"])
        parallel_successes = sum(1 for r in self.results if r["parallel"]["success"])
        
        report.append(f"Total Queries Tested: {total_queries}")
        report.append(f"Legacy Pipeline Success Rate: {legacy_successes}/{total_queries} ({legacy_successes/total_queries*100:.1f}%)")
        report.append(f"Parallel Pipeline Success Rate: {parallel_successes}/{total_queries} ({parallel_successes/total_queries*100:.1f}%)")
        report.append("")
        
        # Latency statistics
        valid_comparisons = [r for r in self.results 
                           if r["legacy"]["success"] and r["parallel"]["success"]]
        
        if valid_comparisons:
            avg_legacy_latency = sum(r["legacy"]["latency_seconds"] for r in valid_comparisons) / len(valid_comparisons)
            avg_parallel_latency = sum(r["parallel"]["latency_seconds"] for r in valid_comparisons) / len(valid_comparisons)
            
            report.append("LATENCY COMPARISON:")
            report.append(f"  Average Legacy Latency: {avg_legacy_latency:.2f}s")
            report.append(f"  Average Parallel Latency: {avg_parallel_latency:.2f}s")
            
            if avg_parallel_latency < avg_legacy_latency:
                improvement = ((avg_legacy_latency - avg_parallel_latency) / avg_legacy_latency) * 100
                report.append(f"  🚀 Parallel is {improvement:.1f}% FASTER on average")
            else:
                degradation = ((avg_parallel_latency - avg_legacy_latency) / avg_legacy_latency) * 100
                report.append(f"  🐌 Parallel is {degradation:.1f}% SLOWER on average")
            report.append("")
            
            # Quality metrics
            parallel_with_confidence = [r for r in valid_comparisons if "confidence" in r["parallel"]]
            if parallel_with_confidence:
                avg_confidence = sum(r["parallel"]["confidence"] for r in parallel_with_confidence) / len(parallel_with_confidence)
                report.append("QUALITY METRICS:")
                report.append(f"  Average Parallel Confidence: {avg_confidence:.2f}")
                
                avg_sources = sum(r["parallel"]["sources_used"] for r in parallel_with_confidence) / len(parallel_with_confidence)
                report.append(f"  Average Sources Used: {avg_sources:.1f}")
                report.append("")
        
        # Individual query results
        report.append("INDIVIDUAL QUERY RESULTS:")
        for r in self.results:
            report.append(f"\n  Query {r['query_id']}: {r['query'][:60]}...")
            if r["legacy"]["success"] and r["parallel"]["success"]:
                comp = r["comparison"]
                status = "✅ FASTER" if comp["parallel_faster"] else "⚠️ SLOWER"
                report.append(f"    {status} by {abs(comp['latency_diff_seconds']):.2f}s")
            elif not r["legacy"]["success"]:
                report.append(f"    ❌ Legacy failed: {r['legacy'].get('error', 'Unknown')}")
            elif not r["parallel"]["success"]:
                report.append(f"    ❌ Parallel failed: {r['parallel'].get('error', 'Unknown')}")
        
        report.append("\n" + "="*80)
        
        return "\n".join(report)


async def main():
    """Main validation function"""
    print("\n" + "="*80)
    print("RAG PARALLEL PIPELINE - END-TO-END VALIDATION")
    print("="*80 + "\n")
    
    # Sample queries for testing
    test_queries = [
        ("q1", "What is machine learning?"),
        ("q2", "Explain neural networks and deep learning"),
        ("q3", "How does natural language processing work?"),
        ("q4", "What are the applications of artificial intelligence?"),
        ("q5", "Compare supervised and unsupervised learning"),
    ]
    
    validator = PipelineValidator()
    
    try:
        await validator.initialize()
        
        # Test each query
        for query_id, query in test_queries:
            await validator.test_query(query, query_id)
            await asyncio.sleep(1)  # Brief pause between queries
        
        # Generate and print report
        report = validator.generate_report()
        print(report)
        
        # Save report to file
        report_file = Path(__file__).parent.parent / "validation_report.txt"
        with open(report_file, "w") as f:
            f.write(report)
        print(f"\n📄 Report saved to: {report_file}")
        
        # Save detailed results as JSON
        results_file = Path(__file__).parent.parent / "validation_results.json"
        with open(results_file, "w") as f:
            json.dump(validator.results, f, indent=2)
        print(f"📊 Detailed results saved to: {results_file}")
        
    except Exception as e:
        print(f"\n❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        await validator.cleanup()
        print("\n✅ Validation complete!")


if __name__ == "__main__":
    asyncio.run(main())
