"""
Parallel LLM Executor: Process documents independently with parallel LLM calls
"""
import asyncio
import json
import logging
from typing import List

from .data_models import RankedList, StructuredOutput
from .generation import LLMClient

logger = logging.getLogger(__name__)


class ParallelLLMExecutor:
    """Process top-K documents independently with parallel LLM calls producing structured JSON"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
    
    async def process_documents(
        self,
        query: str,
        ranked_list: RankedList,
        top_k: int,
        max_concurrency: int = 5,
        timeout_seconds: float = 30.0
    ) -> List[StructuredOutput]:
        """
        Process top-K documents in parallel.
        
        Args:
            query: User query
            ranked_list: Unified ranked list from RRF
            top_k: Number of documents to process
            max_concurrency: Maximum parallel LLM calls
            timeout_seconds: Timeout per LLM call
            
        Returns:
            List of StructuredOutput objects
        """
        # Select top-K documents
        top_docs = ranked_list.get_top_k(top_k)
        
        if not top_docs:
            logger.warning("No documents to process")
            return []
        
        logger.info(f"Processing {len(top_docs)} documents in parallel (max concurrency: {max_concurrency})")
        
        # Create semaphore for concurrency control
        semaphore = asyncio.Semaphore(max_concurrency)
        
        # Create tasks for parallel execution
        tasks = [
            self._process_single_document(query, doc, semaphore, timeout_seconds)
            for doc in top_docs
        ]
        
        # Execute all tasks in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter successful results
        structured_outputs = []
        success_count = 0
        failure_count = 0
        
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"LLM call failed for doc {top_docs[i].id}: {result}")
                failure_count += 1
                continue
            
            if self._validate_structured_output(result):
                structured_outputs.append(result)
                success_count += 1
            else:
                logger.error(f"Invalid output structure for doc {top_docs[i].id}")
                failure_count += 1
        
        logger.info(f"Parallel processing complete: {success_count} succeeded, {failure_count} failed")
        
        return structured_outputs
    
    async def _process_single_document(
        self,
        query: str,
        doc,
        semaphore: asyncio.Semaphore,
        timeout: float
    ) -> StructuredOutput:
        """Process a single document with LLM"""
        async with semaphore:
            prompt = self._build_single_doc_prompt(query, doc)
            
            try:
                # Call LLM with timeout
                llm_response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self.llm.generate,
                        "You are analyzing a document to answer a query.",
                        prompt
                    ),
                    timeout=timeout
                )
                
                output = self._parse_json(llm_response)
                
                return StructuredOutput(
                    answer=output["answer"],
                    claims=output["claims"],
                    citations=output["citations"],
                    confidence=float(output["confidence"]),
                    source_document_id=doc.id
                )
                
            except asyncio.TimeoutError:
                logger.error(f"Timeout processing doc {doc.id}")
                raise
            except Exception as e:
                logger.error(f"Error processing doc {doc.id}: {e}")
                raise
    
    def _build_single_doc_prompt(self, query: str, doc) -> str:
        """Build prompt for single document processing"""
        return f"""You are analyzing a single document to answer a query.

Query: {query}

Document:
Title: {doc.title}
Content: {doc.content[:2000]}...

Provide a structured JSON response:
{{
    "answer": "Your answer based on this document",
    "claims": ["claim 1", "claim 2", ...],
    "citations": ["excerpt 1", "excerpt 2", ...],
    "confidence": 0.0-1.0
}}

Rules:
- Only use information from this document
- List specific claims separately
- Include exact excerpts as citations
- Rate your confidence honestly (0.0 = no confidence, 1.0 = very confident)
- If document doesn't answer the query, set confidence to 0.0
"""
    
    def _parse_json(self, llm_response: str) -> dict:
        """Parse JSON from LLM response"""
        try:
            response = llm_response.strip()
            
            # Handle markdown code blocks
            if response.startswith("```"):
                lines = response.split("\n")
                response = "\n".join(lines[1:-1]) if len(lines) > 2 else response
            
            return json.loads(response)
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON: {e}")
            raise
    
    def _validate_structured_output(self, output: StructuredOutput) -> bool:
        """Validate structured output"""
        try:
            # StructuredOutput.__post_init__ already validates
            return True
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            return False
