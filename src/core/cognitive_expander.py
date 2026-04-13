"""
Cognitive Expander: LLM-based query enrichment
"""
import json
import logging
from typing import Optional

from .data_models import EntityExpansion, ExpandedQuery
from .generation import LLMClient

logger = logging.getLogger(__name__)


class CognitiveExpander:
    """Use LLM reasoning to enrich query with discovered context"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
    
    async def expand_query(
        self,
        original_query: str,
        entity_expansion: EntityExpansion
    ) -> ExpandedQuery:
        """
        Enrich query using LLM reasoning over entity expansion.
        
        Args:
            original_query: Original user query
            entity_expansion: Results from graph expansion
            
        Returns:
            ExpandedQuery with enriched terms and context
        """
        try:
            # Build expansion prompt
            prompt = self._build_expansion_prompt(original_query, entity_expansion)
            
            llm_response = self.llm.generate(
                system_prompt="You are an expert at query expansion and information retrieval.",
                user_prompt=prompt
            )
            
            expansion_result = self._parse_expansion_json(llm_response)
            
            return ExpandedQuery(
                original=original_query,
                expanded=expansion_result["expanded_query"],
                added_terms=expansion_result["added_terms"],
                entity_expansion=entity_expansion,
                reasoning=expansion_result.get("reasoning")
            )
            
        except Exception as e:
            logger.error(f"Cognitive expansion failed: {e}")
            return self._fallback_expansion(original_query, entity_expansion)
    
    def _build_expansion_prompt(self, query: str, expansion: EntityExpansion) -> str:
        """Build expansion prompt with entity context"""
        # Build context from expansion
        context_parts = []
        
        if expansion.resolved_entities:
            entities_str = ", ".join([e["name"] for e in expansion.resolved_entities[:5]])
            context_parts.append(f"Entities: {entities_str}")
        
        if expansion.aliases:
            aliases_str = ", ".join([a["name"] for a in expansion.aliases[:5]])
            context_parts.append(f"Aliases: {aliases_str}")
        
        if expansion.synonyms:
            synonyms_str = ", ".join([s["name"] for s in expansion.synonyms[:5]])
            context_parts.append(f"Synonyms: {synonyms_str}")
        
        if expansion.related_entities:
            related_str = ", ".join([r["name"] for r in expansion.related_entities[:5]])
            context_parts.append(f"Related: {related_str}")
        
        context = "\n".join(context_parts) if context_parts else "No additional context"
        
        return f"""Expand the following query using the discovered context.

Original Query: {query}

Discovered Context:
{context}

Generate an expanded query that incorporates relevant context while preserving the original intent.

Return JSON:
{{
    "expanded_query": "the expanded query string",
    "added_terms": ["term1", "term2", ...],
    "reasoning": "brief explanation of expansion"
}}

Rules:
- Preserve the original query intent
- Add relevant terms from context
- Keep expansion natural and readable
- Don't over-expand (max 2-3x original length)
"""
    
    def _parse_expansion_json(self, llm_response: str) -> dict:
        """Parse LLM JSON response"""
        try:
            response = llm_response.strip()
            
            # Handle markdown code blocks
            if response.startswith("```"):
                lines = response.split("\n")
                response = "\n".join(lines[1:-1]) if len(lines) > 2 else response
            
            result = json.loads(response)
            
            # Validate required fields
            if "expanded_query" not in result:
                raise ValueError("Missing 'expanded_query' field")
            if "added_terms" not in result:
                result["added_terms"] = []
            
            return result
            
        except (json.JSONDecodeError, ValueError) as e:
            logger.error(f"Failed to parse expansion JSON: {e}")
            raise
    
    def _fallback_expansion(self, original_query: str, expansion: EntityExpansion) -> ExpandedQuery:
        """Fallback: append entity names to original query"""
        logger.info("Using fallback expansion")
        
        added_terms = []
        
        # Add resolved entity names
        for entity in expansion.resolved_entities[:3]:
            if entity["name"].lower() not in original_query.lower():
                added_terms.append(entity["name"])
        
        # Add some aliases
        for alias in expansion.aliases[:2]:
            if alias["name"].lower() not in original_query.lower():
                added_terms.append(alias["name"])
        
        expanded = original_query
        if added_terms:
            expanded = f"{original_query} {' '.join(added_terms)}"
        
        return ExpandedQuery(
            original=original_query,
            expanded=expanded,
            added_terms=added_terms,
            entity_expansion=expansion,
            reasoning="Fallback: appended entity names"
        )
