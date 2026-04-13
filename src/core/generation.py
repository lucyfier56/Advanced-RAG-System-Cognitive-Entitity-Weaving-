"""
Verifiable Generation with Per-Claim Citations and Quality Gates
"""

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from groq import Groq

from .retrieval import RetrievalContext

logger = logging.getLogger(__name__)


@dataclass
class Citation:
    """Citation information"""

    source_id: str
    source_title: str
    source_path: str
    excerpt: str
    confidence: float


@dataclass
class QualityReport:
    """Quality assessment report"""

    groundedness_score: float
    completeness_score: float
    citation_coverage: float
    has_attribution: bool
    passed_quality_gates: bool
    correction_iterations: int
    retrieval_intent: str
    evidence_count: int
    issues: List[str]


@dataclass
class GenerationResult:
    """Generation result with quality assessment"""

    answer: str
    citations: List[Citation]
    quality_report: QualityReport


class LLMClient:
    """Groq client wrapper"""

    def __init__(self, config):
        self.client = Groq(api_key=config.llm.groq_api_key)
        self.model = config.llm.groq_model
        self.max_tokens = config.llm.max_tokens
        self.temperature = config.llm.temperature

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate response using Groq (streaming)"""
        try:
            completion = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_completion_tokens=self.max_tokens,
                top_p=1,
                stream=True,
                stop=None,
            )
            output = ""
            for chunk in completion:
                output += chunk.choices[0].delta.content or ""
            return output
        except Exception as e:
            logger.error(f"LLM generation failed: {e}")
            raise


class PromptBuilder:
    """Builds prompts for verifiable generation"""

    def build_generation_prompt(
        self, query: str, context: RetrievalContext
    ) -> Tuple[str, str]:
        """Build prompt for answer generation with citations"""

        system_prompt = """You are an expert analyst that provides accurate, well-cited answers.

CRITICAL REQUIREMENTS:
1. Use ONLY the provided sources to answer the question
2. Include inline citations [1], [2], etc. for EVERY claim
3. Ensure every sentence has at least one citation
4. If information is not in the sources, say "The provided sources do not contain information about..."
5. Be comprehensive but concise
6. Maintain factual accuracy

Format your response with inline citations like: "The process involves three steps [1]. First, data collection occurs [2]."
"""

        # Build numbered source list
        sources = []
        for i, doc in enumerate(context.documents, 1):
            sources.append(f"[{i}] {doc['title']}\n{doc['content'][:1000]}...")

        sources_text = "\n\n".join(sources)

        user_prompt = f"""Question: {query}

Sources:
{sources_text}

Please provide a comprehensive answer using only the information from the sources above. Include inline citations [1], [2], etc. for every claim."""

        return system_prompt, user_prompt

    def build_evaluation_prompt(
        self, query: str, answer: str, sources: List[Dict]
    ) -> Tuple[str, str]:
        """Build prompt for answer evaluation"""

        system_prompt = """You are an expert fact-checker evaluating answer quality.

Evaluate the answer on these criteria:
1. GROUNDEDNESS: Are all claims supported by the provided sources?
2. COMPLETENESS: Does the answer comprehensively address the question?
3. ATTRIBUTION: Does every claim have proper citations?

Return a JSON response with:
{
    "groundedness_score": 0.0-1.0,
    "completeness_score": 0.0-1.0,
    "citation_coverage": 0.0-1.0,
    "issues": ["list of specific issues found"],
    "unsupported_claims": ["claims not supported by sources"]
}"""

        sources_text = "\n".join(
            [f"[{i + 1}] {s['content'][:500]}..." for i, s in enumerate(sources)]
        )

        user_prompt = f"""Question: {query}

Answer to evaluate:
{answer}

Sources:
{sources_text}

Please evaluate this answer and return the JSON assessment."""

        return system_prompt, user_prompt


class QualityEvaluator:
    """Evaluates answer quality and groundedness"""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.prompt_builder = PromptBuilder()

    def evaluate_groundedness(self, answer: str, sources: List[Dict]) -> float:
        """Evaluate how well the answer is grounded in sources"""
        # Simple lexical overlap approach
        source_text = " ".join([s["content"] for s in sources]).lower()
        answer_words = set(answer.lower().split())
        source_words = set(source_text.split())

        if not answer_words:
            return 0.0

        overlap = len(answer_words.intersection(source_words))
        return min(1.0, overlap / len(answer_words))

    def evaluate_completeness(self, query: str, answer: str) -> float:
        """Evaluate answer completeness"""
        # Simple heuristic based on answer length and question complexity
        query_words = len(query.split())
        answer_words = len(answer.split())

        # Expect roughly 10-20 words per query word for comprehensive answers
        expected_length = query_words * 15
        completeness = min(1.0, answer_words / expected_length)

        return completeness

    def evaluate_citation_coverage(self, answer: str, num_sources: int) -> float:
        """Evaluate citation coverage"""
        if num_sources == 0:
            return 0.0

        # Find all citations in the answer
        citations = re.findall(r"\[(\d+)\]", answer)
        unique_citations = set(citations)

        # Calculate coverage
        sentences = [s.strip() for s in answer.split(".") if s.strip()]
        if not sentences:
            return 0.0

        cited_sentences = sum(1 for s in sentences if re.search(r"\[\d+\]", s))
        coverage = cited_sentences / len(sentences)

        return coverage

    def has_proper_attribution(self, answer: str, num_sources: int) -> bool:
        """Check if answer has proper attribution"""
        if num_sources == 0:
            return False

        # Check if every sentence has at least one citation
        sentences = [s.strip() for s in answer.split(".") if s.strip()]

        for sentence in sentences:
            if not re.search(r"\[\d+\]", sentence):
                return False

        return True

    def comprehensive_evaluate(
        self, query: str, answer: str, sources: List[Dict]
    ) -> Dict[str, Any]:
        """Comprehensive evaluation using LLM"""
        try:
            system_prompt, user_prompt = self.prompt_builder.build_evaluation_prompt(
                query, answer, sources
            )

            evaluation_text = self.llm.generate(system_prompt, user_prompt)
            evaluation = json.loads(evaluation_text)

            return evaluation
        except Exception as e:
            logger.warning(f"LLM evaluation failed, using fallback: {e}")

            # Fallback to simple evaluation
            return {
                "groundedness_score": self.evaluate_groundedness(answer, sources),
                "completeness_score": self.evaluate_completeness(query, answer),
                "citation_coverage": self.evaluate_citation_coverage(
                    answer, len(sources)
                ),
                "issues": [],
                "unsupported_claims": [],
            }


class VerifiableGenerator:
    """Main verifiable generation system"""

    def __init__(self, config):
        self.config = config
        self.llm = LLMClient(config)
        self.prompt_builder = PromptBuilder()
        self.evaluator = QualityEvaluator(self.llm)

    def generate_with_verification(
        self,
        query: str,
        context: RetrievalContext,
        groundedness_threshold: float,
        completeness_threshold: float,
        citation_threshold: float,
    ) -> GenerationResult:
        """Generate answer with quality verification"""

        # Generate initial answer
        system_prompt, user_prompt = self.prompt_builder.build_generation_prompt(
            query, context
        )
        answer = self.llm.generate(system_prompt, user_prompt)

        # Extract citations
        citations = self._extract_citations(answer, context.documents)

        # Evaluate quality
        evaluation = self.evaluator.comprehensive_evaluate(
            query, answer, context.documents
        )

        # Build quality report
        quality_report = QualityReport(
            groundedness_score=evaluation.get("groundedness_score", 0.0),
            completeness_score=evaluation.get("completeness_score", 0.0),
            citation_coverage=evaluation.get("citation_coverage", 0.0),
            has_attribution=self.evaluator.has_proper_attribution(
                answer, len(context.documents)
            ),
            passed_quality_gates=self._check_quality_gates(
                evaluation,
                groundedness_threshold,
                completeness_threshold,
                citation_threshold,
            ),
            correction_iterations=0,
            retrieval_intent=context.intent,
            evidence_count=len(context.documents),
            issues=evaluation.get("issues", []),
        )

        return GenerationResult(
            answer=answer, citations=citations, quality_report=quality_report
        )

    def _extract_citations(self, answer: str, documents: List[Dict]) -> List[Citation]:
        """Extract citations from answer"""
        citations = []
        citation_pattern = r"\[(\d+)\]"

        for match in re.finditer(citation_pattern, answer):
            citation_num = int(match.group(1))
            if 1 <= citation_num <= len(documents):
                doc = documents[citation_num - 1]

                # Find the sentence containing this citation
                sentences = answer.split(".")
                excerpt = ""
                for sentence in sentences:
                    if f"[{citation_num}]" in sentence:
                        excerpt = sentence.strip()
                        break

                citations.append(
                    Citation(
                        source_id=doc["id"],
                        source_title=doc.get("title", ""),
                        source_path=doc.get("metadata", {}).get("path", ""),
                        excerpt=excerpt,
                        confidence=doc.get("score", 0.0),
                    )
                )

        return citations

    def _check_quality_gates(
        self,
        evaluation: Dict,
        groundedness_threshold: float,
        completeness_threshold: float,
        citation_threshold: float,
    ) -> bool:
        """Check if answer passes quality gates"""
        return (
            evaluation.get("groundedness_score", 0.0) >= groundedness_threshold
            and evaluation.get("completeness_score", 0.0) >= completeness_threshold
            and evaluation.get("citation_coverage", 0.0) >= citation_threshold
        )
