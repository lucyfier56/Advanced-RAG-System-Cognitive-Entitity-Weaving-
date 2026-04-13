"""
Input validation and sanitization for security
"""
import re
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class InputValidator:
    """Validates and sanitizes user inputs"""
    
    def __init__(self):
        # Patterns for detecting potential prompt injection
        self.injection_patterns = [
            r"ignore\s+previous\s+instructions",
            r"system\s+prompt",
            r"you\s+are\s+now",
            r"forget\s+everything",
            r"new\s+instructions",
            r"override\s+your",
            r"disregard\s+the\s+above",
            r"act\s+as\s+if",
            r"pretend\s+to\s+be",
            r"roleplay\s+as",
            r"simulate\s+being",
            r"behave\s+like",
        ]
        
        # Patterns for detecting data exfiltration attempts
        self.exfiltration_patterns = [
            r"show\s+me\s+all",
            r"list\s+all\s+files",
            r"dump\s+database",
            r"export\s+data",
            r"reveal\s+secrets",
            r"show\s+configuration",
            r"display\s+system\s+info",
        ]
        
        # Maximum allowed query length
        self.max_query_length = 1000
    
    def validate_and_sanitize(self, query: str) -> Optional[str]:
        """Validate and sanitize user query"""
        if not query or not isinstance(query, str):
            logger.warning("Empty or invalid query received")
            return None
        
        # Check length
        if len(query) > self.max_query_length:
            logger.warning(f"Query too long: {len(query)} characters")
            return None
        
        # Check for prompt injection
        if self._detect_prompt_injection(query):
            logger.warning("Potential prompt injection detected")
            return None
        
        # Check for data exfiltration attempts
        if self._detect_exfiltration_attempt(query):
            logger.warning("Potential data exfiltration attempt detected")
            return None
        
        # Basic sanitization
        sanitized = self._sanitize_query(query)
        
        return sanitized
    
    def _detect_prompt_injection(self, query: str) -> bool:
        """Detect potential prompt injection attempts"""
        query_lower = query.lower()
        
        for pattern in self.injection_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                logger.warning(f"Injection pattern detected: {pattern}")
                return True
        
        return False
    
    def _detect_exfiltration_attempt(self, query: str) -> bool:
        """Detect potential data exfiltration attempts"""
        query_lower = query.lower()
        
        for pattern in self.exfiltration_patterns:
            if re.search(pattern, query_lower, re.IGNORECASE):
                logger.warning(f"Exfiltration pattern detected: {pattern}")
                return True
        
        return False
    
    def _sanitize_query(self, query: str) -> str:
        """Basic query sanitization"""
        # Remove excessive whitespace
        sanitized = re.sub(r'\s+', ' ', query.strip())
        
        # Remove potentially dangerous characters
        sanitized = re.sub(r'[<>{}]', '', sanitized)
        
        # Limit special characters
        sanitized = re.sub(r'[^\w\s\-.,?!()\'"]', '', sanitized)
        
        return sanitized