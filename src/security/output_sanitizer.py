"""
Output sanitization and PII redaction
"""
import re
import logging

logger = logging.getLogger(__name__)


class OutputSanitizer:
    """Sanitizes outputs and redacts PII"""
    
    def __init__(self):
        # PII patterns
        self.pii_patterns = {
            'ssn': r'\b\d{3}[-.]?\d{2}[-.]?\d{4}\b',
            'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',
            'email': r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            'credit_card': r'\b\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}\b',
            'ip_address': r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'
        }
        
        # Sensitive information patterns
        self.sensitive_patterns = {
            'api_key': r'\b[A-Za-z0-9]{32,}\b',
            'password': r'password[:\s=]+[^\s]+',
            'token': r'token[:\s=]+[^\s]+',
            'secret': r'secret[:\s=]+[^\s]+'
        }
    
    def sanitize(self, text: str) -> str:
        """Sanitize output text"""
        if not text:
            return text
        
        sanitized = text
        
        # Redact PII
        sanitized = self._redact_pii(sanitized)
        
        # Redact sensitive information
        sanitized = self._redact_sensitive_info(sanitized)
        
        # Remove potential script injections
        sanitized = self._remove_script_injections(sanitized)
        
        return sanitized
    
    def _redact_pii(self, text: str) -> str:
        """Redact personally identifiable information"""
        for pii_type, pattern in self.pii_patterns.items():
            text = re.sub(pattern, f'[REDACTED_{pii_type.upper()}]', text, flags=re.IGNORECASE)
        
        return text
    
    def _redact_sensitive_info(self, text: str) -> str:
        """Redact sensitive information"""
        for info_type, pattern in self.sensitive_patterns.items():
            text = re.sub(pattern, f'[REDACTED_{info_type.upper()}]', text, flags=re.IGNORECASE)
        
        return text
    
    def _remove_script_injections(self, text: str) -> str:
        """Remove potential script injections"""
        # Remove HTML/JavaScript tags
        text = re.sub(r'<[^>]*>', '', text)
        
        # Remove JavaScript event handlers
        text = re.sub(r'on\w+\s*=\s*["\'][^"\']*["\']', '', text, flags=re.IGNORECASE)
        
        # Remove script tags
        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.IGNORECASE | re.DOTALL)
        
        return text