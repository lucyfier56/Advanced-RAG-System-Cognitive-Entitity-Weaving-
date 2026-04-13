"""Document parsing for ingestion pipeline"""
import logging
from typing import List
from src.ingestion.models import (
    RawDocument, ParsedDocument, DocumentStructure, Section
)

logger = logging.getLogger(__name__)


class DocumentParser:
    """Base document parser"""
    
    def parse(self, raw_doc: RawDocument) -> ParsedDocument:
        """Parse raw document into structured format"""
        try:
            # Select parser based on format
            if raw_doc.format == "txt":
                return self._parse_text(raw_doc)
            else:
                logger.warning(f"Unsupported format {raw_doc.format}, treating as text")
                return self._parse_text(raw_doc)
        except Exception as e:
            logger.error(f"Error parsing document {raw_doc.id}: {e}")
            raise
    
    def _parse_text(self, raw_doc: RawDocument) -> ParsedDocument:
        """Parse plain text document"""
        # Extract structure
        structure = self._extract_structure(raw_doc.content)
        
        return ParsedDocument(
            id=raw_doc.id,
            title=raw_doc.title,
            content=raw_doc.content,
            structure=structure,
            metadata=raw_doc.metadata
        )
    
    def _extract_structure(self, content: str) -> DocumentStructure:
        """Extract document structure (sections, headings)"""
        sections = []
        headings = []
        
        lines = content.split('\n')
        current_section = []
        current_title = None
        position = 0
        
        for line in lines:
            stripped = line.strip()
            
            # Simple heuristic: lines that are short and followed by blank line are headings
            if stripped and len(stripped) < 100 and stripped.isupper():
                # Save previous section
                if current_section:
                    sections.append(Section(
                        title=current_title or "Introduction",
                        content='\n'.join(current_section),
                        level=1,
                        position=position
                    ))
                    position += 1
                
                # Start new section
                current_title = stripped
                headings.append(stripped)
                current_section = []
            else:
                current_section.append(line)
        
        # Add final section
        if current_section:
            sections.append(Section(
                title=current_title or "Main Content",
                content='\n'.join(current_section),
                level=1,
                position=position
            ))
        
        return DocumentStructure(
            sections=sections,
            headings=headings,
            has_toc=False
        )
