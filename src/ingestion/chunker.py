import re
from typing import List, Dict, Any
from src.utils.logger import get_logger

logger = get_logger(__name__)

class Chunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, section_based: bool = True):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.section_based = section_based

    def recursive_chunk(self, text: str) -> List[str]:
        """
        Recursively splits text into chunks using sliding window overlap.
        """
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = " ".join(words[i:i + self.chunk_size])
            chunks.append(chunk)
            i += self.chunk_size - self.chunk_overlap
        return chunks

    def chunk_document(self, cleaned_text: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Splits a document into chunks. Uses a hybrid approach:
        First attempts to split by sections (e.g., Article 1, Section 1),
        then falls back to recursive chunking for large sections.
        """
        chunks_with_metadata = []
        
        if self.section_based:
            # Basic regex to find sections like "Article 1", "Section 1.1", etc.
            # This is a naive implementation; complex contracts might need better regex
            sections = re.split(r'\n(?=(?:Article|Section|Clause)\s+\d+)', cleaned_text, flags=re.IGNORECASE)
            
            for section in sections:
                if len(section.split()) > self.chunk_size:
                    # Fallback to recursive chunking
                    sub_chunks = self.recursive_chunk(section)
                    for sc in sub_chunks:
                        chunk_meta = metadata.copy()
                        chunk_meta["text"] = sc
                        chunks_with_metadata.append(chunk_meta)
                else:
                    if section.strip():
                        chunk_meta = metadata.copy()
                        chunk_meta["text"] = section.strip()
                        chunks_with_metadata.append(chunk_meta)
        else:
            raw_chunks = self.recursive_chunk(cleaned_text)
            for rc in raw_chunks:
                chunk_meta = metadata.copy()
                chunk_meta["text"] = rc
                chunks_with_metadata.append(chunk_meta)

        return chunks_with_metadata
