import fitz  # PyMuPDF
from typing import Dict, Any
import os
from src.utils.logger import get_logger

logger = get_logger(__name__)

class DocumentParser:
    def __init__(self):
        pass

    def parse_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Parses a PDF file and extracts text page by page.
        Returns a dictionary containing document metadata and extracted text.
        """
        try:
            doc = fitz.open(file_path)
            pages = []
            full_text = ""
            
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                text = page.get_text("text")
                pages.append({
                    "page_num": page_num + 1,
                    "text": text
                })
                full_text += text + "\n"
                
            return {
                "doc_id": os.path.basename(file_path),
                "title": doc.metadata.get("title", os.path.basename(file_path)),
                "total_pages": len(doc),
                "full_text": full_text,
                "pages": pages
            }
        except Exception as e:
            logger.error(f"Error parsing PDF {file_path}: {e}")
            return None
