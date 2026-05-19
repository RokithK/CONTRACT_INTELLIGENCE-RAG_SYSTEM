import re
import unicodedata

class Cleaner:
    def __init__(self):
        # Additional init for spacy can go here if advanced NLP cleaning is needed
        pass

    def clean_text(self, text: str) -> str:
        """
        Cleans the extracted text by:
        1. Normalizing unicode characters
        2. Removing excessive whitespaces and newlines
        3. Removing boilerplate headers/footers (basic regex)
        """
        if not text:
            return ""

        # Normalize unicode
        text = unicodedata.normalize("NFKD", text)

        # Replace excessive newlines with a single newline
        text = re.sub(r'\n{3,}', '\n\n', text)

        # Replace excessive spaces
        text = re.sub(r' {2,}', ' ', text)

        # Basic boilerplate removal (e.g., Page 1 of 5)
        text = re.sub(r'(?i)page\s+\d+\s+of\s+\d+', '', text)

        return text.strip()
