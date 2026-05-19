from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np
from src.utils.logger import get_logger

logger = get_logger(__name__)

class Embedder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        logger.info(f"Loading embedding model: {model_name} on {device}")
        self.model = SentenceTransformer(model_name, device=device)

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Converts a list of strings into dense vectors.
        """
        logger.debug(f"Embedding {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """
        Converts a single query string into a dense vector.
        """
        return self.model.encode([query], convert_to_numpy=True)
