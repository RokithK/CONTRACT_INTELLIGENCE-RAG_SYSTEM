from sentence_transformers import CrossEncoder
from typing import List, Dict, Any
from src.utils.logger import get_logger

logger = get_logger(__name__)

class Reranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", device: str = "cpu"):
        logger.info(f"Loading reranker model: {model_name} on {device}")
        self.model = CrossEncoder(model_name, device=device)

    def rerank(self, query: str, retrieved_docs: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
        """
        Reranks the retrieved documents based on their relevance to the query using a Cross-Encoder.
        """
        if not retrieved_docs:
            return []

        # Create pairs of (query, doc_text)
        pairs = [[query, doc["text"]] for doc in retrieved_docs]
        
        # Predict scores
        scores = self.model.predict(pairs)
        
        # Add scores to docs and sort
        for i, doc in enumerate(retrieved_docs):
            doc["rerank_score"] = float(scores[i])
            
        # Sort in descending order (higher score means more relevant for cross-encoders)
        reranked_docs = sorted(retrieved_docs, key=lambda x: x["rerank_score"], reverse=True)
        
        return reranked_docs[:top_n]
