import faiss
import numpy as np
import json
import os
from typing import List, Dict, Any, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)

class VectorDB:
    def __init__(self, index_path: str, metadata_path: str, embedding_dim: int = 384):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.embedding_dim = embedding_dim
        
        self.index = None
        self.metadata_store = []

        self._load_or_create_index()

    def _load_or_create_index(self):
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            logger.info("Loading existing FAISS index and metadata...")
            self.index = faiss.read_index(self.index_path)
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata_store = json.load(f)
        else:
            logger.info("Creating new FAISS index...")
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.metadata_store = []

    def add_documents(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
        """
        Adds embeddings and corresponding metadata to the vector store.
        """
        if len(embeddings) != len(metadata):
            raise ValueError("Number of embeddings must match number of metadata entries.")
        
        self.index.add(embeddings)
        self.metadata_store.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Searches the FAISS index for the most similar vectors.
        Returns a list of metadata dictionaries corresponding to the closest matches.
        """
        if self.index.ntotal == 0:
            logger.warning("Search called on an empty index.")
            return []

        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1 and idx < len(self.metadata_store):
                meta = self.metadata_store[idx].copy()
                meta["score"] = float(dist)
                results.append(meta)
                
        return results

    def save(self):
        """
        Saves the FAISS index and metadata to disk.
        """
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata_store, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved FAISS index with {self.index.ntotal} vectors to {self.index_path}")
