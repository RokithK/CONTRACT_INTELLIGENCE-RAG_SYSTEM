from typing import List, Dict, Any
from src.generation.llm_client import LLMClient
from src.generation.prompts import EVALUATION_FAITHFULNESS_PROMPT

class Evaluator:
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def calculate_recall_at_k(self, retrieved_docs: List[Dict[str, Any]], ground_truth_doc_ids: List[str], k: int) -> float:
        """
        Calculates Recall@K: Proportion of relevant documents retrieved in the top K.
        """
        retrieved_ids = [doc.get("doc_id") for doc in retrieved_docs[:k]]
        relevant_retrieved = set(retrieved_ids).intersection(set(ground_truth_doc_ids))
        if not ground_truth_doc_ids:
            return 0.0
        return len(relevant_retrieved) / len(ground_truth_doc_ids)

    def calculate_precision_at_k(self, retrieved_docs: List[Dict[str, Any]], ground_truth_doc_ids: List[str], k: int) -> float:
        """
        Calculates Precision@K: Proportion of retrieved documents in the top K that are relevant.
        """
        retrieved_ids = [doc.get("doc_id") for doc in retrieved_docs[:k]]
        relevant_retrieved = set(retrieved_ids).intersection(set(ground_truth_doc_ids))
        if k == 0:
            return 0.0
        return len(relevant_retrieved) / k

    def evaluate_faithfulness(self, query: str, context: str, answer: str) -> bool:
        """
        Uses the LLM as a judge to determine if the generated answer is faithful to the context.
        """
        prompt = EVALUATION_FAITHFULNESS_PROMPT.format(query=query, context=context, answer=answer)
        
        # We can use the existing LLM client to evaluate
        # Bypassing the standard COT prompt
        if self.llm_client.provider == "groq":
            response = self.llm_client.client.chat.completions.create(
                model=self.llm_client.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0
            )
            result = response.choices[0].message.content.strip().upper()
        else:
             import requests
             payload = {
                "model": self.llm_client.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0.0}
             }
             response = requests.post(self.llm_client.ollama_url, json=payload)
             result = response.json().get("response", "").strip().upper() if response.status_code == 200 else "NO"
             
        return "YES" in result
