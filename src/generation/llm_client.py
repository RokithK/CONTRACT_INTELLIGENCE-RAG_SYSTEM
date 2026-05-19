import requests
import json
from groq import Groq
from src.generation.prompts import COT_PROMPT_TEMPLATE
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Supported Groq models for reference:
# llama-3.3-70b-versatile, llama-3.1-8b-instant, mixtral-8x7b-32768, gemma2-9b-it

class LLMClient:
    def __init__(self, provider: str = "groq", model_name: str = "llama-3.3-70b-versatile", temperature: float = 0.1):
        self.provider = provider
        self.model_name = model_name
        self.temperature = temperature

        if self.provider == "groq":
            # Reads GROQ_API_KEY automatically from environment / .env
            self.client = Groq()
        elif self.provider == "ollama":
            self.ollama_url = "http://localhost:11434/api/generate"
        else:
            raise ValueError(f"Unsupported provider: '{provider}'. Choose 'groq' or 'ollama'.")

    def generate_answer(self, query: str, retrieved_docs: list) -> str:
        # Construct context string with source citations
        context_parts = []
        for doc in retrieved_docs:
            source = doc.get("title", doc.get("doc_id", "Unknown Document"))
            page = doc.get("page_num", "Unknown Page")
            text = doc.get("text", "")
            context_parts.append(f"--- Source: {source}, Page: {page} ---\n{text}")

        context_str = "\n\n".join(context_parts)
        prompt = COT_PROMPT_TEMPLATE.format(context=context_str, query=query)

        logger.info(f"Generating answer using {self.provider} ({self.model_name})")

        if self.provider == "groq":
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful and precise legal AI assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature
            )
            return response.choices[0].message.content

        elif self.provider == "ollama":
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": self.temperature
                }
            }
            response = requests.post(self.ollama_url, json=payload)
            if response.status_code == 200:
                return response.json().get("response", "")
            else:
                logger.error(f"Ollama API error: {response.text}")
                return "Error generating response from Ollama."
