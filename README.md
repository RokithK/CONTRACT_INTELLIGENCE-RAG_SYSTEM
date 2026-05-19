# Contract Intelligence Platform Via RAG

A production-style AI-powered Contract Intelligence RAG System designed to query, search, and analyze ~500 non-scanned legal contract PDFs.

## Architecture & Features

- **Semantic Search**: Powered by `sentence-transformers` and `FAISS` for fast and accurate dense retrieval.
- **Cross-Encoder Reranking**: Uses `ms-marco-MiniLM-L-6-v2` to drastically improve retrieval precision.
- **Hybrid Chunking**: Section-based chunking with a fallback to recursive sliding window splitting to maintain legal contexts.
- **Generative AI**: Supports both `OpenAI GPT-4` and local models via `Ollama` (Llama 3, Mistral) with Chain-of-Thought prompting for highly grounded, citation-based answers.
- **Evaluation Framework**: Built-in methods to calculate Precision, Recall, and LLM-as-a-judge Faithfulness.

## Getting Started

### 1. Setup Environment
Install the required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Configure Settings
Check `config.yaml` to configure model names, chunking strategies, and LLM providers.
Make sure your PDFs are in `data/contracts/` (as specified in `raw_data`).

### 3. Build the Vector Index
Run the ingestion pipeline to parse PDFs, clean text, chunk data, embed, and store in FAISS:
```bash
python build_index.py
```
*Note: This might take a while depending on your CPU/GPU and the size of your 500 PDFs.*

### 4. Run the Streamlit Application
Launch the frontend to interact with the system:
```bash
streamlit run app.py
```

### 5. Running Ollama (Local LLM)
If you are using Ollama, ensure the Ollama service is running and the model is pulled:
```bash
ollama run llama3
```

## Directory Structure
- `data/`: Contains raw PDFs, processed data, and the FAISS index.
- `src/ingestion/`: PyMuPDF parser, regex/spaCy cleaner, and hybrid chunker.
- `src/retrieval/`: Embedding model, FAISS DB interface, and Cross-Encoder reranker.
- `src/generation/`: Prompts and LLM client (OpenAI/Ollama).
- `src/evaluation/`: Evaluation metrics (Recall, Precision, Faithfulness).
