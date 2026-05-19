import yaml
import os
import glob
from tqdm import tqdm
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

from src.ingestion.document_parser import DocumentParser
from src.ingestion.cleaner import Cleaner
from src.ingestion.chunker import Chunker
from src.retrieval.embedder import Embedder
from src.retrieval.vector_db import VectorDB
from src.utils.logger import get_logger

logger = get_logger(__name__)

def main():
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)

    raw_data_dir = config['paths']['raw_data']
    faiss_index_path = config['paths']['faiss_index']
    metadata_path = config['paths']['metadata_store']

    # Initialize components
    parser = DocumentParser()
    cleaner = Cleaner()
    chunker = Chunker(
        chunk_size=config['chunking']['chunk_size'],
        chunk_overlap=config['chunking']['chunk_overlap'],
        section_based=config['chunking']['section_based']
    )
    embedder = Embedder(model_name=config['embeddings']['model_name'], device=config['embeddings']['device'])
    vector_db = VectorDB(index_path=faiss_index_path, metadata_path=metadata_path)

    pdf_files = glob.glob(os.path.join(raw_data_dir, "*.pdf"))
    logger.info(f"Found {len(pdf_files)} PDF files in {raw_data_dir}")

    all_chunks = []
    
    for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
        # 1. Parse
        parsed_doc = parser.parse_pdf(pdf_file)
        if not parsed_doc:
            continue
            
        # 2. Clean
        cleaned_text = cleaner.clean_text(parsed_doc['full_text'])
        
        # 3. Chunk
        # Using basic document-level metadata for each chunk
        metadata_base = {
            "doc_id": parsed_doc["doc_id"],
            "title": parsed_doc["title"],
        }
        
        chunks_with_meta = chunker.chunk_document(cleaned_text, metadata_base)
        all_chunks.extend(chunks_with_meta)

    if not all_chunks:
        logger.warning("No chunks generated. Exiting.")
        return

    logger.info(f"Generated {len(all_chunks)} total chunks.")

    # 4. Embed
    texts_to_embed = [chunk["text"] for chunk in all_chunks]
    logger.info("Generating embeddings (this may take a while)...")
    embeddings = embedder.embed_texts(texts_to_embed)

    # 5. Store
    logger.info("Adding to Vector DB...")
    vector_db.add_documents(embeddings, all_chunks)
    vector_db.save()
    logger.info("Indexing complete!")

if __name__ == "__main__":
    main()
