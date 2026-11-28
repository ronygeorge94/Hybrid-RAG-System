import os
from src.chunking import chunk_documents
from src.config_loader import load_config
from src.embedding import get_embedding_model
from src.index import create_or_update_index, load_local_index
from src.ingest import ingest_data
from src.llm import get_llm
from src.rag_pipeline import get_rag_chain
from src.retriever import get_retriever
from src.utils import load_prompt_text


def build_rag_chain():
    """Load the config and assemble the RAG chain, building the index if missing."""
    config = load_config()

    print("Initializing models...")
    embed_model = get_embedding_model(config.embedding.model_name)
    llm = get_llm(
        provider=config.llm.provider,
        model_name=config.llm.model_name,
        temperature=config.llm.temperature
    )

    print("Processing documents...")
    raw_docs = ingest_data(config.paths.raw_data_dir, config.ingestion.allowed_extensions)
    chunks = chunk_documents(
        raw_docs,
        chunk_size=config.chunking.size,
        chunk_overlap=config.chunking.overlap
    )

    vdb_path = config.paths.vector_store_dir
    if os.path.exists(os.path.join(vdb_path, "index.faiss")):
        print("Loading existing vector index...")
        vector_db = load_local_index(vdb_path, embed_model)
    else:
        print("Building knowledge base...")
        vector_db = create_or_update_index(chunks, embed_model, vdb_path)

    print("Setting up retrieval and prompts...")
    retriever = get_retriever(vector_db, llm, chunks, k=3)
    prompt_template = load_prompt_text(config.paths.prompt_file)
    return get_rag_chain(llm, retriever, prompt_template)
