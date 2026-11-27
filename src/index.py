import os
from typing import List, Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

def create_or_update_index(chunks: List[Document], embedding_model, index_path: str):
    """Build a FAISS index from chunks and save it."""
    vector_store = FAISS.from_documents(chunks, embedding_model)

    vector_store.save_local(index_path)
    print(f"Index successfully saved to: {index_path}")
    return vector_store

def load_local_index(index_path: str, embedding_model):
    """Load a saved FAISS index."""
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"No index found at {index_path}")
        
    return FAISS.load_local(
        index_path, 
        embedding_model, 
        allow_dangerous_deserialization=True
    )