from typing import List

from langchain_classic.retrievers import EnsembleRetriever, MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM


def get_retriever(vector_db: FAISS, llm: BaseLLM, chunks: List[Document], k: int = 3) -> EnsembleRetriever:
    """
    Create a hybrid retriever combining vector search (semantic) with BM25 (keyword-based).
    
    Args:
        vector_db: FAISS vector database containing embedded documents.
        llm: Language model instance for future enhancements.
        chunks: List of document chunks for BM25 keyword index.
        k: Number of top documents to retrieve from each retriever.

    Returns:
        EnsembleRetriever combining vector and keyword search with weights [0.7, 0.3].
    """

    vector_retriever = vector_db.as_retriever(search_kwargs={"k": k})
    keyword_retriever = BM25Retriever.from_documents(chunks)
    keyword_retriever.k = k

    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        weights=[0.7, 0.3]
    )

    return ensemble_retriever


def get_multi_query_retriever(vector_db: FAISS, llm: BaseLLM) -> MultiQueryRetriever:
    """
    Create a multi-query retriever that generates multiple query variations for improved recall.
    
    Args:
        vector_db: FAISS vector database for document retrieval.
        llm: Language model used to generate query variations.

    Returns:
        MultiQueryRetriever for improved document retrieval.
    return MultiQueryRetriever.from_llm(
        retriever=vector_db.as_retriever(),
        llm=llm
    )