from typing import List

from langchain_classic.retrievers import EnsembleRetriever, MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.language_models import BaseLLM


def get_retriever(vector_db: FAISS, llm: BaseLLM, chunks: List[Document], k: int = 3) -> EnsembleRetriever:
    """Combine FAISS and BM25 search."""

    vector_retriever = vector_db.as_retriever(search_kwargs={"k": k})
    keyword_retriever = BM25Retriever.from_documents(chunks)
    keyword_retriever.k = k

    ensemble_retriever = EnsembleRetriever(
        retrievers=[vector_retriever, keyword_retriever],
        weights=[0.7, 0.3]
    )

    return ensemble_retriever


def get_multi_query_retriever(vector_db: FAISS, llm: BaseLLM) -> MultiQueryRetriever:
    """Retrieve using LLM-generated query variations."""
    return MultiQueryRetriever.from_llm(
        retriever=vector_db.as_retriever(),
        llm=llm
    )