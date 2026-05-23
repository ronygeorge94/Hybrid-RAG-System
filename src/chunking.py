from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List


def chunk_documents(raw_docs: List[Document], chunk_size: int, chunk_overlap: int) -> List[Document]:
    """
    Split documents into smaller chunks using recursive character splitting.

    Args:
        raw_docs: List of Document objects to be chunked.
        chunk_size: Maximum size of each chunk in characters.
        chunk_overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        List of chunked Document objects.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    final_chunks = splitter.split_documents(raw_docs)

    return final_chunks