import os
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document

def load_pdf(file_path: Path) -> list[tuple[int, str]]:
    """Extract the text of each PDF page with its page number."""
    pages = []
    try:
        reader = PdfReader(str(file_path))
        for number, page in enumerate(reader.pages, start=1):
            content = page.extract_text()
            if content:
                pages.append((number, content))
    except Exception as e:
        print(f"Error reading PDF {file_path}: {e}")
    return pages

def load_txt(file_path: Path) -> str:
    """Read a text file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading TXT {file_path}: {e}")
        return ""

def ingest_data(directory_path: str, allowed_extensions: list = [".pdf", ".txt"]) -> list[Document]:
    """Load allowed files from a directory as documents."""
    documents = []
    path = Path(directory_path)
    
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    
    print(f"Scanning directory: {directory_path}")
    file_count = 0

    for file_path in path.iterdir():
        if file_path.is_dir() or file_path.suffix.lower() not in allowed_extensions:
            continue
            
        pages = []
        if file_path.suffix.lower() == ".pdf":
            pages = load_pdf(file_path)
        elif file_path.suffix.lower() == ".txt":
            pages = [(None, load_txt(file_path))]

        file_documents = [
            Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "full_path": str(file_path),
                    "page": number
                }
            )
            for number, content in pages
            if content.strip()
        ]

        if file_documents:
            documents.extend(file_documents)
            file_count += 1

    print(f"Successfully ingested {file_count} files.")
    return documents