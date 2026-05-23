import re
import unicodedata

def clean_text(text: str) -> str:
    """Normalize and clean text with standard preprocessing steps."""
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"Confidential - Internal Use Only", "", text, flags=re.IGNORECASE)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r' +', ' ', text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in ["\n", "\t"])

    return text.strip()

def process_documents(documents):
    """
    Iterates through LangChain document objects and cleans the page_content.
    """
    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
    return documents