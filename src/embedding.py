import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings

load_dotenv()


def get_embedding_model(model_name: str) -> OpenAIEmbeddings:
    """Return an OpenAI embeddings model."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY environment variable is not set.")
    return OpenAIEmbeddings(model=model_name, openai_api_key=api_key)