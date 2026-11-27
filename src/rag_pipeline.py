import re
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from typing import List
from langchain_core.documents import Document


def describe_source(doc: Document) -> str:
    """Return the file name of a chunk, with its page number if known."""
    name = doc.metadata.get("source", "Unknown")
    page = doc.metadata.get("page")
    return f"{name}, page {page}" if page else name

def format_docs_with_id(docs):
    """Number each document so the model can cite it."""
    return "\n\n".join(
        f"Source [{i+1}]: {doc.page_content}\nMetadata: {describe_source(doc)}"
        for i, doc in enumerate(docs)
    )

def list_cited_sources(answer: str, docs: List[Document]) -> List[str]:
    """List cited sources, grouping the citation numbers that share a page."""
    cited = {
        int(number)
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
        for number in group.split(",")
    }
    grouped = {}
    for number in sorted(cited):
        if 1 <= number <= len(docs):
            source = describe_source(docs[number - 1])
            grouped.setdefault(source, []).append(str(number))
    return [
        f"[{', '.join(numbers)}] {source}"
        for source, numbers in grouped.items()
    ]

def get_rag_chain(llm, retriever, prompt_text):
    prompt = ChatPromptTemplate.from_template(prompt_text)

    
    rag_chain_from_docs = (
        RunnablePassthrough.assign(context=(lambda x: format_docs_with_id(x["context"])))
        | prompt
        | llm
        | StrOutputParser()
    )

    full_chain = RunnableParallel({
        "context": retriever,
        "question": RunnablePassthrough()
    }).assign(answer=rag_chain_from_docs)

    return full_chain

def generate_answer(chain, query: str) -> str:
    """Run the chain, returning an error message on failure."""
    try:
        return chain.invoke(query)
    except Exception as e:
        return f"Error generating answer: {str(e)}"