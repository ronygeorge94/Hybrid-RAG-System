from src.rag_pipeline import generate_answer, list_cited_sources
from src.bootstrap import build_rag_chain


def main() -> None:
    """Run the interactive question loop."""
    rag_chain = build_rag_chain()

    while True:
        query: str = input("\nUser Query: ")
        
        if query.lower() in ["exit", "quit"]:
            break
            
        if not query.strip():
            continue

        print("Searching and generating answer...")
        result = generate_answer(rag_chain, query)
        answer = result["answer"]
        sources = result["context"]

        print(f"\nAssistant: {answer}")

        cited_sources = list_cited_sources(answer, sources)
        if cited_sources:
            print("\nSOURCES USED:")
            print("\n".join(cited_sources))

if __name__ == "__main__":
    main()