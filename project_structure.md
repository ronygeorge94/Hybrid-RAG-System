# Project Structure

```
.
├── main.py                  # Terminal app
├── app.py                   # Streamlit web app
├── requirements.txt         # Pinned packages
├── README.md                # Setup and usage
├── project_structure.md     # This file
├── folder.ipynb             # One-off script that created the first folders
├── configs/
│   ├── config.yaml          # Paths, chunking and model settings
│   └── prompts/
│       ├── rag_prompt.md    # Prompt sent to the model
│       └── hybrid_prompt.md # Empty
├── data/
│   ├── raw/                 # Source documents (PDF, TXT)
│   └── vector_store/        # Saved FAISS index, generated and not tracked in git
├── eval/
│   ├── questions.json       # Empty, for test questions
│   └── run_eval.py          # Empty, for the evaluation script
├── notebooks/
│   └── rag_analysis.ipynb   # Experiments, out of date
└── src/
    ├── __init__.py          # Marks src as a package
    ├── bootstrap.py         # Builds the RAG chain used by both apps
    ├── chunking.py          # Splits documents into chunks
    ├── config_loader.py     # Loads and validates the config
    ├── embedding.py         # Creates the embedding model
    ├── index.py             # Builds and loads the FAISS index
    ├── ingest.py            # Reads documents, page by page for PDFs
    ├── llm.py               # Creates the language model
    ├── rag_pipeline.py      # Connects search, prompt and model, and lists sources
    ├── retriever.py         # Hybrid search with FAISS and BM25
    ├── router.py            # Empty
    ├── text_clean.py        # Text cleaning, not used yet
    └── utils.py             # Loads the prompt file
```

## How the parts connect

```
main.py ─┐
         ├─► src/bootstrap.py ─► config, models, documents, index, retriever, chain
app.py ──┘
```

If `data/vector_store` has no index, it is built on the next run of `main.py`, or on the first question in the web app. An existing index is not updated when documents change.
