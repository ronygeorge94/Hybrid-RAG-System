# Hybrid-RAG System

Ask questions about your own documents. The app finds the relevant passages, sends them to an OpenAI model, and shows which file and page each cited passage came from.

This is a learning project.

## How it works

1. **Ingest:** reads the PDF and TXT files in `data/raw`. PDFs are read page by page.
2. **Chunk:** splits the text into pieces of up to 900 characters, with up to 100 characters of overlap. A chunk never crosses a PDF page.
3. **Index:** embeds the chunks with `text-embedding-3-small` and saves them in a FAISS index in `data/vector_store`.
4. **Retrieve:** combines vector search (FAISS, weight 0.7) with keyword search (BM25, weight 0.3), taking the top 3 from each.
5. **Answer:** `gpt-4o-mini` answers from those chunks in bullet points and cites them as `[n]`.

## Setup

You need Python 3.11 and an OpenAI API key.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-key-here
```

## Run

Run these from the project root.

Terminal:

```powershell
.\.venv\Scripts\python.exe main.py
```

Type `exit` or `quit` to stop.

Web app:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Each question makes paid OpenAI API calls.

## Example output

```
SOURCES USED:
[1] UST LLMOps.pdf, page 4
[3] UST LLMOps.pdf, page 3
```

The number matches the `[n]` in the answer. The page is the PDF viewer's page count, which can differ from the number printed on the page.

## Adding or changing documents

The saved index does not update by itself. After changing the files in `data/raw`, delete `data/vector_store/index.faiss` and `data/vector_store/index.pkl`, then run `main.py` or restart the web app to rebuild it. The web app rebuilds it on the first question.

## Configuration

Settings are in `configs/config.yaml`: paths, file types, chunk size and overlap, embedding model, language model provider, language model and temperature. The prompt is in `configs/prompts/rag_prompt.md`.

`llm.provider` can be `openai` or `anthropic`. For `anthropic`, set `llm.model_name` to a Claude model and add `ANTHROPIC_API_KEY` to `.env`. The OpenAI key is still needed for embeddings.

Rebuild the index after changing the chunk settings or the embedding model.

## Project layout

| Path | Purpose |
|---|---|
| `main.py` | Terminal app |
| `app.py` | Streamlit web app |
| `src/` | Ingestion, chunking, embedding, indexing, retrieval and answer generation |
| `configs/` | Settings and prompt |
| `data/` | Source documents and saved index (the index is not tracked in git) |
| `notebooks/` | Experiments |
| `eval/` | Evaluation (not written yet) |

## Current limitations

- Answers can miss parts of a topic because only a few chunks are retrieved.
- Each question is answered on its own, with no chat memory.
- There is no evaluation or test suite yet.
- The notebooks need `ipykernel`, which is not in `requirements.txt`.
- The query router is not written, and the text cleaning and multi-query code is not used.
- The notebook `rag_analysis.ipynb` is out of date and does not run to the end.
- Load only index files you created or trust, because loading them can run code.
