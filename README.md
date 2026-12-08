# RAG

## Run locally

Start Ollama and make sure the configured models are available:

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

Build the local index from Markdown, PDF, or DOCX files under `docs`:

```powershell
uv run rag ingest
```

You can also invoke the package directly:

```powershell
uv run python -m rag ingest
```

The index is saved at `.rag/index.npz`. To use another documents directory or
index location, pass `--docs` or `--index`. The archive contains the document
chunks and metadata alongside a serialized FAISS vector index.

Ask a one-off question:

```powershell
uv run rag ask "What is the company's remote-work policy?"
```

Or use the module form:

```powershell
uv run python -m rag ask "What is the company's remote-work policy?"
```

Or start an interactive question session:

```powershell
uv run rag ask
```

Run ingestion again after changing the source documents. Asking questions loads
the saved index and embeds only the question. Retrieved context includes the
source filename, page numbers when available, and document headings.