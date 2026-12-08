# RAG pipeline guide

See the editable [RAG architecture diagram](docs/rag-architecture.drawio) for
the implemented components and ingestion/query flows.

This guide describes the pipeline currently implemented in this repository. It
also points to the code to change when replacing a stage. The project is a
small local prototype: it parses Markdown, PDF, and DOCX with Docling, uses
Ollama for embeddings and generation, and stores chunk records plus a
serialized FAISS index in a compressed NumPy archive.

> Keep this guide outside `docs/`: the current ingestion code treats every
> Markdown file under `docs/` as source material to index.

## Pipeline at a glance

```text
Markdown, PDF, and DOCX files in docs/
        |
        v
read_chunks() -> Docling conversion -> HybridChunker
        |
        v
contextualized chunks + source metadata -> embed() -> normalized vectors
        |
        v
ingest() -> FAISS IndexFlatIP -> .rag/index.npz (text + metadata + FAISS index)
                         |
                         v
Question -> embed + normalize -> FAISS inner-product search -> top-k chunk records
                                                |
                                                v
                                   prompt -> Ollama chat -> answer
```

Ingestion and question answering are separate commands. Ingestion embeds the
document chunks, builds a FAISS index, and saves it with the chunk records.
Asking loads that index and embeds only the question; it does not re-read or
re-embed the documents.

## Run it

Start Ollama and make sure the configured models are installed:

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

Build or rebuild the index:

```powershell
uv run rag ingest
```

Ask one question or start an interactive session:

```powershell
uv run rag ask "What is the remote-work policy?"
uv run rag ask
```

Use another document directory, index path, or number of retrieved chunks:

```powershell
uv run rag ingest --docs .\my-documents --index .\data\index.npz
uv run rag ask --index .\data\index.npz --top-k 5 "What is the policy?"
```

The defaults are `docs/` for input and `.rag/index.npz` for the index. The
archive contains chunk text, metadata, and the serialized FAISS index.
`.rag/` is ignored by Git. The `rag` console command is registered in
[pyproject.toml](pyproject.toml). The package can also be run directly with
`uv run python -m rag`.

## Implementation by stage

### 1. Command-line entry point

**Code:** [src/rag/__init__.py](src/rag/__init__.py) forwards the installed
command to `main()` in [src/rag/cli.py](src/rag/cli.py).

`build_parser()` defines two subcommands:

- `ingest` accepts `--docs` and `--index`.
- `ask` accepts an optional question, `--index`, and `--top-k`.

With no question, `ask` enters a prompt loop. `print_answer()` prints the
retrieved context and generated response.

**To change it:** Add or change user-facing options in `build_parser()`, then
pass those values to the appropriate pipeline functions in `main()`. To add a
web API or another interface, keep the pipeline functions and add a new
interface that calls them instead of putting the new interface in the
interactive loop.

### 2. Document discovery and chunking

**Code:** `read_chunks()` in [src/rag/pipeline.py](src/rag/pipeline.py).

The function:

1. Checks that the requested directory exists.
2. Recursively finds `.md`, `.pdf`, and `.docx` files.
3. Converts each file to a Docling document with `DocumentConverter`.
4. Chunks each document with Docling's `HybridChunker`.
5. Uses the chunker's contextualized text for embedding and retrieval.
6. Keeps the relative source path, headings, and available page numbers with
   each chunk.
7. Raises an error if no supported files or chunks are found.

The output is a `DocumentChunk` record. Its text stays aligned with its
metadata and embedding throughout ingestion, indexing, and retrieval.

**To change it:**

- To include another Docling-supported file type, add its suffix to
  `SUPPORTED_EXTENSIONS` and test its conversion and metadata.
- To change chunking behavior, configure or replace `HybridChunker` here. Keep
  the output order stable because each chunk must stay paired with its
  embedding and metadata.
- To change the text used for embeddings, adjust the `contextualize()` call.
  Keep the original source path and metadata even if the embedded text differs.
- To add metadata fields, extend `DocumentChunk`, extract the field from the
  converted document/chunk, and update index serialization and validation.

Rebuild the index after changing parsing or chunking: existing vectors
correspond to the old chunk text.

### 3. Embedding documents and questions

**Code:** `embed()` in [src/rag/pipeline.py](src/rag/pipeline.py).

It posts a list of strings to Ollama's `/api/embed` endpoint, using
`EMBED_MODEL`, checks the HTTP response, and returns a NumPy `float32` array.
Ingestion sends all chunks in one request. Retrieval sends the question as a
single-item request.

**To change it:** Replace `embed()` with a call to another local or hosted
embedding provider, and update the endpoint, authentication, request body, and
response parsing for that provider. Keep the function's behavior consistent:
one input string should produce one vector, and a list of inputs should produce
vectors in the same order.

`EMBED_MODEL` is defined in `pipeline.py`. If you change the embedding model,
re-ingest every document. Document and question vectors must come from the same
model and have the same dimensions.

### 4. Ingestion and index storage

**Code:** `ingest()` and `load_index()` in
[src/rag/pipeline.py](src/rag/pipeline.py).

`ingest()` reads chunks, embeds them, checks that the number of vectors matches
the number of chunks, normalizes the vectors, and builds a FAISS
`IndexFlatIP`. Since both document and question vectors are normalized, inner
product search ranks by cosine similarity. It writes the chunk records and
serialized FAISS index to a compressed `.npz` file:

- `chunks`: the chunk text, as NumPy strings.
- `metadata`: JSON strings aligned by array position with each chunk. Each
  record includes source path, headings, and page numbers.
- `faiss_index`: the serialized FAISS index as a NumPy byte array.

`load_index()` reads those arrays with pickle loading disabled, restores the
FAISS index, validates that the vector count matches the chunk and metadata
counts, and recreates `DocumentChunk` records. Older indexes without the FAISS
index are rejected with instructions to re-ingest. Each ingestion run rewrites
the index; it does not incrementally update individual documents.

**To change it:** Replace the save/load code in these two functions to use a
different storage backend, such as a local vector database or PostgreSQL with
pgvector. Update `ingest()` to upsert chunk records and embeddings, and update
`load_index()` or the retrieval path to query that backend. Store chunk IDs,
source metadata, embedding model/version, and document version if you need
citation, filtering, incremental updates, or reliable index migrations.

Changing the storage format requires rebuilding or migrating the existing
`.npz` index.

### 5. Retrieval

**Code:** `retrieve()` in [src/rag/pipeline.py](src/rag/pipeline.py).

The current retrieval flow embeds and normalizes the question, searches the
FAISS `IndexFlatIP`, and returns the highest-ranked `top_k` `DocumentChunk`
records. The index performs exact inner-product search over the stored
normalized vectors, which is equivalent to cosine ranking. `--top-k` defaults
to 3 and must be a positive integer. The answer context includes each selected
chunk's source, available page numbers, and headings.

There is no minimum similarity threshold, keyword search, metadata filtering,
or reranking. If the index has weak matches, the current implementation still
returns the highest-ranked chunks.

**To change it:**

- To change the ranking method or use an approximate FAISS index, update index
  construction in `ingest()` and query logic in `retrieve()`.
- To add keyword or hybrid retrieval, retrieve candidates from both lexical
  search and vector search, then combine or rerank their results.
- To add a reranker, pass the initial candidates to it before selecting the
  final context.
- To add a confidence threshold or metadata filters, apply them before
  returning the final chunks.

Retrieval results retain metadata so later citation or filtering work can use
the source details.

### 6. Prompt construction and answer generation

**Code:** `answer()` and `ask_llm()` in
[src/rag/pipeline.py](src/rag/pipeline.py).

`answer()` joins the retrieved chunks into a context string and builds a prompt
instructing the model to answer only from that context or say “I don't know”.
It returns the context and the response. `ask_llm()` sends the prompt to
Ollama's `/api/chat` endpoint using `CHAT_MODEL` and returns the response text.

**To change it:**

- To adjust answer behavior, change the prompt in `answer()`. Keep the retrieved
  context clearly separated from the question.
- To change chat providers, replace the request and response handling in
  `ask_llm()`.
- To add source citations, first preserve source metadata in the chunks and
  index, then include that metadata with the context and ask the model to cite
  the supplied source identifiers.
- To support chat history, change the prompt and chat request to include
  previous turns; define how much history to retain.

`CHAT_MODEL` is defined in `pipeline.py`. Changing the chat model does not
require re-embedding documents; changing the embedding model does.

### 7. Dependencies and packaging

**Code:** [pyproject.toml](pyproject.toml).

The project currently depends on NumPy, Requests, and `faiss-cpu`. The `rag`
command is registered as `rag.cli:main`.

**To change it:** Add runtime packages with `uv add <package>` and development
packages with `uv add --dev <package>`. If you move the CLI entry point, update
the `[project.scripts]` target as well. Keep the lockfile in sync by using uv
commands rather than editing `uv.lock` manually.

## Current limitations to keep in mind

- Ingestion currently accepts Markdown, PDF, and DOCX files supported by the
  configured Docling converter.
- Metadata includes source path, headings, and available page numbers, but
  retrieval has no ranking threshold, metadata filtering, or reranking.
- The full index is loaded into memory for each `ask` command.
- Ingestion is a full rebuild; it does not detect changed or deleted files.
- Retrieval always returns up to `top_k` results, even if all are poor matches.
- Ollama is hard-coded to `http://localhost:11434`; model settings are constants
  in `pipeline.py`, not environment-based configuration.

These are intentional boundaries of the current prototype and useful targets
for future production-readiness work.
