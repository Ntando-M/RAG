import json
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
import requests
from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter

OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"
SUPPORTED_EXTENSIONS = {".docx", ".md", ".pdf"}


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    source: str
    headings: tuple[str, ...]
    page_numbers: tuple[int, ...]


def _chunk_from_metadata(text: str, metadata_json: str) -> DocumentChunk:
    metadata = json.loads(metadata_json)
    if not isinstance(metadata, dict):
        raise ValueError("Chunk metadata must be a JSON object")
    try:
        source = metadata["source"]
        headings = metadata["headings"]
        page_numbers = metadata["page_numbers"]
    except KeyError as error:
        raise ValueError(f"Chunk metadata is missing {error.args[0]!r}") from error

    if (
        not isinstance(source, str)
        or not isinstance(headings, list)
        or not all(isinstance(heading, str) for heading in headings)
        or not isinstance(page_numbers, list)
        or not all(isinstance(page, int) for page in page_numbers)
    ):
        raise ValueError("Chunk metadata has invalid field types")
    return DocumentChunk(
        text=text,
        source=source,
        headings=tuple(headings),
        page_numbers=tuple(page_numbers),
    )


def embed(texts: list[str]) -> np.ndarray:
    response = requests.post(
        f"{OLLAMA}/api/embed",
        json={"model": EMBED_MODEL, "input": texts},
    )
    response.raise_for_status()
    return np.asarray(response.json()["embeddings"], dtype=np.float32)


def ask_llm(prompt: str) -> str:
    response = requests.post(
        f"{OLLAMA}/api/chat",
        json={
            "model": CHAT_MODEL,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
        },
    )
    response.raise_for_status()
    return response.json()["message"]["content"]


def read_chunks(docs_dir: Path) -> list[DocumentChunk]:
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Documents directory not found: {docs_dir}")

    files = sorted(
        file
        for file in docs_dir.rglob("*")
        if file.is_file() and file.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        extensions = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"No supported documents ({extensions}) found in {docs_dir}")

    converter = DocumentConverter()
    chunker = HybridChunker()
    chunks = []
    for file in files:
        document = converter.convert(file).document
        for chunk in chunker.chunk(dl_doc=document):
            page_numbers = tuple(
                sorted(
                    {
                        int(provenance.page_no)
                        for item in chunk.meta.doc_items
                        for provenance in item.prov
                        if provenance.page_no is not None
                    }
                )
            )
            chunks.append(
                DocumentChunk(
                    text=chunker.contextualize(chunk=chunk),
                    source=file.relative_to(docs_dir).as_posix(),
                    headings=tuple(chunk.meta.headings or ()),
                    page_numbers=page_numbers,
                )
            )

    if not chunks:
        raise ValueError(f"No chunks could be created from documents in {docs_dir}")
    return chunks


def ingest(docs_dir: Path, index_path: Path) -> int:
    chunks = read_chunks(docs_dir)
    vectors = np.asarray(embed([chunk.text for chunk in chunks]), dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks) or vectors.shape[1] == 0:
        raise ValueError("Embedding response does not match the document chunks")

    vectors = np.ascontiguousarray(vectors)
    faiss.normalize_L2(vectors)
    vector_index = faiss.IndexFlatIP(vectors.shape[1])
    vector_index.add(vectors)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = [
        json.dumps(
            {
                "source": chunk.source,
                "headings": chunk.headings,
                "page_numbers": chunk.page_numbers,
            },
            ensure_ascii=False,
        )
        for chunk in chunks
    ]
    serialized_index = faiss.serialize_index(vector_index)
    np.savez_compressed(
        index_path,
        chunks=np.asarray([chunk.text for chunk in chunks], dtype=np.str_),
        metadata=np.asarray(metadata, dtype=np.str_),
        faiss_index=serialized_index,
    )
    return len(chunks)


def load_index(index_path: Path) -> tuple[list[DocumentChunk], faiss.Index]:
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Index not found: {index_path}. Run `rag ingest` before asking questions."
        )

    with np.load(index_path, allow_pickle=False) as index:
        missing_arrays = {"chunks", "metadata", "faiss_index"} - set(index.files)
        if missing_arrays:
            raise ValueError(
                f"Index is missing {', '.join(sorted(missing_arrays))}; "
                "run `rag ingest` to rebuild it with the current format."
            )
        texts = index["chunks"].tolist()
        metadata = index["metadata"].tolist()
        serialized_index = index["faiss_index"]

    if (
        serialized_index.ndim != 1
        or serialized_index.dtype != np.uint8
        or serialized_index.size == 0
    ):
        raise ValueError(f"Index is empty or invalid: {index_path}")
    vector_index = faiss.deserialize_index(serialized_index)
    if (
        not texts
        or len(metadata) != len(texts)
        or vector_index.ntotal != len(texts)
        or vector_index.d == 0
        or vector_index.metric_type != faiss.METRIC_INNER_PRODUCT
    ):
        raise ValueError(f"Index is empty or invalid: {index_path}")
    chunks = [
        _chunk_from_metadata(text, metadata_json)
        for text, metadata_json in zip(texts, metadata)
    ]
    return chunks, vector_index


def retrieve(
    question: str, chunks: list[DocumentChunk], vector_index: faiss.Index, top_k: int
) -> list[DocumentChunk]:
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")
    if vector_index.ntotal == 0:
        return []

    question_vectors = np.asarray(embed([question]), dtype=np.float32)
    if (
        question_vectors.ndim != 2
        or question_vectors.shape[0] != 1
        or question_vectors.shape[1] != vector_index.d
    ):
        raise ValueError("Question embedding does not match the FAISS index")

    question_vectors = np.ascontiguousarray(question_vectors)
    faiss.normalize_L2(question_vectors)
    _, indices = vector_index.search(question_vectors, min(top_k, vector_index.ntotal))
    return [chunks[index] for index in indices[0] if index >= 0]


def _format_chunk_context(chunk: DocumentChunk) -> str:
    source_details = [chunk.source]
    if chunk.page_numbers:
        pages = ", ".join(str(page) for page in chunk.page_numbers)
        source_details.append(f"page(s) {pages}")
    if chunk.headings:
        source_details.append(f"section {' > '.join(chunk.headings)}")
    return f"[Source: {'; '.join(source_details)}]\n{chunk.text}"


def answer(
    question: str, chunks: list[DocumentChunk], vector_index: faiss.Index, top_k: int
) -> tuple[str, str]:
    context = "\n\n".join(
        _format_chunk_context(chunk)
        for chunk in retrieve(question, chunks, vector_index, top_k)
    )
    prompt = f"""Answer the question using ONLY the context below. If the answer is not in the context, say 'I don't know'.

Context: {context}

Question: {question}"""
    return context, ask_llm(prompt)
