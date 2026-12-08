import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import faiss
import numpy as np

from rag.cli import build_parser
from rag.pipeline import (
    DocumentChunk,
    answer,
    ingest,
    load_index,
    read_chunks,
    retrieve,
)


class PipelineTests(unittest.TestCase):
    def test_read_chunks_converts_supported_files_and_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            docs_dir = Path(temporary_directory)
            (docs_dir / "handbook.md").touch()
            (docs_dir / "manual.pdf").touch()
            (docs_dir / "ignore.txt").touch()
            chunk = SimpleNamespace(
                text="Original text",
                meta=SimpleNamespace(
                    headings=["Handbook", "Leave"],
                    doc_items=[
                        SimpleNamespace(
                            prov=[
                                SimpleNamespace(page_no=4),
                                SimpleNamespace(page_no=3),
                            ]
                        )
                    ],
                ),
            )
            converter = Mock()
            converter.convert.side_effect = lambda path: SimpleNamespace(document=path)
            chunker = Mock()
            chunker.chunk.side_effect = lambda dl_doc: iter([chunk])
            chunker.contextualize.return_value = "Handbook\nLeave\nOriginal text"

            with (
                patch("rag.pipeline.DocumentConverter", return_value=converter),
                patch("rag.pipeline.HybridChunker", return_value=chunker),
            ):
                chunks = read_chunks(docs_dir)

            self.assertEqual(
                [call.args[0].name for call in converter.convert.call_args_list],
                ["handbook.md", "manual.pdf"],
            )
            self.assertEqual(
                chunks,
                [
                    DocumentChunk(
                        text="Handbook\nLeave\nOriginal text",
                        source="handbook.md",
                        headings=("Handbook", "Leave"),
                        page_numbers=(3, 4),
                    ),
                    DocumentChunk(
                        text="Handbook\nLeave\nOriginal text",
                        source="manual.pdf",
                        headings=("Handbook", "Leave"),
                        page_numbers=(3, 4),
                    ),
                ],
            )

    def test_ingest_saves_faiss_index_chunk_text_and_metadata(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            index_path = root / ".rag" / "index.npz"
            chunks = [
                DocumentChunk(
                    text="Handbook\nLeave\nFirst paragraph.",
                    source="handbook.md",
                    headings=("Handbook", "Leave"),
                    page_numbers=(),
                ),
                DocumentChunk(
                    text="Manual\nSafety\nSecond paragraph.",
                    source="manual.pdf",
                    headings=("Manual", "Safety"),
                    page_numbers=(4,),
                ),
            ]
            vectors = np.array([[3.0, 0.0], [0.0, 2.0]], dtype=np.float32)

            with (
                patch("rag.pipeline.read_chunks", return_value=chunks),
                patch("rag.pipeline.embed", return_value=vectors) as embed_mock,
            ):
                count = ingest(root / "docs", index_path)

            self.assertEqual(count, 2)
            embed_mock.assert_called_once_with([chunk.text for chunk in chunks])
            saved_chunks, vector_index = load_index(index_path)
            self.assertEqual(saved_chunks, chunks)
            self.assertEqual(vector_index.ntotal, len(chunks))
            self.assertEqual(vector_index.d, vectors.shape[1])
            scores, indices = vector_index.search(
                np.asarray([[1.0, 0.0]], dtype=np.float32), 2
            )
            np.testing.assert_array_equal(indices, [[0, 1]])
            np.testing.assert_allclose(scores, [[1.0, 0.0]])
            with np.load(index_path, allow_pickle=False) as saved_index:
                self.assertEqual(
                    set(saved_index.files), {"chunks", "metadata", "faiss_index"}
                )

    def test_load_index_requires_rebuilding_legacy_index(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "legacy.npz"
            np.savez_compressed(
                index_path,
                chunks=np.asarray(["Legacy chunk"], dtype=np.str_),
                vectors=np.asarray([[1.0, 0.0]], dtype=np.float32),
            )

            with self.assertRaisesRegex(ValueError, "run `rag ingest`"):
                load_index(index_path)

    def test_load_index_rejects_misaligned_faiss_index(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            index_path = Path(temporary_directory) / "misaligned.npz"
            vector_index = faiss.IndexFlatIP(2)
            vector_index.add(np.asarray([[1.0, 0.0]], dtype=np.float32))
            metadata = json.dumps(
                {"source": "doc.md", "headings": [], "page_numbers": []}
            )
            np.savez_compressed(
                index_path,
                chunks=np.asarray(["first", "second"], dtype=np.str_),
                metadata=np.asarray([metadata, metadata], dtype=np.str_),
                faiss_index=faiss.serialize_index(vector_index),
            )

            with self.assertRaisesRegex(ValueError, "empty or invalid"):
                load_index(index_path)

    def test_ask_command_defaults_to_saved_index_and_supports_one_shot_question(self):
        args = build_parser().parse_args(["ask", "What is the policy?"])
        self.assertEqual(args.question, "What is the policy?")
        self.assertEqual(args.index, Path(".rag") / "index.npz")
        self.assertEqual(args.top_k, 3)

    def test_answer_retrieves_chunk_and_includes_its_source_metadata(self):
        chunks = [
            DocumentChunk(
                text="Relevant policy.",
                source="handbook.md",
                headings=("Handbook", "Leave"),
                page_numbers=(5,),
            ),
            DocumentChunk(
                text="Unrelated content.",
                source="manual.pdf",
                headings=(),
                page_numbers=(12,),
            ),
        ]
        vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        vector_index = faiss.IndexFlatIP(vectors.shape[1])
        faiss.normalize_L2(vectors)
        vector_index.add(vectors)

        with (
            patch(
                "rag.pipeline.embed", return_value=np.array([[1.0, 0.0]])
            ) as embed_mock,
            patch("rag.pipeline.ask_llm", return_value="The policy says this.") as llm_mock,
        ):
            context, result = answer(
                "What is the policy?", chunks, vector_index, top_k=1
            )

        self.assertEqual(result, "The policy says this.")
        self.assertIn("[Source: handbook.md; page(s) 5; section Handbook > Leave]", context)
        self.assertIn("Relevant policy.", context)
        self.assertNotIn("Unrelated content.", context)
        embed_mock.assert_called_once_with(["What is the policy?"])
        self.assertIn(context, llm_mock.call_args.args[0])

    def test_retrieve_caps_top_k_to_available_faiss_vectors(self):
        chunks = [
            DocumentChunk("First", "first.md", (), ()),
            DocumentChunk("Second", "second.md", (), ()),
        ]
        vectors = np.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
        vector_index = faiss.IndexFlatIP(vectors.shape[1])
        faiss.normalize_L2(vectors)
        vector_index.add(vectors)

        with patch("rag.pipeline.embed", return_value=np.asarray([[1.0, 0.0]])):
            results = retrieve("question", chunks, vector_index, top_k=10)

        self.assertEqual(results, [chunks[1], chunks[0]])

    def test_retrieve_rejects_embedding_dimension_mismatch(self):
        chunk = DocumentChunk("Text", "doc.md", (), ())
        vector_index = faiss.IndexFlatIP(2)
        vector_index.add(np.asarray([[1.0, 0.0]], dtype=np.float32))

        with (
            patch("rag.pipeline.embed", return_value=np.asarray([[1.0, 0.0, 0.0]])),
            self.assertRaisesRegex(ValueError, "does not match the FAISS index"),
        ):
            retrieve("question", [chunk], vector_index, top_k=1)


if __name__ == "__main__":
    unittest.main()
