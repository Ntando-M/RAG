import argparse
from pathlib import Path

import faiss

from rag.pipeline import DocumentChunk, answer, ingest, load_index

DEFAULT_INDEX = Path(".rag") / "index.npz"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A basic retrieval-augmented generation app")
    commands = parser.add_subparsers(dest="command", required=True)

    ingest_parser = commands.add_parser("ingest", help="Build or update the local document index")
    ingest_parser.add_argument("--docs", type=Path, default=Path("docs"))
    ingest_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)

    ask_parser = commands.add_parser("ask", help="Ask questions using the saved document index")
    ask_parser.add_argument("question", nargs="?")
    ask_parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    ask_parser.add_argument("--top-k", type=positive_int, default=3)
    return parser


def print_answer(
    question: str, chunks: list[DocumentChunk], vector_index: faiss.Index, top_k: int
) -> None:
    context, response = answer(question, chunks, vector_index, top_k)
    # print(f"\nRetrieved context:\n{context}\n")
    print(response + "\n")


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "ingest":
        count = ingest(args.docs, args.index)
        print(f"Indexed {count} chunks in {args.index}")
        return

    chunks, vector_index = load_index(args.index)
    if args.question:
        print_answer(args.question, chunks, vector_index, args.top_k)
        return

    while True:
        try:
            question = input("Ask (or type 'quit' to exit): ").strip()
        except EOFError:
            break
        if question.lower() in {"quit", "exit"}:
            break
        if question:
            print_answer(question, chunks, vector_index, args.top_k)
