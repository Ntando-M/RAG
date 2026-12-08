from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter

document = DocumentConverter().convert("docs/handbook.md").document
chunker = HybridChunker()
chunks = list(chunker.chunk(dl_doc=document))

for chunk in chunks[:5]:
    print(chunk.text)
    print(chunk.meta)
    print(chunker.contextualize(chunk=chunk))