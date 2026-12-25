"""
Step 1 of the RAG tool: build the search index (run this once).

What it does:
    PDF -> pages -> small chunks -> embeddings (numbers) -> FAISS index saved on disk

Run it again whenever the PDF changes.

Usage (from the project root):
    python mcp-rag/build_index.py                  # uses langsmith-masterclass/test_rag.pdf
    python mcp-rag/build_index.py path/to/file.pdf
"""
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS

HERE = Path(__file__).resolve().parent      # the mcp-rag folder
load_dotenv(HERE.parent / ".env")           # load COHERE_API_KEY from the project's .env file

# Which PDF to read: the first argument, or the test PDF by default
PDF_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "langsmith-masterclass" / "test_rag.pdf"
INDEX_DIR = HERE / "faiss_index"            # where the finished index is saved

# 1) Read the PDF (one Document per page)
docs = PyPDFLoader(str(PDF_PATH)).load()

# 2) Cut the pages into small chunks (1000 characters, 150 shared between neighbors)
#    Small chunks are easier to match to a question than whole pages
chunks = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150).split_documents(docs)

# 3) Turn each chunk into a vector (a list of numbers that captures its meaning) and store them in FAISS
#    This is the step that calls the Cohere API
vectorstore = FAISS.from_documents(chunks, CohereEmbeddings(model="embed-english-v3.0"))

# 4) Save the index to disk so the server can load it later without calling Cohere again
vectorstore.save_local(str(INDEX_DIR))
print(f"Saved {len(chunks)} chunks from {len(docs)} pages to {INDEX_DIR}")
