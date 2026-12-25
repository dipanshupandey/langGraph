"""
Step 2 of the RAG tool: an MCP server that lets the chatbot search the PDF.

The server only RETRIEVES: it returns the passages that best match a question.
The chatbot's model then reads those passages and writes the answer.

You don't run this file yourself. The notebook starts it (see the "rag" entry in MultiServerMCPClient).
Run build_index.py first, because this server loads the index that script saved.

Note: never use print() in this file. With the "stdio" transport, printed text
travels on the same channel as the MCP messages and would break them.
"""
from pathlib import Path

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from langchain_cohere import CohereEmbeddings
from langchain_community.vectorstores import FAISS

HERE = Path(__file__).resolve().parent      # the mcp-rag folder

# The server runs as its own process, so it has to load the API key (COHERE_API_KEY) itself
load_dotenv(HERE.parent / ".env")

# Load the saved FAISS index once, when the server starts.
# The embedding model must be the same one used in build_index.py.
# allow_dangerous_deserialization is needed because FAISS stores part of the index as a pickle file;
# it is safe here because we built that file ourselves (never load an index from someone else).
vectorstore = FAISS.load_local(
    str(HERE / "faiss_index"),
    CohereEmbeddings(model="embed-english-v3.0"),
    allow_dangerous_deserialization=True,
)

mcp = FastMCP("rag")   # the server's name


@mcp.tool()
def search_documents(question: str, k: int = 4) -> str:
    """Search the user's PDF document and return the most relevant passages with page numbers.
    Use this for questions about the contents of the document (the island of Veloria)."""
    # The docstring above is what the model reads to decide when to use this tool

    # Find the k chunks whose meaning is closest to the question
    results = vectorstore.similarity_search(question, k=k)
    if not results:
        return "No relevant passages found."

    # Return the chunks as one text block. PyPDF counts pages from 0, so add 1.
    return "\n\n".join(f"[page {d.metadata.get('page', 0) + 1}] {d.page_content}" for d in results)


if __name__ == "__main__":
    mcp.run(transport="stdio")   # talk to the notebook through standard input/output
