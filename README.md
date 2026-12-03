RAG Question-Answering API

A small Retrieval-Augmented Generation (RAG) API built with FastAPI. It answers questions only from its documents, cites the source chunk, and refuses when it doesn't know.

How it works
Documents are stored as chunks with metadata (source file, chunk ID)
Chunks are embedded with all-MiniLM-L6-v2
The question is embedded and compared using cosine similarity (written from scratch)
Top-k chunks above a similarity threshold are sent to the LLM (Groq, gpt-oss-120b)
The API returns the answer plus its sources
Hallucination guards
Similarity threshold: off-topic questions return "I don't have info on that" without calling the LLM
Context-only prompt: if the context doesn't contain the answer, the model says it doesn't know
Source clearing: sources are removed when the model refuses, so users aren't misled
Tech stack
Python · FastAPI · Pydantic · sentence-transformers · Groq API · python-dotenv

Run locally
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
Create a .env file:

GROQ_API_KEY=your_key_here
Start the API:

uvicorn main:app --reload
Open http://127.0.0.1:8000/docs and try POST /ask.

Example
Request

{ "question": "How are billing problems detected?" }


Response

{
  "question": "How are billing problems detected?",
  "answer": "Billing problems are detected when the agent identifies mismatches between invoice amounts and purchase orders.",
  "sources": ["invoice_policy.txt (chunk 1)"]
}
Next steps
Docker container and live deployment
Load and chunk real documents with overlap
Evaluation (faithfulness, relevance) and token/cost tracking

Live demo: https://rag-api-qs69.onrender.com/docs (Free tier: the first request after inactivity may take up to a minute.)



MCP server (use it from AI assistants)
The same RAG pipeline is also exposed as an MCP server (mcp_server.py), so AI assistants like Claude Desktop can discover and call it as tools.

Tool	Returns	Use when
ask_documents(question)	A grounded answer plus its sources	The user just wants an answer
search_documents(question, k=3)	Raw chunks with source, chunk ID and score	The assistant wants to read the evidence itself
Test with MCP Inspector
npx @modelcontextprotocol/inspector .venv/bin/python mcp_server.py
Connect to Claude Desktop
Settings → Developer → Edit Config, then add (use your own full paths):

{
  "mcpServers": {
    "rag-docs": {
      "command": "/full/path/to/rag_project/.venv/bin/python",
      "args": ["/full/path/to/rag_project/mcp_server.py"]
    }
  }
}
Quit Claude Desktop fully (Cmd + Q) and reopen it. Then ask something like "How does the invoice agent detect billing problems? Use my documents."

Notes

Pinned to mcp<2, because version 2 renamed FastMCP.
Paths in rag.py are built from _file_, because Claude Desktop starts the server from a different working folder.