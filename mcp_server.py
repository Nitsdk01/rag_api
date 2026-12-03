from mcp.server.fastmcp import FastMCP
from rag import rag_answer_with_sources, embed, find_top_k, records

mcp = FastMCP("rag-docs")


@mcp.tool()
def ask_documents(question: str) -> dict:
    """Answer a question using only the indexed documents. Returns the answer and its sources."""
    return rag_answer_with_sources(question)


@mcp.tool()
def search_documents(question: str, k: int = 3):
    top = find_top_k(embed(question), records, k)
    return [
        {"source": r["source"], "chunk_id": r["chunk_id"], "text": r["text"], "score": round(float(s), 3)}
        for s, r in top
    ]


if __name__ == "__main__":
    mcp.run()