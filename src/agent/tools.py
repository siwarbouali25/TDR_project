# app/rag/tools.py
from .vectorstore import get_vectorstore

def similarity_search_tool(query: str, k: int = 8):
    vs = get_vectorstore()
    docs = vs.similarity_search(query, k=k)
    # return minimal info for UI/agent
    return [
        {
            "text": d.page_content,
            "metadata": d.metadata,
        }
        for d in docs
    ]
