# app/rag/vectorstore.py
from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore
from .embeddings import STEmbeddings

COLLECTION = "tdr_docs"
QDRANT_URL = "http://localhost:6333"  # or cloud URL

embeddings = STEmbeddings("intfloat/multilingual-e5-base")

def get_vectorstore():
    client = QdrantClient(url=QDRANT_URL)
    # connect to existing collection
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        embedding=embeddings,

    )
