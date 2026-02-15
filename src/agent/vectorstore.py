# app/rag/vectorstore.py
from qdrant_client import QdrantClient
from .embeddings import STEmbeddings

COLLECTION = "tdr_data"
QDRANT_URL = "http://localhost:6333"

# ton modèle d'embedding
embeddings = STEmbeddings("intfloat/multilingual-e5-base")


def get_qdrant_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL)


def embed_query(text: str):
    """
    Retourne un vecteur (list[float]) compatible Qdrant.
    STEmbeddings doit exposer une méthode embed_query().
    """
    vec = embeddings.embed_query(text)
    # sécurité: certains wrappers renvoient numpy array
    return vec.tolist() if hasattr(vec, "tolist") else vec