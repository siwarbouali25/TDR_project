# app/rag/search.py
import re
from typing import Any, Dict, List

from .vectorstore import get_qdrant_client, embed_query, COLLECTION

def clean_title(doc_id: str) -> str:
    # retire uniquement les suffixes à la FIN
    return re.sub(r"(_digital|_scanned|_clean)+$", "", doc_id).strip()

def _get_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    # parfois metadata est nested
    if isinstance(payload, dict) and isinstance(payload.get("metadata"), dict):
        return payload["metadata"]
    return payload if isinstance(payload, dict) else {}

def _extract_points(query_response):
    """
    query_points() peut renvoyer:
    - une liste de points
    - ou un objet avec .points
    """
    if hasattr(query_response, "points"):
        return query_response.points
    return query_response  # assume list

def similarity_search_docs(query: str, k_docs: int = 5, fetch_k_chunks: int = 60) -> List[Dict[str, Any]]:
    """
    - Cherche sur les CHUNKS
    - Regroupe par doc_id
    - Retourne les TOP k_docs documents (pas les chunks)
    """
    client = get_qdrant_client()
    qvec = embed_query(query)

    # ✅ API récente qdrant-client: query_points(query=...)
    resp = client.query_points(
        collection_name=COLLECTION,
        query=qvec,
        limit=fetch_k_chunks,
        with_payload=True,
        with_vectors=False,
    )

    hits = _extract_points(resp)
    grouped: Dict[str, Dict[str, Any]] = {}

    for h in hits:
        payload = getattr(h, "payload", None) or {}
        score = float(getattr(h, "score", 0.0))

        meta = _get_meta(payload)
        doc_id = meta.get("doc_id")
        if not doc_id:
            continue

        # adapte selon ton payload actuel
        year = meta.get("year") or meta.get("année")
        bailleurs = meta.get("bailleurs") or []
        pays = meta.get("pays") or []

        if doc_id not in grouped:
            grouped[doc_id] = {
                "doc_id": doc_id,
                "title": clean_title(doc_id),
                "year": year,
                "pays": set(pays) if isinstance(pays, list) else set(),
                "bailleurs": set(bailleurs) if isinstance(bailleurs, list) else set(),
                "score": score,
                "source_file": meta.get("source_file"),
            }
        else:
            g = grouped[doc_id]
            if isinstance(pays, list):
                g["pays"].update(pays)
            if isinstance(bailleurs, list):
                g["bailleurs"].update(bailleurs)
            if score > g["score"]:
                g["score"] = score
            if not g.get("year") and year:
                g["year"] = year

    docs: List[Dict[str, Any]] = []
    for v in grouped.values():
        y = v["year"]
        if isinstance(y, str) and y.isdigit() and len(y) == 4:
            y = int(y)
        docs.append({
            "doc_id": v["doc_id"],
            "title": v["title"],
            "year": y,
            "pays": sorted(list(v["pays"])),
            "bailleurs": sorted(list(v["bailleurs"])),
            "score": v["score"],
            "source_file": v.get("source_file"),
        })

    docs.sort(key=lambda x: x["score"], reverse=True)
    return docs[:k_docs]