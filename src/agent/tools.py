# agent/tools.py
import re
from typing import Any, Dict, List, Optional

from qdrant_client.http import models as qm
from .vectorstore import get_qdrant_client, embed_query, COLLECTION

def clean_title(doc_id: str) -> str:
    return re.sub(r"(_digital|_scanned|_clean)+$", "", doc_id).strip()

def _get_meta(payload: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(payload, dict) and isinstance(payload.get("metadata"), dict):
        return payload["metadata"]
    return payload if isinstance(payload, dict) else {}

def _extract_points(query_response):
    if hasattr(query_response, "points"):
        return query_response.points
    return query_response

def similarity_search_docs(
    query: str,
    k_docs: int = 5,
    fetch_k_chunks: int = 80,
    qdrant_filter: Optional[qm.Filter] = None,
) -> List[Dict[str, Any]]:
    client = get_qdrant_client()
    qvec = embed_query(query)

    resp = client.query_points(
        collection_name=COLLECTION,
        query=qvec,
        limit=fetch_k_chunks,
        with_payload=True,
        with_vectors=False,
        query_filter=qdrant_filter,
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

        year = meta.get("year") or meta.get("année") or meta.get("annee")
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
            "year": y if isinstance(y, int) else None,
            "pays": sorted(list(v["pays"])),
            "bailleurs": sorted(list(v["bailleurs"])),
            "score": v["score"],
            "source_file": v.get("source_file"),
        })

    docs.sort(key=lambda x: x["score"], reverse=True)
    return docs[:k_docs]




# agent/tools.py
from typing import Any, Dict, List
from qdrant_client.http import models as qm
from .vectorstore import get_qdrant_client, COLLECTION

def get_doc_chunks(doc_id: str, limit: int = 100) -> List[Dict[str, Any]]:
    """
    Retourne les chunks (text + metadata) pour un doc_id.
    On limite à N chunks (tu peux augmenter).
    """
    client = get_qdrant_client()

    qfilter = qm.Filter(
        must=[
            qm.FieldCondition(
                key="metadata.doc_id",
                match=qm.MatchValue(value=doc_id),
            )
        ]
    )

    chunks = []
    offset = None
    page_size = 128

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
            scroll_filter=qfilter,
        )

        for p in points:
            payload = getattr(p, "payload", None) or {}
            text = payload.get("page_content") or ""
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload
            chunks.append({
                "text": text,
                "metadata": meta,
            })
            if len(chunks) >= limit:
                return chunks

        if offset is None:
            break

    return chunks