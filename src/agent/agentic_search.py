# agent/graph.py
from __future__ import annotations

from typing import TypedDict, Optional, List, Dict, Any
from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, END

from langchain_ollama import ChatOllama
from qdrant_client.http import models as qm

from .tools import similarity_search_docs
from .vectorstore import get_qdrant_client, COLLECTION

# -----------------------------
# 1) Output schema (strict)
# -----------------------------
class OfferExtraction(BaseModel):
    sommaire: str = Field(..., description="Résumé court en 2-4 phrases max.")
    profil: List[str] = Field(default_factory=list, description="Profil recherché (bullets).")
    competences: List[str] = Field(default_factory=list, description="Compétences exigées (bullets).")

# -----------------------------
# 2) Graph state
# -----------------------------
class AgentState(TypedDict, total=False):
    q: str
    k: int
    filtres: Dict[str, Any]

    docs: List[Dict[str, Any]]          # résultats search docs (doc-level)
    main_doc: Optional[Dict[str, Any]]  # top1
    similar_docs: List[Dict[str, Any]]  # top2-4

    chunks: List[str]                  # texte chunks top1
    extraction: Optional[Dict[str, Any]]  # sommaire/profil/competences

# -----------------------------
# 3) Helpers
# -----------------------------
def build_qdrant_filter_from_front(filtres: Dict[str, Any]) -> Optional[qm.Filter]:
    """
    filtres = {domaines:[], bailleurs:[], pays:[], regions:[], year: 2021}
    IMPORTANT: tes champs sont sous payload.metadata.<field>
    """
    must = []

    domaines = filtres.get("domaines") or []
    bailleurs = filtres.get("bailleurs") or []
    pays = filtres.get("pays") or []
    regions = filtres.get("regions") or []
    year = filtres.get("year")

    if domaines:
        must.append(qm.FieldCondition(key="metadata.domaine", match=qm.MatchAny(any=domaines)))
    if bailleurs:
        must.append(qm.FieldCondition(key="metadata.bailleurs", match=qm.MatchAny(any=bailleurs)))
    if pays:
        must.append(qm.FieldCondition(key="metadata.pays", match=qm.MatchAny(any=pays)))
    if regions:
        must.append(qm.FieldCondition(key="metadata.regions", match=qm.MatchAny(any=regions)))
    if year:
        # chez toi c’est metadata.année (int)
        must.append(qm.FieldCondition(key="metadata.année", match=qm.MatchValue(value=int(year))))

    return qm.Filter(must=must) if must else None

def fetch_chunks_for_doc(doc_id: str, max_chunks: int = 30) -> List[str]:
    """
    Récupère les chunks (page_content) depuis Qdrant pour un doc_id.
    On garde les premiers chunks (souvent suffisants pour profil/compétences).
    """
    client = get_qdrant_client()

    flt = qm.Filter(
        must=[qm.FieldCondition(key="metadata.doc_id", match=qm.MatchValue(value=doc_id))]
    )

    points, _ = client.scroll(
        collection_name=COLLECTION,
        scroll_filter=flt,
        limit=max_chunks,
        with_payload=True,
        with_vectors=False,
    )

    chunks = []
    for p in points:
        payload = getattr(p, "payload", None) or {}
        page_content = payload.get("page_content")
        if isinstance(page_content, str) and page_content.strip():
            chunks.append(page_content.strip())
    return chunks

def build_llm_input(chunks: List[str], max_chars: int = 6000) -> str:
    text = "\n\n---\n\n".join(chunks)
    return text[:max_chars]

# -----------------------------
# 4) Nodes
# -----------------------------
def node_search(state: AgentState) -> AgentState:
    q = (state.get("q") or "").strip()
    if not q:
        return {"docs": [], "main_doc": None, "similar_docs": []}

    k = int(state.get("k") or 4)
    filtres = state.get("filtres") or {}
    qfilter = build_qdrant_filter_from_front(filtres)

    docs = similarity_search_docs(q, k_docs=max(k, 4), fetch_k_chunks=80, qdrant_filter=qfilter)

    main_doc = docs[0] if docs else None
    similar_docs = docs[1:4] if len(docs) > 1 else []

    return {"docs": docs, "main_doc": main_doc, "similar_docs": similar_docs}

def node_fetch_chunks(state: AgentState) -> AgentState:
    main = state.get("main_doc")
    if not main:
        return {"chunks": []}

    doc_id = main.get("doc_id")
    if not doc_id:
        return {"chunks": []}

    chunks = fetch_chunks_for_doc(doc_id, max_chunks=35)
    return {"chunks": chunks}

def node_extract(state: AgentState) -> AgentState:
    chunks = state.get("chunks") or []
    if not chunks:
        return {"extraction": {"sommaire": "", "profil": [], "competences": []}}

    llm = ChatOllama(
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0.0,
    )

    # ✅ Sortie structurée (évite l’objet bizarre que tu as eu)
    llm_struct = llm.with_structured_output(OfferExtraction)

    context = build_llm_input(chunks, max_chars=6000)

    system = (
        "Tu es un extracteur d'offres (TdR/AMI/Appel d'offres). "
        "Tu dois produire STRICTEMENT le schéma demandé. "
        "Règles: ne rien inventer, si absent => chaîne vide ou liste vide. "
        "Ne mets pas de dates/institutions dans 'sommaire' sauf si c'est indispensable au résumé."
    )

    user = f"""
Extrait depuis ce document les 3 champs suivants:

1) sommaire: résumé en 2 à 4 phrases maximum, centré sur l'objet de la mission.
2) profil: liste de puces décrivant le profil recherché (ex: expert X, consultant Y, niveau, années d'expérience si mentionné).
3) competences: liste de compétences exigées (techniques, soft skills, outils, domaines).

Texte (extrait de chunks):
\"\"\"{context}\"\"\"
""".strip()

    out: OfferExtraction = llm_struct.invoke([("system", system), ("user", user)])
    return {"extraction": out.model_dump()}

def node_finalize(state: AgentState) -> AgentState:
    main = state.get("main_doc")
    extraction = state.get("extraction") or {"sommaire": "", "profil": [], "competences": []}

    if main:
        main = {**main, **extraction}

    return {
        "main_doc": main,
        "similar_docs": state.get("similar_docs") or []
    }

# -----------------------------
# 5) Build graph
# -----------------------------
def build_offer_graph():
    g = StateGraph(AgentState)
    g.add_node("search", node_search)
    g.add_node("fetch_chunks", node_fetch_chunks)
    g.add_node("extract", node_extract)
    g.add_node("finalize", node_finalize)

    g.set_entry_point("search")
    g.add_edge("search", "fetch_chunks")
    g.add_edge("fetch_chunks", "extract")
    g.add_edge("extract", "finalize")
    g.add_edge("finalize", END)

    return g.compile()