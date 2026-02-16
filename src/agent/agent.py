# agent/graph.py
from typing import TypedDict, Optional, List, Dict, Any
from langgraph.graph import StateGraph, END

from .tools import similarity_search_docs, get_doc_chunks
from .llm import extract_summary_profile_skills

class AgentState(TypedDict, total=False):
    q: str
    k: int
    domaines: List[str]
    bailleurs: List[str]
    pays: List[str]
    regions: List[str]
    year: Optional[int]

    docs: List[Dict[str, Any]]
    main_doc: Optional[Dict[str, Any]]
    similar_docs: List[Dict[str, Any]]
    chunks: List[Dict[str, Any]]

    extracted: Dict[str, Any]
    response: Dict[str, Any]

def node_retrieve_docs(state: AgentState) -> AgentState:
    # build filter already handled in your views (or you pass qdrant_filter in state)
    # Here we assume caller already called similarity_search_docs with filter in view,
    # but we can also do it here if you want.
    return state

def node_pick_top_docs(state: AgentState) -> AgentState:
    docs = state.get("docs") or []
    main = docs[0] if len(docs) > 0 else None
    similar = docs[1:4] if len(docs) > 1 else []
    state["main_doc"] = main
    state["similar_docs"] = similar
    return state

def node_fetch_chunks(state: AgentState) -> AgentState:
    main = state.get("main_doc")
    if not main:
        state["chunks"] = []
        return state
    doc_id = main.get("doc_id")
    state["chunks"] = get_doc_chunks(doc_id, limit=40)
    return state

def node_extract(state: AgentState) -> AgentState:
    chunks = state.get("chunks") or []
    if not chunks:
        state["extracted"] = {"sommaire": None, "profil": None, "competences": []}
        return state
    state["extracted"] = extract_summary_profile_skills(chunks)
    return state

def node_compose(state: AgentState) -> AgentState:
    main = state.get("main_doc")
    extracted = state.get("extracted") or {}

    state["response"] = {
        "doc_principal": {
            **(main or {}),
            "sommaire": extracted.get("sommaire"),
            "profil": extracted.get("profil"),
            "competences": extracted.get("competences", []),
        },
        "offres_similaires": state.get("similar_docs") or [],
    }
    return state

def build_graph():
    g = StateGraph(AgentState)

    g.add_node("pick", node_pick_top_docs)
    g.add_node("chunks", node_fetch_chunks)
    g.add_node("extract", node_extract)
    g.add_node("compose", node_compose)

    g.set_entry_point("pick")
    g.add_edge("pick", "chunks")
    g.add_edge("chunks", "extract")
    g.add_edge("extract", "compose")
    g.add_edge("compose", END)

    return g.compile()

GRAPH = build_graph()