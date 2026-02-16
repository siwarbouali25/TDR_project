# agent/views.py
from rest_framework.decorators import api_view
from rest_framework.response import Response
from qdrant_client.http import models as qm
from typing import Any, Dict, Set

from .vectorstore import get_qdrant_client, COLLECTION
from .tools import similarity_search_docs


def build_qdrant_filter(domaines, bailleurs, pays, regions, year):
    must = []

    # ✅ IMPORTANT : payload nested: metadata.<field>
    if domaines:
        must.append(qm.FieldCondition(
            key="metadata.domaine",
            match=qm.MatchAny(any=domaines)
        ))

    if bailleurs:
        must.append(qm.FieldCondition(
            key="metadata.bailleurs",
            match=qm.MatchAny(any=bailleurs)
        ))

    if pays:
        must.append(qm.FieldCondition(
            key="metadata.pays",
            match=qm.MatchAny(any=pays)
        ))

    if regions:
        must.append(qm.FieldCondition(
            key="metadata.regions",
            match=qm.MatchAny(any=regions)
        ))

    if year:
        must.append(qm.FieldCondition(
            key="metadata.année",
            match=qm.MatchValue(value=year)
        ))

    return qm.Filter(must=must) if must else None


@api_view(["GET"])
def projects_search(request):
    q = request.query_params.get("q", "").strip()
    k = int(request.query_params.get("k", 5))

    domaines = request.query_params.getlist("domaines")
    bailleurs = request.query_params.getlist("bailleurs")
    pays = request.query_params.getlist("pays")
    regions = request.query_params.getlist("regions")

    year_raw = request.query_params.get("year", "").strip()
    year = int(year_raw) if (year_raw.isdigit() and len(year_raw) == 4) else None

    if not q:
        return Response({"results": []})

    qfilter = build_qdrant_filter(domaines, bailleurs, pays, regions, year)
    results = similarity_search_docs(q, k_docs=k, qdrant_filter=qfilter)

    return Response({"results": results})


@api_view(["GET"])
def metadata_filters(request):
    """
    Retourne les valeurs distinctes depuis Qdrant:
    domaines, bailleurs, pays, regions, years
    """
    client = get_qdrant_client()

    domaines: Set[str] = set()
    bailleurs: Set[str] = set()
    pays_set: Set[str] = set()
    regions: Set[str] = set()
    years: Set[int] = set()

    offset = None
    page_size = 256

    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION,
            limit=page_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for p in points:
            payload = getattr(p, "payload", None) or {}
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else payload

            # domaine (string)
            d = meta.get("domaine")
            if isinstance(d, str) and d.strip():
                domaines.add(d.strip())

            # année (int)
            y = meta.get("année") or meta.get("year")
            if isinstance(y, int):
                years.add(y)
            elif isinstance(y, str) and y.isdigit() and len(y) == 4:
                years.add(int(y))

            # bailleurs (list)
            b = meta.get("bailleurs")
            if isinstance(b, list):
                for x in b:
                    if isinstance(x, str) and x.strip():
                        bailleurs.add(x.strip())

            # pays (list)
            ps = meta.get("pays")
            if isinstance(ps, list):
                for x in ps:
                    if isinstance(x, str) and x.strip():
                        pays_set.add(x.strip())

            # regions (list or null)
            rg = meta.get("regions")
            if isinstance(rg, list):
                for x in rg:
                    if isinstance(x, str) and x.strip():
                        regions.add(x.strip())

        if offset is None:
            break

    # ✅ format compatible avec ton front (FilterDropdown attend {id,label})
    def to_options(values):
        values = sorted(values)
        return [{"id": v, "label": v} for v in values]

    return Response({
        "domaines": to_options(domaines),
        "bailleurs_de_fonds": to_options(bailleurs),
        "pays": to_options(pays_set),
        "regions": to_options(regions),
        "years": [{"id": str(y), "label": str(y)} for y in sorted(years)]
    })




# agent/views.py
from rest_framework.decorators import api_view
from rest_framework.response import Response

from .agentic_search import build_offer_graph

graph = build_offer_graph()

@api_view(["GET"])
def agent_search(request):
    q = (request.query_params.get("q") or "").strip()
    if not q:
        return Response({"main_offer": None, "similar_offers": []})

    # mêmes params que ton search
    filtres = {
        "domaines": request.query_params.getlist("domaines"),
        "bailleurs": request.query_params.getlist("bailleurs"),
        "pays": request.query_params.getlist("pays"),
        "regions": request.query_params.getlist("regions"),
        "year": request.query_params.get("year") or None,
    }
    k = int(request.query_params.get("k", 4))

    out = graph.invoke({"q": q, "k": k, "filtres": filtres})

    return Response({
        "main_offer": out.get("main_doc"),
        "similar_offers": out.get("similar_docs") or [],
    })