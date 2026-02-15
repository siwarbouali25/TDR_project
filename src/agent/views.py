from django.shortcuts import render

# Create your views her
# # app/views.py
# app/views.py
from rest_framework.decorators import api_view
from rest_framework.response import Response
from .tools import similarity_search_docs

@api_view(["GET"])
def test(request):
    q = request.query_params.get("q", "").strip()
    k = int(request.query_params.get("k", 5))
    if not q:
        return Response({"results": []})

    results = similarity_search_docs(q, k_docs=k)
    return Response({"results": results})


# import json
# from django.http import JsonResponse
# from django.views.decorators.csrf import csrf_exempt
# from .simple_agent import answer_question

# @csrf_exempt
# def search_simple(request):
#     if request.method != "POST":
#         return JsonResponse({"error": "POST only"}, status=405)

#     data = json.loads(request.body.decode("utf-8"))
#     query = (data.get("query") or "").strip()
#     if not query:
#         return JsonResponse({"error": "query is required"}, status=400)

#     result = answer_question(query, k=8)
#     return JsonResponse(result)




