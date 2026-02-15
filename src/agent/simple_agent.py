# from .vectorstore import get_vectorstore
# from .llm import get_llm
# from .prompts import build_context, build_prompt

# def answer_question(query: str, k: int = 12):
#     vectorstore = get_vectorstore()
#     llm = get_llm()

#     retriever = vectorstore.as_retriever(
#         search_type="mmr",
#         search_kwargs={"k": k},
#     )
#     docs = retriever.invoke(query)

#     # Safety: if nothing returned
#     if not docs:
#         return {"answer": "MAFAMECHHH.", "sources": []}

#     context = build_context(docs)

#     prompt = build_prompt(query, context)
#     response = llm.invoke(prompt)

#     def pick_header(meta: dict):
#         return meta.get("H3") or meta.get("H2") or meta.get("H1") or meta.get("Header 1") or ""

#     return {
#         "answer": response.content,
#         "sources": [
#             {
#                 "source_file": (d.metadata or {}).get("source_file"),
#                 "chunk_index": (d.metadata or {}).get("chunk_index"),
#                 "header": pick_header(d.metadata or {}),
#             }
#             for d in docs
#         ],
#     }