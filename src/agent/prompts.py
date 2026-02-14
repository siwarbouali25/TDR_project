def build_context(docs, max_chars_each=4000):
    parts = []
    for i, d in enumerate(docs, 1):
        meta = d.metadata or {}
        src = meta.get("source_file", "unknown")
        hdr = meta.get("H3") or meta.get("H2") or meta.get("H1") or ""
        idx = meta.get("chunk_index", "")

        text = (d.page_content or "").strip()
        if len(text) > max_chars_each:
            text = text[:max_chars_each] + "..."

        parts.append(f"[{i}] {hdr} | {src} | chunk={idx}\n{text}")
    return "\n\n".join(parts)

def build_prompt(question: str, context: str) -> str:
    return f"""
Tu es un assistant RAG.
Tu dois EXTRAIRE la réponse du CONTEXTE, sans inventer.

- repère la section pertinente dans le contexte
- copie les éléments exacts (paraphrase légère ok)
- cite les sources avec [1], [2], etc.


QUESTION:
{question}

CONTEXTE:
{context}

Réponse:
""".strip()