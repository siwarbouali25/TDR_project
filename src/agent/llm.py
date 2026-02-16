# agent/llm_extract.py
import json
from typing import Dict, Any, List
from langchain_ollama import ChatOllama

llm = ChatOllama(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0.0,
)

SYSTEM = """
Tu es un extracteur structuré pour des documents de passation de marchés / TdR.
Règles:
- Ne jamais inventer.
- Si absent => null ou [].
- Réponse strictement en JSON valide, sans texte autour.
"""

def build_extract_prompt(doc_text: str) -> str:
    return f"""
À partir du document ci-dessous, extrais:
- sommaire: résumé concis (5-8 lignes max)
- profil: profil recherché (poste / rôle / niveau / contexte)
- competences: liste des compétences exigées (hard + soft)

DOCUMENT:
\"\"\"{doc_text}\"\"\"

Format JSON attendu:
{{
  "sommaire": "",
  "profil": "",
  "competences": []
}}
""".strip()

def safe_json_parse(s: str) -> Dict[str, Any]:
    s = s.strip()
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end == -1:
        return {"sommaire": None, "profil": None, "competences": []}
    try:
        return json.loads(s[start:end+1])
    except Exception:
        return {"sommaire": None, "profil": None, "competences": []}

def extract_summary_profile_skills(chunks: List[Dict[str, Any]], max_chars: int = 14000) -> Dict[str, Any]:
    # On concatène les chunks (tu peux aussi trier par chunk_index si dispo)
    parts = []
    for c in chunks:
        t = (c.get("text") or "").strip()
        if t:
            parts.append(t)

    doc_text = "\n\n".join(parts)
    doc_text = doc_text[:max_chars]

    prompt = build_extract_prompt(doc_text)

    resp = llm.invoke([
        ("system", SYSTEM),
        ("user", prompt),
    ])

    return safe_json_parse(resp.content)