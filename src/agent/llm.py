from langchain_ollama import ChatOllama

def get_llm():
    return ChatOllama(
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0.2,
        timeout=300,
    )