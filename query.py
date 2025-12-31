from llm import embed, generate
from vectorstore import VectorStore
import numpy as np

SYSTEM_PROMPT = """
You are an ISO27001 policy assistant.
Answer ONLY using the provided context.
Always include the section or document name if applicable.
If the answer is not found in the policies, say: "Not specified in the policies."
"""



def ask(question: str, scenario: str):
    store = VectorStore.load()
    query = f"Scenario: {scenario}\nQuestion: {question}"

    vec = np.array([embed(query)]).astype("float32")
    contexts = store.search(vec, k=15)

    context_text = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in contexts)

    prompt = f"""
{SYSTEM_PROMPT}

Context:
{context_text}

{query}
"""

    answer = generate(prompt)
    return answer, contexts
