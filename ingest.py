from pathlib import Path
from llm import embed
from vectorstore import VectorStore
import numpy as np


def chunk_text(text, size=500):
    words = text.split()
    for i in range(0, len(words), size):
        yield " ".join(words[i : i + size])


store = None

for file in Path("data/policies").glob("*.txt"):
    content = file.read_text()
    for chunk in chunk_text(content):
        vec = np.array([embed(chunk)]).astype("float32")
        if store is None:
            store = VectorStore(len(vec[0]))
        store.add(vec, {"text": chunk, "source": file.name})

store.save()
print("✅ Policies ingested")
