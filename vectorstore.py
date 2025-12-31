import faiss
import pickle


class VectorStore:
    def __init__(self, dim: int):
        self.index = faiss.IndexFlatL2(dim)
        self.texts = []

    def add(self, vector, metadata):
        self.index.add(vector)
        self.texts.append(metadata)

    def search(self, vector, k=5):
        distances, indices = self.index.search(vector, k)
        return [self.texts[i] for i in indices[0]]

    def save(self, path="store.pkl"):
        with open(path, "wb") as f:
            pickle.dump((self.index, self.texts), f)

    @staticmethod
    def load(path="store.pkl"):
        with open(path, "rb") as f:
            index, texts = pickle.load(f)
        store = VectorStore(index.d)
        store.index = index
        store.texts = texts
        return store
