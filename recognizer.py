import numpy as np
from scipy.spatial.distance import cosine
from database import load_embeddings

THRESHOLD = 0.21


class FaceRecognizer:
    def __init__(self):
        self.db = []
        self.reload()

    def reload(self):
        self.db = load_embeddings()

    def predict(self, emb):
        if not self.db:
            return None

        best = None
        best_d = 1e9

        for item in self.db:
            d = float(cosine(emb, item["vector"]))
            if d < best_d:
                best_d = d
                best = item

        if best and best_d <= THRESHOLD:
            return {
                "person_id": best["person_id"],
                "name": best["name"]
            }

        return None
