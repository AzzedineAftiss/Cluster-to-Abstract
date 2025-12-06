

from sentence_transformers import SentenceTransformer
import numpy as np

class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)

    def encode(self, sentences):
        return np.array(self.model.encode(sentences, show_progress_bar=False))