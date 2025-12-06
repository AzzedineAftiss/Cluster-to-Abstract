
import random
from datasets import load_dataset

def load_pubmed(dataset_name: str, seed: int):
    ds = load_dataset(dataset_name)
    # Preserve official splits as-is; article-level splits maintained.
    return ds

def sample_indices(n: int, k: int, seed: int):
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    return idx[:k]