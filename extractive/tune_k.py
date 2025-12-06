import numpy as np
import pandas as pd
from tqdm import tqdm
import warnings

from evaluation.metrics import rouge_recall_triplet
from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection

warnings.filterwarnings("ignore")


def tune_K_holdout(
        dataset_split,
        preprocess_cfg: dict,
        embed_model: str,
        distance_metric: str,
        seed: int,
        k_grid: list,
        gain_eps: float,
        val_subsample_ids: list,
):
    """
    Performs K-tuning using the diminishing-returns rule and
    returns:
        - df: raw per-document scores
        - curve: aggregated scores per K
        - K_opt: optimal number of clusters
    """
    embedder = Embedder(embed_model)
    rows = []

    for i in tqdm(val_subsample_ids, desc="Hold-out docs for K-tuning"):
        body = dataset_split[i]["article"]
        gold = dataset_split[i]["abstract"]

        raw_sents, clean_sents, raw_map_idxs = preprocess_document(body, preprocess_cfg)

        if not clean_sents:
            continue

        embs = embedder.encode(clean_sents)

        for K in k_grid:
            K_eff = min(K, len(clean_sents))

            idxs_clean = kmeans_centroid_selection(
                embs, K_eff, seed, distance_metric
            )

            # map cleaned → raw sentence indices
            idxs_raw = [raw_map_idxs[j] for j in idxs_clean]
            idxs_raw = sorted(idxs_raw)

            selected = [raw_sents[j] for j in idxs_raw]
            extract = " ".join(selected)

            r1, r2, rl = rouge_recall_triplet(extract, gold)

            rows.append({
                "doc_id": i,
                "K": int(K),
                "r1": float(r1),
                "r2": float(r2),
                "rl": float(rl),
                "rouge_avg": float((r1 + r2 + rl) / 3.0),
            })

    df = pd.DataFrame(rows)

    # aggregate per-K mean curve
    curve = (
        df.groupby("K")["rouge_avg"]
        .mean()
        .reset_index()
        .sort_values("K")
        .reset_index(drop=True)
    )

    curve["delta_fwd"] = curve["rouge_avg"].shift(-1) - curve["rouge_avg"]

    # diminishing returns rule
    mask = curve["delta_fwd"] < gain_eps
    if mask.any():
        first_idx = int(mask.idxmax())
        prev_idx = max(0, first_idx - 1)
        K_opt = int(curve.loc[prev_idx, "K"])
    else:
        # fallback: choose K with best score
        K_opt = int(curve.loc[curve["rouge_avg"].idxmax(), "K"])

    return df, curve, K_opt
