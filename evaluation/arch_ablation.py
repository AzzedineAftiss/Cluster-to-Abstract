import random
import numpy as np
import torch
import yaml
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset

from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection
from abstractive.gpt_summarizer import generate_abstract_gpt
from evaluation.metrics import compute_rouge, compute_bertscore


# -------------------------------------------------------------
# Helper: Seed everything for reproducibility
# -------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# -------------------------------------------------------------
# Main Ablation Study (5 Runs)
# -------------------------------------------------------------
def run_component_ablation(
    cfg_path="configs/config.yaml",
    n_eval_docs=100,
    save_path="artifacts/component_ablation.csv"
):
    """
    Reproduce the 5-run component ablation described in the paper.
    Runs:
        1. No clustering → take first 40 raw sentences
        2. Extractive only
        3. Cosine distance instead of Euclidean
        4. Abstractive-only (whole document)
        5. Full pipeline (extractive + abstractive)
    """

    # Load config
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])

    ds = load_dataset(cfg["dataset"]["name"])["test"]

    preprocess_cfg = cfg["preprocess"]
    embed_model = cfg["extractive"]["embedding_model"]
    distance_metric = cfg["extractive"]["distance_metric"]
    K = 40  # Fixed for ablation as in paper

    llm_model = cfg["abstractive"]["model"]
    sys_prompt = cfg["abstractive"]["system_prompt"]
    user_prompt = cfg["abstractive"]["user_prompt_template"]

    embedder = Embedder(embed_model)

    runs = [
        {"id": 1, "desc": "No clustering (direct 40 raw sentences)"},
        {"id": 2, "desc": "Extractive only (no abstraction)"},
        {"id": 3, "desc": "Cosine distance instead of Euclidean"},
        {"id": 4, "desc": "Abstractive-only (whole document to LLM)"},
        {"id": 5, "desc": "Full pipeline (extractive + abstractive)"},
    ]

    final_results = []

    # ---------------------------------------------------------
    # Loop through ablation runs
    # ---------------------------------------------------------
    for run in runs:
        print(f"\n=== Run-{run['id']}: {run['desc']} ===")
        preds, refs = [], []

        for i in tqdm(range(min(n_eval_docs, len(ds)))):
            article = ds[i]["article"]
            gold = ds[i]["abstract"]

            raw_sents, clean_sents, raw_map_idxs = preprocess_document(article, preprocess_cfg)

            if not clean_sents:
                continue

            embs = embedder.encode(clean_sents)
            K_eff = min(K, len(clean_sents))

            # --------------------------
            # Run-1: No clustering
            # --------------------------
            if run["id"] == 1:
                selected = raw_sents[:K_eff]
                extract = " ".join(selected)
                abstr = generate_abstract_gpt(extract, sys_prompt, user_prompt, model=llm_model)

            # --------------------------
            # Run-2: Extractive only
            # --------------------------
            elif run["id"] == 2:
                idxs_clean = kmeans_centroid_selection(embs, K_eff, cfg["seed"], distance_metric)
                idxs_raw = [raw_map_idxs[j] for j in idxs_clean]
                extract = " ".join(raw_sents[j] for j in idxs_raw)
                abstr = extract  # no GPT

            # --------------------------
            # Run-3: Cosine instead of Euclidean
            # --------------------------
            elif run["id"] == 3:
                idxs_clean = kmeans_centroid_selection(embs, K_eff, cfg["seed"], "cosine")
                idxs_raw = [raw_map_idxs[j] for j in idxs_clean]
                extract = " ".join(raw_sents[j] for j in idxs_raw)
                abstr = generate_abstract_gpt(extract, sys_prompt, user_prompt, model=llm_model)

            # --------------------------
            # Run-4: Abstractive only
            # --------------------------
            elif run["id"] == 4:
                abstr = generate_abstract_gpt(article, sys_prompt, user_prompt, model=llm_model)

            # --------------------------
            # Run-5: Full pipeline
            # --------------------------
            elif run["id"] == 5:
                idxs_clean = kmeans_centroid_selection(embs, K_eff, cfg["seed"], distance_metric)
                idxs_raw = [raw_map_idxs[j] for j in idxs_clean]
                extract = " ".join(raw_sents[j] for j in idxs_raw)
                abstr = generate_abstract_gpt(extract, sys_prompt, user_prompt, model=llm_model)

            preds.append(abstr)
            refs.append(gold)

        # Compute final metrics
        r = compute_rouge(preds, refs)
        b = compute_bertscore(preds, refs, model=cfg["eval"]["bertscore_model"])

        final_results.append({
            "Run": run["id"],
            "Description": run["desc"],
            **r,
            "BERTScore": round(b * 100, 2)
        })

    # Save to CSV
    df = pd.DataFrame(final_results)
    df.to_csv(save_path, index=False)
    print("\nAblation study complete. Results saved to:", save_path)
    print(df)

    return df


# -------------------------------------------------------------
# CLI entrypoint
# -------------------------------------------------------------
if __name__ == "__main__":
    run_component_ablation()
