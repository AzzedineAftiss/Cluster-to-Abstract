# ============================================================
# seed_runner.py
# Run full pipeline across multiple seeds and compute
# mean ± std + 95% CI for ROUGE and BERTScore
# ============================================================

import os, random, numpy as np, torch, yaml
from tqdm import tqdm
from datasets import load_dataset
from scipy.stats import t
import pandas as pd

from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection
from abstractive.gpt_summarizer import generate_abstract_gpt
from evaluation.metrics import compute_rouge, compute_bertscore


SEEDS = [32, 42, 46, 53, 63]


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_single_seed(cfg, seed, n_docs):
    set_seeds(seed)

    ds = load_dataset(cfg["dataset"]["name"])
    test = ds[cfg["dataset"]["splits"]["test"]].select(range(n_docs))

    embedder = Embedder(cfg["extractive"]["embedding_model"])

    preds, refs = [], []

    for i in tqdm(range(len(test)), desc=f"Seed={seed}"):
        body = test[i]["article"]
        gold = test[i]["abstract"]

        raw_sents, clean_sents, raw_map_idxs = preprocess_document(body, cfg["preprocess"])
        if not clean_sents:
            continue

        embs = embedder.encode(clean_sents)
        K = cfg["extractive"]["K_opt"]

        idxs_clean = kmeans_centroid_selection(
            embs, min(K, len(clean_sents)), seed, cfg["extractive"]["distance_metric"]
        )
        idxs_raw = [raw_map_idxs[j] for j in idxs_clean]

        extract = " ".join(raw_sents[j] for j in idxs_raw)

        abstr = generate_abstract_gpt(
            extract,
            cfg["abstractive"]["system_prompt"],
            cfg["abstractive"]["user_prompt_template"],
            model=cfg["abstractive"]["model"],
            temperature=cfg["abstractive"]["temperature"],
            top_p=cfg["abstractive"]["top_p"],
            max_tokens=cfg["abstractive"]["max_tokens"],
        )

        preds.append(abstr)
        refs.append(gold)

    r = compute_rouge(preds, refs)
    b = compute_bertscore(preds, refs, model=cfg["eval"]["bertscore_model"])

    return {"seed": seed, **r, "bertscore": b}


def compute_ci(values):
    mean = np.mean(values)
    std = np.std(values, ddof=1)
    N = len(values)
    ci = t.ppf(0.975, N - 1) * std / np.sqrt(N)
    return mean, std, (mean - ci, mean + ci)


def run_all_seeds(cfg_path="configs/config.yaml", n_docs=200):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    os.makedirs("artifacts/seed_runs", exist_ok=True)

    results = []
    for seed in SEEDS:
        stats = run_single_seed(cfg, seed, n_docs)
        results.append(stats)

    df = pd.DataFrame(results)
    df.to_csv("artifacts/seed_runs/raw_seed_scores.csv", index=False)

    # Compute mean, std, CI
    metrics = ["rouge1", "rouge2", "rougeL", "bertscore"]
    summary_rows = []

    for m in metrics:
        mean, std, ci = compute_ci(df[m])
        summary_rows.append({
            "metric": m,
            "mean": mean,
            "std": std,
            "CI_low": ci[0],
            "CI_high": ci[1],
        })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv("artifacts/seed_runs/summary_seed_scores.csv", index=False)

    print("\n=== Seed Averaging Completed ===")
    print(summary)


if __name__ == "__main__":
    run_all_seeds()
