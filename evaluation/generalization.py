import os
import random
import numpy as np
import torch
import yaml
from tqdm import tqdm
from datasets import load_dataset, load_from_disk

from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection
from abstractive.gpt_summarizer import generate_abstract_gpt
from evaluation.metrics import compute_rouge, compute_bertscore


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)




def evaluate_cord19_generalization(
    cfg_path="configs/config.yaml",
    dataset_name="allenai/cord19",
    split="train",
    n_eval=300
):
    """
    Evaluates generalization of the pipeline on the CORD-19 dataset.
    Automatically adapts fields and document structure.
    """

    # Load config
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    set_seeds(cfg["seed"])

    preprocess_cfg = cfg["preprocess"]
    embed_model = cfg["extractive"]["embedding_model"]
    distance = cfg["extractive"]["distance_metric"]
    K = cfg["extractive"]["k_grid"][3]   # Default K = 40

    sys_prompt = cfg["abstractive"]["system_prompt"]
    user_prompt = cfg["abstractive"]["user_prompt_template"]
    llm = cfg["abstractive"]["model"]
    temp = cfg["abstractive"]["temperature"]
    top_p = cfg["abstractive"]["top_p"]
    max_tokens = cfg["abstractive"]["max_tokens"]

    # Load CORD-19
    ds = load_from_disk(dataset_name)[split]

    embedder = Embedder(embed_model)
    preds, refs = [], []

    print(f"\n[INFO] Evaluating generalization on CORD-19: {dataset_name} | split: {split}")

    for i in tqdm(range(min(n_eval, len(ds))), desc="CORD-19 evaluation"):

        # Extract fields
        body, gold = ds["article"], ds["abstract"]

        if not body or not gold:
            continue

        raw_sents, clean_sents, raw_map_idxs = preprocess_document(body, preprocess_cfg)

        if not clean_sents:
            continue

        embs = embedder.encode(clean_sents)

        K_eff = min(K, len(clean_sents))

        # Select centroid sentences
        idxs_clean = kmeans_centroid_selection(embs, K_eff, cfg["seed"], distance)
        idxs_raw = [raw_map_idxs[j] for j in idxs_clean]
        extractive = " ".join(raw_sents[j] for j in idxs_raw)

        # Abstractive summary
        abstr = generate_abstract_gpt(
            extractive,
            sys_prompt,
            user_prompt,
            model=llm,
            temperature=temp,
            top_p=top_p,
            max_tokens=max_tokens
        )

        preds.append(abstr)
        refs.append(gold)

    # Final metrics
    rouge_scores = compute_rouge(preds, refs)
    bert_f1 = compute_bertscore(preds, refs, model=cfg["eval"]["bertscore_model"])

    return {
        **rouge_scores,
        "BERTScore-F1": round(bert_f1 * 100, 2)
    }


if __name__ == "__main__":
    out = evaluate_cord19_generalization(
        dataset_name="cord19",
        split="train",
        n_eval=200
    )
    print("\n=== CORD-19 Generalization Results ===")
    print(out)
