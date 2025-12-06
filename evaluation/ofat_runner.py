import os
import random
import numpy as np
import torch
import yaml
import argparse
from tqdm import tqdm
from datasets import load_dataset

from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection
from abstractive.gpt_summarizer import generate_abstract_gpt
from evaluation.metrics import compute_rouge, compute_bertscore


# ============================================================
# HELPER: SET RANDOM SEEDS
# ============================================================
def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============================================================
# HELPER: LOAD LOCAL LLaMA/MISTRAL MODELS (UNSLOTH)
# ============================================================
def load_local_llm(model_name: str):
    """
    Load a local decoder using Unsloth if model_name indicates llama/mistral.
    """
    if "llama" in model_name.lower():
        from unsloth import FastLanguageModel
        print("[INFO] Loading LLaMA model via Unsloth...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.for_inference(model)  # Enable native 2x faster inference
        return model, tokenizer


    if "mistral" in model_name.lower():
        from unsloth import FastLanguageModel
        print("[INFO] Loading Mistral model via Unsloth...")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.for_inference(model)  # Enable native 2x faster inference
        return model, tokenizer

    return None, None  # Not a local model


def generate_local_llm_summary(model, tokenizer, max_seq_length, extracted_summary: str):
    """Generate summary using local llama/mistral Unsloth model."""
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

    ### Instruction:
    Write a PubMed-style abstract ONLY from the EVIDENCE below.\n
    Structure: Background → Objective → Methods → Results → Conclusion.\n
    Results (key numeric outcomes with exact values/p-values if present) → Conclusion.\n
    If a detail (e.g., p-value) is not in the evidence, omit it rather than inventing it.\n\n
    EVIDENCE:\n

    ### Input:
    {}

    ### Response:
    {}"""



    inputs = tokenizer(
        [
            alpaca_prompt.format(
                extracted_summary,  # input
                "",  # output - leave this blank for generation!
            )
        ],
        return_tensors="pt",
        truncation=True,  # Explicitly truncate long sequences
        max_length=max_seq_length  # Truncate to the model's max_seq_length
    )

    # Explicitly ensure input_ids and attention_mask do not exceed max_seq_length
    current_length = inputs["input_ids"].shape[1]
    if current_length > max_seq_length:
        inputs["input_ids"] = inputs["input_ids"][:, :max_seq_length]
        inputs["attention_mask"] = inputs["attention_mask"][:, :max_seq_length]

    inputs = {k: v.to("cuda") for k, v in inputs.items()}  # Move to CUDA after truncation

    outputs = model.generate(**inputs,
                             max_new_tokens=315,
                             use_cache=True
                             )
    summary_raw = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    try:
        summary_text = summary_raw.split("### Response:")[1].strip()
    except Exception:
        summary_text = summary_raw.strip()

    return summary_text



# ============================================================
# MAIN OFAT IMPLEMENTATION
# ============================================================
def run_ofat(
    cfg_path="configs/config.yaml",
    factor="embedding",
    factor_values=None,
    eval_split="test",
    n_eval_docs=200,
    save_dir="artifacts/ofat",
):
    """
    One-Factor-At-a-Time Ablation:
        - embedding model
        - distance metric
        - K (clusters)
        - prompt
        - llm (GPT-4o-mini vs LLaMA vs Mistral)
    """

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    set_seeds(cfg["seed"])

    # Load dataset
    ds = load_dataset(cfg["dataset"]["name"])
    split = ds[eval_split].select(range(min(n_eval_docs, len(ds[eval_split]))))

    preprocess_cfg = cfg["preprocess"]

    # Base configs
    base_embed = cfg["extractive"]["embedding_model"]
    base_dist = cfg["extractive"]["distance_metric"]
    base_K = cfg["extractive"]["k_grid"][3]
    base_llm = cfg["abstractive"]["model"]
    sys_prompt = cfg["abstractive"]["system_prompt"]
    user_tpl = cfg["abstractive"]["user_prompt_template"]

    temp = cfg["abstractive"]["temperature"]
    top_p = cfg["abstractive"]["top_p"]
    max_tokens = cfg["abstractive"]["max_tokens"]

    # ==================== FACTOR SETTINGS ====================
    sweeps = {
        "embedding": factor_values or [
            "all-mpnet-base-v2", "multi-qa-mpnet-base-dot-v1", "all-distilroberta-v1", "all-MiniLM-L12-v2", "all-MiniLM-L6-v2", "paraphrase-albert-small-v2", "paraphrase-TinyBERT-L6-v2", "msmarco-bert-base-dot-v5",

        ],



        "distance": factor_values or [
            "euclidean", "cosine"
        ],


        "K": factor_values or [
            10, 20, 30, 40, 50, 60, 70, 80
        ],


    "prompt": factor_values or [
        {
            "system": sys_prompt ,
            "user" : user_tpl,
        },
        {
            "system": "You are a helpful assistant.",
            "user": "Summarize the following text into a concise scientific abstract.\n\nText:\n<<<\n{EVIDENCE}\n>>>"}
        ],

        "llm": factor_values or [
            "gpt-4o-mini",
            "unsloth/llama-3-8b-instruct",
            "unsloth/mistral-7b-instruct"
        ],
    }

    values = sweeps[factor]

    os.makedirs(save_dir, exist_ok=True)

    results = []

    # ==================== MAIN LOOP ====================
    for val in values:
        print(f"\n=== OFAT {factor} = {val} ===")

        # Determine overrides
        if factor == "embedding":
            embed_model = val; dist = base_dist; K = base_K; llm = base_llm; prompt = user_tpl

        elif factor == "distance":
            embed_model = base_embed; dist = val; K = base_K; llm = base_llm; prompt = user_tpl

        elif factor == "K":
            embed_model = base_embed; dist = base_dist; K = int(val); llm = base_llm; prompt = user_tpl

        elif factor == "prompt":
            embed_model = base_embed; dist = base_dist; K = base_K; llm = base_llm; sys_prompt =val["system"]; prompt = val["user"]

        elif factor == "llm":
            embed_model = base_embed; dist = base_dist; K = base_K; llm = val; prompt = user_tpl

        embedder = Embedder(embed_model)

        # Load local LLaMA/Mistral model if needed
        local_model = None
        local_tokenizer = None


        if "llama" in llm.lower() or "mistral" in llm.lower():

            local_model, local_tokenizer = load_local_llm(llm)


        preds, refs = [], []

        # ==================== DOCUMENT LOOP ====================
        for i in tqdm(range(len(split)), desc=f"{factor}={val}"):
            body = split[i]["article"]; gold = split[i]["abstract"]

            raw_sents, clean_sents, raw_map_idxs = preprocess_document(body, preprocess_cfg)
            if not clean_sents:
                continue

            embs = embedder.encode(clean_sents)
            K_eff = min(K, len(clean_sents))

            idxs_clean = kmeans_centroid_selection(embs, K_eff, cfg["seed"], dist)
            idxs_raw = [raw_map_idxs[j] for j in idxs_clean]
            extractive = " ".join(raw_sents[j] for j in idxs_raw)

            # LLM CHOICE
            if "gpt" in llm.lower():
                abstr = generate_abstract_gpt(
                    extractive, sys_prompt, prompt,
                    model=llm, temperature=temp, top_p=top_p, max_tokens=max_tokens
                )

            else:
                max_seq_length = 2048
                abstr = generate_local_llm_summary(local_model, local_tokenizer, max_seq_length, extractive)


            preds.append(abstr)
            refs.append(gold)

        # Compute metrics
        rouge = compute_rouge(preds, refs)
        bert = compute_bertscore(preds, refs, model=cfg["eval"]["bertscore_model"])

        results.append({
            "factor": factor,
            "value": val,
            **rouge,
            "BERTScore": round(bert * 100, 2)
        })

    # Save
    import pandas as pd
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(save_dir, f"ofat_{factor}.csv"), index=False)
    print(df)

    return df


# ============================================================
# CLI MAIN ENTRYPOINT
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--factor", type=str, required=True,
                        choices=["embedding", "distance", "K", "prompt", "llm"],
                        help="Factor to sweep in OFAT ablation.")

    parser.add_argument("--n_docs", type=int, default=50,
                        help="Number of documents to evaluate.")

    args = parser.parse_args()

    run_ofat(
        factor=args.factor,
        n_eval_docs=args.n_docs,
    )
