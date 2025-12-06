# inference.py

import argparse
import yaml
import torch
import numpy as np
import random

from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection
from abstractive.gpt_summarizer import generate_abstract_gpt


# ---------------------------------------------------------
# HELPER: set global deterministic seeds
# ---------------------------------------------------------
def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------
# OPTIONAL: Local LLaMA/Mistral (Unsloth)
# ---------------------------------------------------------
def load_local_llm(model_name):
    """Loads local LLM via Unsloth if model name indicates llama or mistral."""
    if "llama" in model_name.lower() or "mistral" in model_name.lower():
        from unsloth import FastLanguageModel
        print(f"[INFO] Loading local model via Unsloth → {model_name}")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name,
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True,
        )
        model = FastLanguageModel.for_inference(model)
        return model, tokenizer
    return None, None


def generate_local_llm_summary(model, tokenizer, extracted_text):
    """Generation for local models via Unsloth."""
    alpaca_prompt = f"""
### Instruction:
Write a PubMed-style abstract ONLY from the evidence.

### Input:
{extracted_text}

### Response:
"""

    inputs = tokenizer(
        alpaca_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    ).to("cuda")

    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        use_cache=True
    )
    raw = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "### Response:" in raw:
        return raw.split("### Response:")[1].strip()
    return raw.strip()


# ---------------------------------------------------------
# INFERENCE FUNCTION
# ---------------------------------------------------------
def run_inference(text=None, file=None, cfg_path="configs/config.yaml", save=False):

    # -------------------------------------------
    # Load configuration
    # -------------------------------------------
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    set_seeds(cfg["seed"])

    preprocess_cfg = cfg["preprocess"]
    embed_model = cfg["extractive"]["embedding_model"]
    dist = cfg["extractive"]["distance_metric"]
    K = cfg["extractive"]["k_grid"][3]   # Default K ~ 40

    llm = cfg["abstractive"]["model"]
    system_prompt = cfg["abstractive"]["system_prompt"]
    user_prompt_template = cfg["abstractive"]["user_prompt_template"]

    temp = cfg["abstractive"]["temperature"]
    top_p = cfg["abstractive"]["top_p"]
    max_tokens = cfg["abstractive"]["max_tokens"]

    # -------------------------------------------
    # Load input text
    # -------------------------------------------
    if file:
        with open(file, "r", encoding="utf-8") as f:
            document = f.read()
    else:
        document = text

    if not document:
        raise ValueError("No input text provided!")

    print("\n[INFO] Running inference on input text...\n")

    # -------------------------------------------
    # 1. Preprocessing
    # -------------------------------------------
    raw_sents, clean_sents, raw_map_idxs = preprocess_document(document, preprocess_cfg)

    if not clean_sents:
        raise ValueError("Preprocessing removed all sentences. Input is too short or empty.")

    # -------------------------------------------
    # 2. Embedding model
    # -------------------------------------------
    embedder = Embedder(embed_model)
    embs = embedder.encode(clean_sents)

    # -------------------------------------------
    # 3. Extractive Centroid Selection
    # -------------------------------------------
    K_eff = min(K, len(clean_sents))

    idxs_clean = kmeans_centroid_selection(embs, K_eff, cfg["seed"], dist)
    idxs_raw = [raw_map_idxs[j] for j in idxs_clean]

    extractive = " ".join(raw_sents[j] for j in idxs_raw)

    print("\n=== Extractive Summary (Centroid-Based) ===\n")
    print(extractive)
    print("\n===========================================\n")

    # -------------------------------------------
    # 4. Abstractive Summarization
    # -------------------------------------------
    # Choose GPT vs Local LLaMA/Mistral
    if "gpt" in llm.lower():
        abstractive = generate_abstract_gpt(
            extractive,
            system_prompt,
            user_prompt_template,
            model=llm,
            temperature=temp,
            top_p=top_p,
            max_tokens=max_tokens
        )
    else:
        model, tokenizer = load_local_llm(llm)
        abstractive = generate_local_llm_summary(model, tokenizer, extractive)

    print("\n=== Final Abstractive Summary ===\n")
    print(abstractive)
    print("\n=================================\n")

    # -------------------------------------------
    # Save result
    # -------------------------------------------
    if save:
        os.makedirs("outputs", exist_ok=True)
        with open("outputs/generated_summary.txt", "w", encoding="utf-8") as f:
            f.write(abstractive)
        print("[INFO] Saved summary to outputs/generated_summary.txt")

    return abstractive


# ---------------------------------------------------------
# CLI ENTRY
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--text", type=str, help="Direct input text for summarization.")
    parser.add_argument("--file", type=str, help="Path to text file containing a document.")
    parser.add_argument("--save", action="store_true", help="Save output summary to file.")

    args = parser.parse_args()

    run_inference(text=args.text, file=args.file, save=args.save)
