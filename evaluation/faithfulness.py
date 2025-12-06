import re
import numpy as np
import pandas as pd
import spacy
from collections import Counter
from summac.model_summac import SummaCConv


# =========================================================
# Load Biomedical NER Model
# =========================================================
try:
    NLP = spacy.load("en_ner_bionlp13cg_md")
except:
    NLP = spacy.load("en_core_sci_sm")  # fallback


NUM = re.compile(r"\b\d+(?:\.\d+)?\b")


# =========================================================
# Extract biomedical entities
# =========================================================
def extract_entities(text):
    return [ent.text.lower() for ent in NLP(text).ents]


# =========================================================
# Extract numeric values
# =========================================================
def extract_numbers(text):
    return NUM.findall(text)


# =========================================================
# Compute preservation of items (entities or numbers)
# =========================================================
def preservation(gold, pred):
    if not gold:
        return 1.0

    g = Counter(gold)
    p = Counter(pred)

    overlap = sum(min(g[e], p[e]) for e in g.keys())

    return overlap / len(gold)


# =========================================================
# Compute aggregate faithfulness metrics
# =========================================================
def compute_faithfulness(gold_list, pred_list):

    # SummaC model (factual consistency)
    model_conv = SummaCConv(
        models=["vitc"], 
        bins="percentile",
        granularity="sentence",
        nli_labels="e", 
        device="cuda",
        agg="mean"
    )

    entity_scores = []
    number_scores = []

    for gold, pred in zip(gold_list, pred_list):
        entity_scores.append(
            preservation(extract_entities(gold), extract_entities(pred))
        )
        number_scores.append(
            preservation(extract_numbers(gold), extract_numbers(pred))
        )

    # SummaC factual consistency score
    summac_res = model_conv.score(gold_list, pred_list)
    summac_score = float(np.mean(summac_res["scores"][0]))

    return {
        "entity_preservation": float(np.mean(entity_scores)),
        "number_preservation": float(np.mean(number_scores)),
        "summac_conv": summac_score,
    }


# =========================================================
# CLI Usage
# =========================================================
if __name__ == "__main__":
    df = pd.read_csv("artifacts/final_summaries.csv")

    gold_list = df["gold"].to_list()         # FIXED
    pred_list = df["proposed"].to_list()     # FIXED

    output = compute_faithfulness(gold_list, pred_list)

    print("\n=== Faithfulness Results ===")
    for k, v in output.items():
        print(f"{k}: {round(v,4)}")
