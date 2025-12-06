# evaluation/metrics.py
from evaluate import load
from rouge_score import rouge_scorer
import numpy as np

rouge = load("rouge")
bertscore = load("bertscore")
ROUGE = rouge_scorer.RougeScorer(["rouge1","rouge2","rougeL"], use_stemmer=True)

def compute_rouge(preds, refs):
    out = rouge.compute(predictions=preds, references=refs, use_stemmer=True)
    return {k: round(v * 100, 2) for k, v in out.items()}

def compute_bertscore(preds, refs, model="distilbert-base-uncased"):
    res = bertscore.compute(predictions=preds, references=refs, model_type=model)
    return float(np.mean(res["f1"]) * 100)

def rouge_avg_recall(pred, ref):
    scores = ROUGE.score(ref, pred)
    return (scores["rouge1"].recall + scores["rouge2"].recall + scores["rougeL"].recall) / 3
