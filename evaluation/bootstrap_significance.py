import numpy as np
import pandas as pd
from tqdm import tqdm
from rouge_score import rouge_scorer


# ===========================================================
#   HELPER: Compute ROUGE for each document (no averaging)
# ===========================================================
scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def compute_rouge_list(df, sys_col, metric):
    scores = []
    for ref, pred in zip(df["gold"], df[sys_col]):
        r = scorer.score(ref, pred)[metric].fmeasure
        scores.append(r)
    return np.array(scores)


# ===========================================================
#   BOOTSTRAP SIGNIFICANCE TESTING
# ===========================================================
def bootstrap_p_value(scoresA, scoresB, n_samples=10_000):
    diffs = scoresA - scoresB
    n = len(diffs)

    count_le_zero = 0
    for _ in range(n_samples):
        sample = np.random.choice(diffs, size=n, replace=True)
        if sample.mean() <= 0:
            count_le_zero += 1

    return count_le_zero / n_samples


# ===========================================================
#   FULL SIGNIFICANCE ANALYSIS
# ===========================================================
def run_significance(df):
    baselines = [col for col in df.columns if col not in ["gold", "proposed"]]

    results = []

    print("[INFO] Running paired bootstrap significance tests...")

    # Proposed system scores
    prop_r1 = compute_rouge_list(df, "proposed", "rouge1")
    prop_r2 = compute_rouge_list(df, "proposed", "rouge2")
    prop_rL = compute_rouge_list(df, "proposed", "rougeL")

    for base in tqdm(baselines):
        base_r1 = compute_rouge_list(df, base, "rouge1")
        base_r2 = compute_rouge_list(df, base, "rouge2")
        base_rL = compute_rouge_list(df, base, "rougeL")

        results.append({
            "Baseline": base,
            "p_ROUGE-1": bootstrap_p_value(prop_r1, base_r1),
            "p_ROUGE-2": bootstrap_p_value(prop_r2, base_r2),
            "p_ROUGE-L": bootstrap_p_value(prop_rL, base_rL),
        })

    return pd.DataFrame(results)


# ===========================================================
#   CLI SCRIPT USAGE
# ===========================================================
if __name__ == "__main__":
    df = pd.read_csv("artifacts/final_summaries.csv")  # example path

    sig_table = run_significance(df)
    sig_table.to_csv("artifacts/significance_table.csv", index=False)

    print("\n=== SIGNIFICANCE TABLE ===")
    print(sig_table)
