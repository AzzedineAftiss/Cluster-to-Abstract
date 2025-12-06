# plots/plot_k_curve.py

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os


def plot_k_curve(curve_csv: str, out_png: str = "plots/k_curve.png", gain_eps: float = 0.03):
    # Load curve file (should contain K and rouge_avg)
    df = pd.read_csv(curve_csv)

    # Group by K and compute mean ROUGE recall
    curve = df.groupby("K")["rouge_avg"].mean().reset_index().sort_values("K")

    # Compute forward gain Δ = s(K+1) - s(K)
    curve["delta_fwd"] = curve["rouge_avg"].shift(-1) - curve["rouge_avg"]

    # Determine K_opt using diminishing-returns rule
    mask = curve["delta_fwd"] < gain_eps
    if mask.any():
        first_idx = int(mask.idxmax())
        prev_idx = max(0, first_idx - 1)
        K_opt = int(curve.loc[prev_idx, "K"])
    else:
        K_opt = int(curve.loc[curve["rouge_avg"].idxmax(), "K"])

    print(f"[INFO] Optimal K selected = {K_opt}")

    # ---- Plot ----
    plt.figure(figsize=(7, 5))
    plt.plot(curve["K"], curve["rouge_avg"], marker="o", linewidth=2, label="Average ROUGE Recall")

    # Highlight optimal K
    plt.axvline(x=K_opt, color="red", linestyle="--", linewidth=2,
                label=f"Selected K_opt = {K_opt}")

    plt.xlabel("Number of Clusters (K)", fontsize=12)
    plt.ylabel("Average ROUGE Recall", fontsize=12)
    plt.title("ROUGE Recall vs Number of Clusters (K)\n(Diminishing Returns Analysis)", fontsize=14)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()

    # Ensure folder exists
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=300)
    plt.close()

    print(f"[INFO] Plot saved → {out_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--curve_csv", type=str, required=True,
                        help="Path to k_tuning_curve.csv produced by tune_K_holdout")
    parser.add_argument("--output", type=str, default="plots/k_curve.png",
                        help="Output PNG path")

    args = parser.parse_args()

    plot_k_curve(args.curve_csv, args.output)
