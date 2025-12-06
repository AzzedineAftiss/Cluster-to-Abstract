import os, yaml, pandas as pd
from data.utils import load_pubmed, sample_indices
from extractive.tune_k import tune_K_holdout


def run_embedding_model_tuning(cfg_path="configs/config.yaml"):
    """
    Evaluates all embedding models using the same K-selection procedure.
    Produces:
        artifacts/embedding_tuning/*_raw.csv
        artifacts/embedding_tuning/*_curve.csv
        artifacts/embedding_tuning_summary.csv
    """

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    ds = load_pubmed(cfg["dataset"]["name"], seed=cfg["seed"])
    val = ds[cfg["dataset"]["splits"]["val"]]

    ids = sample_indices(
        len(val),
        cfg["dataset"]["k_tune_val_subsample"],
        cfg["seed"]
    )

    embedding_models = cfg["extractive"]["embedding_candidates"]

    os.makedirs("artifacts/embedding_tuning", exist_ok=True)

    summary_rows = []

    for model in embedding_models:
        print(f"\nEvaluating embedding model: {model}\n{'-'*40}")

        df, curve, K_opt = tune_K_holdout(
            dataset_split=val,
            preprocess_cfg=cfg["preprocess"],
            embed_model=model,
            distance_metric=cfg["extractive"]["distance_metric"],
            seed=cfg["seed"],
            k_grid=cfg["extractive"]["k_grid"],
            gain_eps=cfg["extractive"]["k_gain_eps"],
            val_subsample_ids=ids,
        )

        df.to_csv(f"artifacts/embedding_tuning/{model}_raw.csv", index=False)
        curve.to_csv(f"artifacts/embedding_tuning/{model}_curve.csv", index=False)

        best_val = float(curve.loc[curve["K"] == K_opt, "rouge_avg"].values[0])

        summary_rows.append({
            "Model": model,
            "K_opt": K_opt,
            "Avg_ROUGE_Recall": round(best_val * 100, 2),
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv("artifacts/embedding_tuning_summary.csv", index=False)
    print(summary_df)

    return summary_df


if __name__ == "__main__":
    run_embedding_model_tuning()
