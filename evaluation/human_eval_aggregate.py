import pandas as pd

def aggregate_human_eval(csv_path="artifacts/human_eval_results.csv"):

    df = pd.read_csv(csv_path)

    criteria = [
        "Consistency (1–5)",
        "Informativeness (1–5)",
        "Fluency (1–5)",
        "Coherence (1–5)"
    ]

    # Convert columns to numeric (in case annotators wrote text)
    df[criteria] = df[criteria].apply(pd.to_numeric, errors='coerce')

    summary = df[criteria].agg(["mean", "std"]).T
    summary["mean ± std"] = (
        summary["mean"].round(2).astype(str)
        + " ± "
        + summary["std"].round(2).astype(str)
    )

    print("\n=== Human Evaluation Results (Aggregated) ===\n")
    print(summary["mean ± std"])

    return summary


if __name__ == "__main__":
    aggregate_human_eval()
