import pandas as pd
import numpy as np


def prepare_human_eval(
    df_path="artifacts/final_summaries.csv",
    output_path="artifacts/human_eval_sheet.csv",
    n_samples=50,
    seed=42
):
    df = pd.read_csv(df_path)

    # Sample 50 examples deterministically
    df = df.sample(n=n_samples, random_state=seed)

    rows = []

    for _, row in df.iterrows():

        rows.append({
            "Document ID": row.get("doc_id", None),

            # Gold and System summaries
            "Source Text (Excerpt)": row["article"][:1800] + "...",
            "Gold Summary": row["gold"],
            "System Summary": row["proposed"],

            # Human rating criteria (to be filled by annotators)
            "Consistency (1–5)": "",
            "Informativeness (1–5)": "",
            "Fluency (1–5)": "",
            "Coherence (1–5)": "",
            "Overall Score (1–5)": "",
            "Comments": ""
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(output_path, index=False)

    print(f"[INFO] Human evaluation template saved at: {output_path}")


if __name__ == "__main__":
    prepare_human_eval()
