# main.py
import yaml
from data.utils import load_pubmed
from data.preprocess import preprocess_document
from extractive.embeddings import Embedder
from extractive.clustering import kmeans_centroid_selection
from abstractive.gpt_summarizer import generate_abstract_gpt
from evaluation.metrics import compute_rouge, compute_bertscore

def load_config():
    with open("configs/config.yaml") as f:
        return yaml.safe_load(f)

def main():
    cfg = load_config()

    ds = load_pubmed(cfg["dataset"]["name"])
    test = ds[cfg["dataset"]["splits"]["test"]]

    embedder = Embedder(cfg["extractive"]["embedding_model"])
    system_prompt = cfg["abstractive"]["system_prompt"]
    user_prompt = cfg["abstractive"]["user_prompt_template"]

    preds, refs = [], []

    for item in test:
        raw_sents, clean_sents, raw_map = preprocess_document(item["article"], cfg["preprocess"])
        embs = embedder.encode(clean_sents)
        K = min(cfg["extractive"]["k"], len(clean_sents))
        idxs = kmeans_centroid_selection(embs, K, cfg["seed"], cfg["extractive"]["distance_metric"])
        selected = [raw_sents[raw_map[j]] for j in idxs]

        extractive = " ".join(selected)
        abstr = generate_abstract_gpt(extractive, system_prompt, user_prompt)

        preds.append(abstr)
        refs.append(item["abstract"])

    test = test.add_column("generated_summaries", preds)
    test.save_to_disk("artifacts/final_summaries")
    test_df = test.to_pandas()
    test_df.to_csv("artifacts/final_summaries.csv", index=False)






    print("ROUGE:", compute_rouge(preds, refs))
    print("BERTScore:", compute_bertscore(preds, refs))

if __name__ == "__main__":
    main()
