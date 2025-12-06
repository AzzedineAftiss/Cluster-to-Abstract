### 📘 Cluster-to-Abstract
Centroid-Guided Extraction with LLM Refinement for Long Biomedical Summarization

This repository contains the full implementation of Cluster-to-Abstract, a hybrid summarization framework that combines unsupervised centroid-based extraction with zero-shot LLM abstraction (GPT-4o-mini, LLaMA, Mistral) for long biomedical documents such as PubMed articles.
The codebase is designed with complete reproducibility, including preprocessing, clustering, ablations, statistical testing, human evaluation, and generalization experiments.

### 🚀 Features


* Unsupervised extractive stage using MiniLM embeddings + K-Means clustering.

* Zero-shot abstractive stage using GPT-4o-mini (API), or local LLaMA/Mistral via Unsloth.

* Automatic K-selection through diminishing-returns analysis.

* Comprehensive ablation studies.

* Bootstrap significance testing (10k resamples)

* Faithfulness evaluation (Entity preservation, Number preservation, SummaC-ZS).

* Human evaluation pipeline

* Cross-corpus generalization (CORD-19)

* 
Fully reproducible experiments with YAML configs and fixed seeds.

## 📦 Installation

```
git clone https://github.com/AzzedineAftiss/Cluster-to-Abstract.git
cd Cluster-to-Abstract
pip install -r requirements.txt
```

## ⚙️ Project Structure
```
Cluster-to-Abstract/
│
├── abstractive/
│   └── gpt_summarizer.py
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── preprocess.py
│   └── utils.py
│
├── evaluation/
│   ├── metrics.py
│   ├── generalization.py
│   ├── faithfulness.py
│   ├── bootstrap_significance.py
│   ├── human_eval_prep.py
│   ├── human_eval_aggregate.py
│   ├── seed_runner.py
│   ├── ofat_runner.py
│   └── arch_ablation.py
│
├── extractive/
│   ├── clustering.py
│   ├── embeddings.py
│   ├── tune_k.py
│   └── embedding_model_tuning.py
│
├── plots/
│   └── plot_k_curve.py
│
├── artifacts/
│   └── (generated experiment outputs)
│
├── inference.py
├── main.py
├── requirements.txt
└── README.md

```




## 🧪 Running Experiments

All experiments are fully scripted.
Below is the complete list of commands used to reproduce the paper.

## ▶️ Run the Proposed Method
```
python main.py
```
## 🔍 1. One-Factor-At-a-Time Ablations (OFAT)

#### LLM Comparison Sweep
```
python evaluation/ofat_runner.py --factor llm --n_docs 100
```

#### Embedding Model Sweep
```
python evaluation/ofat_runner.py --factor embedding --n_docs 100
```

#### Cluster Size (K) Sweep
```
python evaluation/ofat_runner.py --factor K  --n_docs 100
```

#### prompt Sweep 
```
python evaluation/ofat_runner.py --factor prompt  --n_docs 100
```




## 🧱 2. Architectural Ablation

Evaluates the contribution of each module (clustering, extraction, abstraction).
```
python evaluation/arch_ablation.py
```


## 🎲 3. Multi-Seed Evaluation

Runs the full system under 5 seeds and computes mean ± std + 95% CI.
```
python evaluation/seed_runner.py
```




## 📊 4. Bootstrap Significance Testing (10k resamples)

```
python evaluation/bootstrap_significance.py
```



## 🧬 5. Faithfulness Evaluation

(Entity preservation, number preservation, SummaC-ZS)

```
python evaluation/faithfulness.py
```

## 👨‍⚕️ 6. Human Evaluation Pipeline

Prepare annotation sheet:
```
python evaluation/human_eval_prep.py
```

Aggregate ratings after annotation:
```
python evaluation/human_eval_aggregate.py
```



## 🌐 7. Cross-Corpus Generalization (CORD-19)
```
python evaluation/generalization.py
```
## 📉 8. Plot K-Selection Curve
```
python plots/plot_k_curve.py --curve_csv artifacts/k_tuning_curve.csv
```

## 📝 9. Inference on Custom Document
```
python inference.py --file input.txt
```



## 🧠 Example Workflow

A typical full experiment run looks like:
```
python main.py                          # Run full pipeline (extract → abstract → evaluate)
python plots/plot_k_curve.py            # Visualize diminishing return
python evaluation/ofat_runner.py --factor embedding
python evaluation/arch_ablation.py
python evaluation/bootstrap_significance.py
python evaluation/faithfulness.py
python evaluation/generalization.py
```


## 📄 Citation

If you use this repository, please cite:
<!-- 
Aftiss A., , 2025.

```bibtex
@article{aftiss2025,
  title={Cluster-to-Abstract: Centroid-Guided Extraction with LLM Refinement for Long Biomedical Summarization},
  author={Smith, John A and Lee, Rebecca K},
  journal={Journal of Artificial Intelligence Research},
  volume={58},
  number={4},
  pages={1123--1145},
  year={2023},
  doi={10.1234/jair.2023.56789}
}
This is a comment in GitHub Markdown -->


## 🤝 Acknowledgments

This work was conducted as part of ongoing research in biomedical NLP, with thanks to contributors and open-source tool developers.















