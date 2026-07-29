# Improving Network Anomaly Detection Using Behavioral Features
### A Cross-Dataset Study

**Author:** Fadi Kees — Data Science Laboratory, University of Haifa (ID 324222512)

This project tests whether **behavioral** network features — describing *how* a
connection behaves (byte/packet rates, timing, error rates) — detect malicious
traffic better, and with fewer false alarms, than **non-behavioral (contextual)**
identity features (service, connection state). Three public benchmarks are merged
into one unified dataset, and six models across five learning paradigms are
compared on behavioral, non-behavioral, and combined feature sets.

**Research question:** *How can behavioral network features improve detection of
malicious traffic while reducing false positives, and how much do they add beyond
non-behavioral flow-context features?*

## Headline results

| Model | Behavioral F1 | Combined F1 | Combined FPR |
|-------|:---:|:---:|:---:|
| **Random Forest** | 97.5% | **98.4%** | **0.56%** |
| XGBoost | 96.9% | 97.6% | 0.84% |
| GraphSAGE (GNN) | 91.3% | 93.3% | 2.35% |
| Autoencoder (unsupervised) | 61.4% | 62.7% | 9.7% |
| Naive Bayes | 66.6% | 69.4% | 14.5% |
| Isolation Forest | 40.8% | 38.7% | 12.7% |

- Behavioral features carry ~86% of the model's decisions (SHAP).
- Non-behavioral features alone reach only ~70% F1, at a much higher FPR.
- Every learned transform is fitted on the training split only, so scores reflect
  genuine generalization; the decision threshold is tuned on the training set.
- Cross-network transfer (train on two datasets, test on a third) is limited and
  reported honestly.

## 1. Repository structure

```
network-anomaly-behavioral/
├── main.py                          # ENTRY POINT: build dataset -> analysis -> quality checks
├── requirements.txt
├── README.md
│
├── src/
│   ├── config.py                    # paths + parameters
│   ├── data/
│   │   ├── load_datasets.py         # read the 3 datasets, map to one schema
│   │   └── preprocessing.py         # clean, impute, transform, encode, scale
│   ├── analysis/
│   │   ├── exploratory_analysis.py  # distribution / correlation plots
│   │   ├── data_quality_checks.py   # balance, source-bias, leakage-risk checks
│   │   └── feature_ranking.py       # mutual-information ranking + feature groups
│   └── models/
│       ├── classifiers.py           # Isolation Forest, Naive Bayes, RF, XGBoost
│       ├── graph_neural_network.py  # GraphSAGE-style GNN
│       ├── autoencoder.py           # reconstruction-error detector
│       ├── modeling_pipeline.py     # preprocessing+model pipeline, threshold tuning
│       └── evaluation.py            # metrics, confusion matrix, ROC/PR curves
│
├── experiments/
│   ├── train_supervised_models.py   # RF / XGBoost / NB across the 3 feature sets
│   ├── compare_feature_sets.py      # wider behavioral vs contextual comparison
│   ├── train_graph_model.py         # the GNN
│   ├── train_autoencoder.py         # the autoencoder
│   ├── feature_attribution_shap.py  # SHAP feature attribution
│   ├── evaluate_cross_dataset.py    # train on two datasets, test on the third
│   └── evaluate_zero_day.py         # unseen-attack recall on KDDTest+
│
├── report/
│   ├── main.tex
│   └── figures/
├── data/                            # (git-ignored) raw in, processed out
└── outputs/                         # (git-ignored) models, figures, reports
```

### What each file does

| File | Purpose |
|------|---------|
| `main.py` | Builds the unified dataset and runs the exploratory analysis and data-quality checks. Run first. |
| `src/config.py` | Every path, dataset setting, and tunable parameter in one place. |
| `src/data/load_datasets.py` | Loads the three datasets and maps their raw columns onto the shared 22-feature behavioral schema. |
| `src/data/preprocessing.py` | Cleans the merged data, imputes structural gaps, log-transforms, encodes, and scales it for the exploratory stages. |
| `src/analysis/exploratory_analysis.py` | Distribution, correlation, and class-separation plots. |
| `src/analysis/data_quality_checks.py` | Class balance, per-source attack-rate bias, leakage risk, and low-variance checks. |
| `src/analysis/feature_ranking.py` | Ranks features by mutual information and defines the behavioral / non-behavioral / combined groups. |
| `src/models/classifiers.py` | Isolation Forest, Naive Bayes, Random Forest, and XGBoost. |
| `src/models/graph_neural_network.py` | A GraphSAGE-style network over a flow-similarity graph (NumPy — no GPU needed). |
| `src/models/autoencoder.py` | An autoencoder trained on normal traffic; flags high reconstruction error. |
| `src/models/modeling_pipeline.py` | The preprocessing-plus-model pipeline: fits transforms on training data, rebuilds them inside each CV fold, and tunes the decision threshold. Produces the reported supervised results. |
| `src/models/evaluation.py` | Shared metrics, confusion matrices, and curves. |
| `experiments/*.py` | Each script reproduces one result in the report (see §5). |

## 2. Prerequisites

- **Python 3.10, 3.11, or 3.12.** If installation fails on a very new version, use 3.12.
- ~8 GB RAM. No GPU or PyTorch needed.

Check your version (on Windows the command is usually `py`):
```
py --version
```

## 3. Environment setup

```bash
cd network-anomaly-behavioral
python -m venv venv                 # Windows:  py -m venv venv
source venv/bin/activate            # Windows PowerShell:  venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows: if activation is blocked, run once
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again.

## 4. Get the datasets

Not included (large, restricted redistribution). Download each and place as shown:

```
data/raw/
├── KDDTrain+.txt                          # NSL-KDD (train)
├── KDDTest+.txt                           # NSL-KDD (unseen-attack test)
├── UNSW-NB15/
│   ├── UNSW-NB15_1.csv ... UNSW-NB15_4.csv
│   └── NUSW-NB15_features.csv             # note the "NUSW" spelling
└── MachineLearningCVE/
    └── *.csv                              # CICIDS2017 day CSVs
```

Sources: NSL-KDD (UNB), UNSW-NB15 (ACCS), CICIDS2017 (CIC). Paths in `src/config.py`.

## 5. Run the project

From the repository root, in order:

```bash
# 1. build the dataset + exploratory analysis + quality checks
python main.py --stage all

# 2. supervised models (main results): RF / XGBoost / NB on the 3 feature sets
python experiments/train_supervised_models.py

# 3. the other models
python experiments/train_graph_model.py
python experiments/train_autoencoder.py

# 4. analyses used in the report
python experiments/feature_attribution_shap.py
python experiments/evaluate_zero_day.py
python experiments/evaluate_cross_dataset.py
```

## 6. Where results appear

| Output | Location |
|--------|----------|
| Processed datasets, feature groups | `data/processed/` |
| Supervised results table | `data/processed/supervised_results.csv` |
| Trained models | `outputs/models/*.joblib` |
| Figures | `outputs/figures/` |
| Per-stage CSV reports | `outputs/reports/` |

## 7. Notes on scope

- A fixed random seed makes runs repeatable.
- For tractability on a single CPU the datasets are stratified-sampled and the
  tuning grids are compact; raise the sample sizes and grids in `src/config.py`
  and `src/models/classifiers.py` for larger runs.
- Imputed values are clipped to each feature's observed range for stability.
- Pooled performance is strong; cross-network transfer is limited and discussed
  openly in the report.

## 8. Report

`report/main.tex` with figures in `report/figures/`. Compile with Overleaf or
`pdflatex main.tex`.
