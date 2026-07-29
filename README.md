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
| **Random Forest** | 97.4% | **98.4%** | **0.61%** |
| XGBoost | 97.0% | 97.7% | 0.61% |
| GraphSAGE (GNN) | 91.6% | 93.5% | 2.40% |
| Autoencoder (unsupervised) | 69.8% | 71.0% | 1.11% |
| Naive Bayes | 66.6% | 69.4% | 14.5% |
| Isolation Forest | 38.7% | 42.1% | 12.5% |

- Behavioral features carry **84.6%** of the model's decisions (SHAP).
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

- **Python 3.10, 3.11, or 3.12 recommended.** Newer versions (e.g. 3.14) also work
  once the dependencies install; if a package fails to build on a very new
  version, use 3.12.
- ~8 GB RAM. No GPU or PyTorch needed.

Check your version (on Windows the command is usually `py`):
```
py --version
```

## 3. Environment setup

Windows (PowerShell):
```powershell
cd network-anomaly-behavioral
py -m venv venv
venv\Scripts\activate
py -m pip install --upgrade pip
py -m pip install -r requirements.txt
```

macOS / Linux:
```bash
cd network-anomaly-behavioral
python -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Windows note: if activation is blocked, run once
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. If
status messages fail to print, set `$env:PYTHONUTF8 = 1` before running.

## 4. Datasets

The three benchmark datasets are provided with this submission, so the project
can be run without external downloads. Place them under `data/raw/` exactly as
shown below (if supplied as a zip, extract it there):

    data/raw/
    ├── KDDTrain+.txt                          # NSL-KDD (train)
    ├── KDDTest+.txt                           # NSL-KDD (unseen-attack test)
    ├── UNSW-NB15/
    │   ├── UNSW-NB15_1.csv ... UNSW-NB15_4.csv
    │   └── NUSW-NB15_features.csv             # note the "NUSW" spelling
    └── MachineLearningCVE/
        └── *.csv                              # CICIDS2017 day CSVs

The datasets are large and their redistribution is restricted, so they are not
committed to this Git repository; they are provided separately with the
submission. Official sources, for reference and further reading:

- **NSL-KDD** — https://www.kaggle.com/datasets/hassan06/nslkdd
- **UNSW-NB15** — https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **CICIDS2017** — https://www.unb.ca/cic/datasets/ids-2017.html

Paths can be adjusted in `src/config.py`.

## 5. Run the project

From the repository root, in order (use `py` on Windows, `python` on macOS/Linux):

```bash
# 1. build the dataset + exploratory analysis + quality checks
py main.py --stage all

# 2. supervised models (main results): RF / XGBoost / NB on the 3 feature sets
py experiments/train_supervised_models.py

# 3. the wider feature-set comparison (also saves the models SHAP needs)
py experiments/compare_feature_sets.py

# 4. the other models
py experiments/train_graph_model.py
py experiments/train_autoencoder.py

# 5. analyses used in the report
py experiments/feature_attribution_shap.py
py experiments/evaluate_zero_day.py
py experiments/evaluate_cross_dataset.py
```

`main.py` must run first — it creates the processed files every experiment reads.
Run `compare_feature_sets.py` before `feature_attribution_shap.py`, since SHAP
loads the models it saves.

## 6. Where results appear

| Output | Location |
|--------|----------|
| Processed datasets, feature groups | `data/processed/` |
| Supervised results table | `data/processed/supervised_results.csv` |
| Trained models | `outputs/models/*.joblib` |
| Figures | `outputs/figures/` |
| Per-stage CSV reports | `outputs/reports/` |

## 7. Notes on scope

- A fixed random seed (`random_state=42`) makes runs repeatable.
- The supervised comparison uses a stratified 50,000-flow subsample
  (40,000 train / 10,000 test) for tractability on a single CPU; raise the
  sample sizes and tuning grids in `src/config.py` and
  `src/models/classifiers.py` for larger runs.
- Imputed values are clipped to each feature's observed range for stability.
- Pooled performance is strong; cross-network transfer is limited and discussed
  openly in the report.

## 8. Report

The written report is in `report/main.tex`, with figures in `report/figures/`.
Compile with Overleaf or `pdflatex main.tex`.
