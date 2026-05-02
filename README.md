# SVM People Record Deduplication

A production-grade machine learning pipeline that predicts whether two person records refer to the same individual. Built with scikit-learn SVM, served via FastAPI, and evaluated against both a standard benchmark and adversarial real-world failure cases.

---

## Table of Contents

- [Overview](#overview)
- [macOS Setup](#macos-setup)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [ML Design Principles](#ml-design-principles)
- [Feature Engineering](#feature-engineering)
- [Model Performance](#model-performance)
- [API Reference](#api-reference)
- [Quickstart](#quickstart)
- [Known Limitations](#known-limitations)

---

## Overview

Record deduplication (also called entity resolution) is the problem of determining whether two records from different sources describe the same real-world entity. This project solves the people variant: given two records containing name, date of birth, and address, predict whether they are the same person.

**Why this is hard:**
- The same person can appear as `"William Johnson"` in one system and `"Bill Johnson"` in another
- OCR errors produce `"jessika taylour"` instead of `"jessica taylor"`
- People move, so the same person has a completely different address across data sources
- Family members share addresses and surnames, creating confusable non-duplicates

**Approach:** Extract 15 pairwise similarity features across the record fields, then train a Support Vector Machine (SVM) with an RBF kernel to classify each pair as duplicate or not.

---

## macOS Setup

Complete instructions for a fresh Mac. If you already have Python 3.11+ and git installed, jump to [step 4](#4-clone-or-copy-the-project).

### Prerequisites

| Tool | Minimum version | Purpose |
|---|---|---|
| macOS | Ventura 13+ (Intel or Apple Silicon) | Host OS |
| Xcode Command Line Tools | Any | C compiler needed by some Python packages |
| Homebrew | Any | Package manager for Python and git |
| Python | 3.11+ | Runtime |
| git | Any | Clone the project |

---

### 1. Install Xcode Command Line Tools

Open **Terminal** (`Cmd+Space` → type `Terminal` → Enter) and run:

```bash
xcode-select --install
```

A dialog will appear asking to install the tools. Click **Install** and wait (~5 minutes). If you see `xcode-select: error: command line tools are already installed`, skip this step.

---

### 2. Install Homebrew

```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

Follow the on-screen prompts. When it finishes, Homebrew prints a **"Next steps"** section — run those two `eval` commands to add Homebrew to your shell PATH. They look like this (the exact path differs on Intel vs Apple Silicon):

```bash
# Apple Silicon (M1/M2/M3/M4):
echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> ~/.zprofile
eval "$(/opt/homebrew/bin/brew shellenv)"

# Intel Mac:
echo 'eval "$(/usr/local/bin/brew shellenv)"' >> ~/.zprofile
eval "$(/usr/local/bin/brew shellenv)"
```

Verify:

```bash
brew --version
# Homebrew 4.x.x
```

---

### 3. Install Python and git

macOS ships with an outdated Python 2.7 alias. Install a current version via Homebrew:

```bash
brew install python@3.11 git
```

Verify both installed correctly:

```bash
python3 --version
# Python 3.11.x

git --version
# git version 2.x.x
```

> **Apple Silicon note:** If `python3` still points to the system version after installing, add Homebrew's bin to your PATH permanently:
> ```bash
> echo 'export PATH="/opt/homebrew/opt/python@3.11/bin:$PATH"' >> ~/.zprofile
> source ~/.zprofile
> ```

---

### 4. Clone or copy the project

If you have the project as a folder, skip to step 5. Otherwise clone it:

```bash
git clone <repository-url> svm
cd svm
```

Or if you downloaded a zip:

```bash
unzip svm.zip
cd svm
```

---

### 5. Create a virtual environment

A virtual environment isolates this project's dependencies from system Python and other projects. Always activate it before running any project command.

```bash
# Create the environment inside the project folder
python3 -m venv .venv

# Activate it (you must do this in every new terminal session)
source .venv/bin/activate

# Your prompt will change to show (.venv)
# (.venv) user@mac svm %
```

To deactivate later: `deactivate`

---

### 6. Install Python dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs all packages listed in `requirements.txt`. Expected output ends with:

```
Successfully installed faker-... pandas-... scikit-learn-... fastapi-... uvicorn-...
```

**Troubleshooting on Apple Silicon (M1/M2/M3/M4):**

Some packages with C extensions occasionally fail to build on ARM. If you see a build error, try:

```bash
# Install the ARM-native version of numpy first
pip install --upgrade pip setuptools wheel
pip install numpy
pip install -r requirements.txt
```

If `recordlinkage` fails to install:

```bash
pip install recordlinkage --no-build-isolation
```

---

### 7. Verify the installation

```bash
python3 -c "import sklearn, fastapi, recordlinkage, rapidfuzz; print('All dependencies OK')"
# All dependencies OK
```

---

### 8. Generate data, train, and start the API

Run these three commands in order. Each takes 1–5 minutes.

```bash
# Step 1 — Download FEBRL4 and build training pairs (~1 min)
python -m src.data_loader

# Step 2 — Train the SVM with GridSearchCV (~3–5 min)
python -m src.train

# Step 3 — Start the API server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

You should see:

```
INFO:  Loading SVM deduplication model...
INFO:  Model loaded. threshold=0.349  test_f1=1.0
INFO:  Uvicorn running on http://0.0.0.0:8000
```

Open your browser at **http://localhost:8000/docs** to see the interactive API.

---

### 9. Test with curl

Open a **second Terminal tab** (`Cmd+T`) and activate the environment:

```bash
cd svm
source .venv/bin/activate
```

Send a test prediction:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "record_a": {
      "full_name": "William Johnson",
      "date_of_birth": "19720814",
      "identifier": null,
      "address": "88 Collins St Melbourne VIC 3000"
    },
    "record_b": {
      "full_name": "Bill Johnson",
      "date_of_birth": "19720814",
      "identifier": null,
      "address": "88 Collins Street Melbourne VIC 3000"
    }
  }'
```

Check the prediction log:

```bash
curl "http://localhost:8000/logs?limit=5"
```

---

### Common macOS issues

**Port 8000 already in use**

```bash
# Find what is using port 8000
lsof -i :8000

# Kill it by PID (replace 12345 with the actual PID)
kill -9 12345

# Or use a different port
uvicorn api.main:app --port 8080
```

**`source .venv/bin/activate` gives "no such file"**

You are in the wrong directory. Run `cd svm` first, then activate.

**`python -m src.data_loader` gives `ModuleNotFoundError`**

The virtual environment is not activated. Run `source .venv/bin/activate` first.

**`pip install` is slow or times out**

Use a faster mirror:

```bash
pip install -r requirements.txt -i https://pypi.org/simple/ --timeout 120
```

**Retrain from scratch**

```bash
rm -rf data/ models/ logs/
python -m src.data_loader
python -m src.train
```

---

## Dataset

### FEBRL4 — Freely Extensible Biomedical Record Linkage

The model is trained on **FEBRL4**, a standard benchmark dataset published by the Australian National University and distributed via the Python `recordlinkage` package.

| Property | Value |
|---|---|
| Records | 10,000 (5,000 source A + 5,000 source B) |
| Ground-truth matches | 5,000 (one-to-one) |
| Match rate (A × B) | 0.02% |
| Missing values (given_name) | 3.5% |
| Missing values (date_of_birth) | 2.9% |
| Name severely corrupted in true matches | 23.6% |
| DOB corrupted or missing in true matches | 9.0% |

**Fields used for training:**

| FEBRL4 field | Maps to |
|---|---|
| `given_name` + `surname` | `full_name` |
| `date_of_birth` | `date_of_birth` |
| `street_number` + `address_1` + `address_2` + `suburb` + `state` + `postcode` | `address` |
| `soc_sec_id` | **Excluded** (see below) |

> **Why `soc_sec_id` is excluded:** In FEBRL4, this field is copied verbatim into every duplicate record with zero noise — making it a perfect lookup key rather than a classification challenge. Including it produces F1 = 1.0 on benchmark but teaches the model nothing useful. Real deduplication tasks rarely have a reliable unique identifier across sources; if one existed, you would use it directly rather than running a classifier.

---

## Project Structure

```
svm/
├── requirements.txt
│
├── src/
│   ├── preprocess.py       # Stateless field normalization (name, DOB, address)
│   ├── features.py         # 15 pairwise similarity features
│   ├── data_loader.py      # Load FEBRL4, build training pairs with hard negatives
│   ├── hard_cases.py       # Adversarial test case generator (nicknames, moves, etc.)
│   ├── train.py            # Full ML pipeline: baseline → SVM → tuning → evaluation
│   └── predict.py          # Inference wrapper (loaded once at API startup)
│
├── api/
│   ├── main.py             # FastAPI app: /predict, /logs, /health
│   ├── schemas.py          # Pydantic v2 request/response models
│   └── logger.py           # Append-only JSONL prediction logger
│
├── data/
│   ├── raw_people.csv          # Raw FEBRL4 records (generated)
│   └── training_pairs.csv      # Labeled feature-vector pairs (generated)
│
├── models/
│   ├── svm_model.pkl           # Trained sklearn Pipeline (generated)
│   ├── training_metadata.json  # Hyperparameters, metrics, threshold (generated)
│   └── adversarial_results.csv # Per-case-type adversarial breakdown (generated)
│
└── logs/
    └── predictions.jsonl   # Append-only structured prediction log
```

---

## ML Design Principles

Each principle is implemented in code with comments explaining the reasoning.

### 1. No Data Leakage
`StandardScaler` is wrapped inside a `sklearn.pipeline.Pipeline`. The scaler is fit only on training folds during cross-validation — never on validation or test data.

```python
Pipeline([
    ("scaler", StandardScaler()),   # fit on train fold only
    ("svm", SVC(probability=True, class_weight="balanced")),
])
```

### 2. Three-Way Stratified Split
Data is split 60% train / 20% validation / 20% test. Stratification preserves the positive/negative class ratio in each split. With a 5:1 imbalanced dataset, unstratified splits would produce validation folds with too few positives.

```
Train: 18,538  |  Val: 6,180  |  Test: 6,180
```

### 3. Baseline Before Complexity
Logistic Regression is evaluated before the SVM. If the SVM does not meaningfully outperform LR, the added complexity is not justified.

### 4. Appropriate Evaluation Metric
Accuracy is misleading for imbalanced data (a model predicting all-negative gets 83% accuracy on a 1:5 dataset). We use **F1** as the primary metric, plus **PR-AUC** (more informative than ROC-AUC for imbalanced classes).

### 5. GridSearchCV for Hyperparameter Tuning
5-fold stratified CV over:
- `C`: [0.01, 0.1, 1, 10, 100]
- `gamma`: [scale, auto, 0.01, 0.1, 1.0]
- `kernel`: [rbf, linear]

Best params found: `C=0.01, gamma='scale', kernel='linear'`

### 6. Threshold Tuning on Validation Set
The default 0.5 decision threshold is rarely optimal. We scan all thresholds from the precision-recall curve and select the one maximising F1 **on the validation set only**. The tuned threshold (0.349) is then applied at inference time and stored in `training_metadata.json`.

### 7. Permutation Feature Importance
SVM with a non-linear kernel has no native feature coefficients. We use permutation importance (shuffle each feature, measure F1 drop) on the **validation set** to measure generalisation contribution rather than training memorisation.

### 8. Adversarial Evaluation
After the final test-set evaluation, the model is evaluated on 1,500 adversarially constructed cases outside the FEBRL4 distribution. This exposes the gap between benchmark performance and real-world robustness.

### 9. Model Metadata Persistence
Training metadata is saved alongside the model binary:

```json
{
  "trained_at": "2026-05-02T23:17:15Z",
  "dataset": "FEBRL4",
  "threshold": 0.349,
  "svm_params": { "C": 0.01, "kernel": "linear", ... },
  "test_metrics": { "f1": 1.0, "roc_auc": 1.0 },
  "adversarial_metrics": { "f1": 0.8539, "roc_auc": 0.8315 }
}
```

---

## Feature Engineering

15 features are extracted for each pair of records. All values are in [0, 1].

| Feature | Field | Description |
|---|---|---|
| `name_jaro_winkler` | Name | Prefix-weighted character similarity. Best for short strings. |
| `name_levenshtein` | Name | Normalised edit distance. |
| `name_token_sort` | Name | Order-invariant word-level similarity. Handles "Smith John" vs "John Smith". |
| `dob_exact` | DOB | 1.0 if DOBs match exactly after normalisation. |
| `dob_year_match` | DOB | 1.0 if birth years match. Robust when day/month is corrupted. |
| `dob_levenshtein` | DOB | Edit distance on YYYYMMDD string. Catches digit transpositions. |
| `addr_jaro_winkler` | Address | Character-level address similarity. |
| `addr_levenshtein` | Address | Edit distance on full address string. |
| `addr_token_sort` | Address | Word-level address matching. Robust to word-order variations. |
| `name_missing_either` | Name | 1.0 if name is absent in either record. |
| `dob_missing_either` | DOB | 1.0 if DOB is absent in either record. |
| `addr_missing_either` | Address | 1.0 if address is absent in either record. |
| `name_addr_avg` | Composite | Average of name and address JW similarity. |
| `max_field_sim` | Composite | Maximum similarity across all fields. |
| `min_field_sim` | Composite | Minimum similarity. A very low min is strong evidence against duplication. |

**Missing-value handling:** If both fields are empty, similarity returns 1.0 (uninformative, not contradictory). If only one is empty, similarity returns 0.0 (asymmetric missingness is a mild negative signal).

---

## Model Performance

### FEBRL4 Benchmark (within-distribution)

| Metric | Score |
|---|---|
| F1 | 1.0000 |
| ROC-AUC | 1.0000 |
| PR-AUC | 1.0000 |
| Precision | 1.0000 |
| Recall | 1.0000 |

> This score is expected and meaningful within the benchmark. FEBRL4 duplicates are generated by a controlled OCR-noise model — the model correctly learned that pattern. It does **not** mean the model will achieve 100% on real data.

### Adversarial Evaluation (real-world failure modes)

| Metric | Score |
|---|---|
| F1 | **0.8539** |
| ROC-AUC | 0.8315 |
| PR-AUC | 0.9025 |

Per-case-type breakdown:

| Case | True Label | Accuracy | Notes |
|---|---|---|---|
| OCR-style corruption | DUPLICATE | ~100% | Within training distribution |
| Nickname variant (William → Bill) | DUPLICATE | 100% | Low name-sim compensated by DOB + address |
| Person moved (different address) | DUPLICATE | 100% | Name + DOB alone is sufficient |
| DOB entry error (year off by 1) | DUPLICATE | 100% | Name + address compensates |
| **Family members (same address)** | **NOT-DUPLICATE** | **0%** | Known blind spot — see Limitations |
| Common name, different DOB | NOT-DUPLICATE | 97% | DOB mismatch correctly rejected |

---

## API Reference

The API is served by FastAPI at `http://localhost:8000`. Interactive docs are available at `http://localhost:8000/docs`.

### `POST /predict`

Compare two person records and return a duplicate prediction.

**Request body:**
```json
{
  "record_a": {
    "full_name": "Jessica Taylor",
    "date_of_birth": "19850523",
    "identifier": null,
    "address": "14 Brown Street Hawthorn VIC 3122"
  },
  "record_b": {
    "full_name": "Jessika Taylour",
    "date_of_birth": "19850523",
    "identifier": null,
    "address": "14 Brown St Hawthorn VIC 3122"
  }
}
```

All fields are optional. The model handles missing fields via missing-value indicator features.

**Response:**
```json
{
  "is_duplicate": true,
  "duplicate_probability": 1.0,
  "threshold_used": 0.3489,
  "features": {
    "name_jaro_winkler": 0.959,
    "name_levenshtein": 0.8667,
    "name_token_sort": 0.8966,
    "dob_exact": 1.0,
    "dob_year_match": 1.0,
    "dob_levenshtein": 1.0,
    "addr_jaro_winkler": 1.0,
    "addr_levenshtein": 1.0,
    "addr_token_sort": 1.0,
    "name_missing_either": 0.0,
    "dob_missing_either": 0.0,
    "addr_missing_either": 0.0,
    "name_addr_avg": 0.9795,
    "max_field_sim": 1.0,
    "min_field_sim": 0.959
  },
  "request_id": "c607cf5c-fe12-4d6a-a419-6716e878088f",
  "timestamp": "2026-05-02T23:17:57.755681+00:00"
}
```

| Field | Type | Description |
|---|---|---|
| `is_duplicate` | bool | Binary decision using the tuned threshold |
| `duplicate_probability` | float | P(duplicate) from SVM Platt scaling, 0–1 |
| `threshold_used` | float | The validation-tuned threshold applied to make the binary decision |
| `features` | object | All 15 similarity scores for interpretability |
| `request_id` | string | UUID for log correlation |
| `timestamp` | string | ISO-8601 UTC |

---

### `GET /logs`

Returns paginated prediction history from the JSONL log file.

**Query parameters:**

| Parameter | Default | Description |
|---|---|---|
| `limit` | 50 | Max entries per page (1–500) |
| `offset` | 0 | Number of entries to skip |

**Response:**
```json
{
  "total": 42,
  "limit": 10,
  "offset": 0,
  "entries": [ { ...log entry... }, ... ]
}
```

---

### `GET /health`

Liveness check that also surfaces model training metadata.

**Response:**
```json
{
  "status": "ok",
  "model_loaded": true,
  "threshold": 0.3489,
  "training_date": "2026-05-02T23:17:15.208006+00:00",
  "test_f1": 1.0,
  "test_roc_auc": 1.0,
  "version": "2.0.0"
}
```

---

## Quickstart

### 1. Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download data and build training pairs

```bash
python -m src.data_loader
```

This downloads FEBRL4 via the `recordlinkage` package, extracts ground-truth links from record IDs, generates 5,000 positive pairs and ~26,000 negative pairs (including hard negatives), computes 15 features per pair, and saves to `data/training_pairs.csv`.

### 3. Train the model

```bash
python -m src.train
```

Runs the full pipeline: LR baseline → GridSearchCV SVM → threshold tuning → permutation importance → FEBRL4 test evaluation → adversarial evaluation. Saves `models/svm_model.pkl` and `models/training_metadata.json`.

### 4. Start the API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Make a prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "record_a": {
      "full_name": "William Johnson",
      "date_of_birth": "19720814",
      "identifier": null,
      "address": "88 Collins St Melbourne VIC 3000"
    },
    "record_b": {
      "full_name": "Bill Johnson",
      "date_of_birth": "19720814",
      "identifier": null,
      "address": "88 Collins Street Melbourne VIC 3000"
    }
  }'
```

### 6. Monitor predictions

```bash
curl "http://localhost:8000/logs?limit=20"
```

---

## Known Limitations

### Family member false positives
The model's primary failure mode is confusing family members for duplicates. When two different people share the same address and last name with a similar first name (e.g., "John Smith" and "James Smith" at the same address), the model incorrectly predicts duplicate. This happens because the tuned threshold (0.349) is low enough that high address + surname similarity overrides the DOB mismatch signal.

**Mitigation options:**
- Raise the threshold to increase precision at the cost of recall
- Add a `relationship_type` post-processing step to flag likely family-member pairs for human review
- Include additional discriminating fields (middle name, gender, phone) if available

### Nickname variants resolved only by context
The model correctly handles "William" → "Bill" because the DOB and address are identical. If a nickname pair also has a different address (moved + nickname change), recall drops significantly. There is no phonetic or nickname dictionary in the feature set.

### FEBRL4 distribution shift
The model was trained on Australian-style names and addresses (FEBRL4 is an Australian dataset). Performance may degrade on records from other naming conventions or address formats without retraining.

### No online learning
The model is a static sklearn pipeline. Retraining requires re-running `python -m src.train`. There is no mechanism to incorporate feedback from prediction corrections into the model without a full retrain cycle.
