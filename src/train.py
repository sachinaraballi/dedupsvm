"""
src/train.py — Full ML training pipeline with proper design principles.

ML Design Principles applied here:
  1. HOLD-OUT TEST SET: The test set is touched EXACTLY ONCE — at the end.
     All model selection and threshold tuning happens on the validation set.

  2. NO DATA LEAKAGE: All preprocessing (StandardScaler) is wrapped in
     sklearn Pipeline objects that are fit only on training folds. The scaler
     never sees validation or test data during fitting.

  3. BASELINE FIRST: We start with a LogisticRegression baseline. If the
     SVM doesn't beat it substantially, the extra complexity isn't justified.

  4. STRATIFIED SPLITS: All splits preserve the positive/negative class ratio.
     With a 1:10 imbalanced dataset, unstratified splits would randomly produce
     validation folds with very few positives, giving misleading CV scores.

  5. CROSS-VALIDATION for model selection: We use 5-fold stratified CV instead
     of a single train/val split to get robust estimates of generalisation error.

  6. APPROPRIATE METRICS: Accuracy is misleading for imbalanced data.
     We use F1 (primary), Precision-Recall AUC, and ROC-AUC. A model that
     predicts all-negative gets 91% accuracy on a 1:10 dataset but 0% recall.

  7. THRESHOLD TUNING: The default 0.5 decision threshold is arbitrary.
     We tune the threshold on the validation set to maximise F1, then apply
     the tuned threshold at inference time.

  8. PERMUTATION IMPORTANCE: After training, we measure each feature's
     contribution by permuting it and measuring accuracy drop. This is
     model-agnostic and reveals which features the SVM actually relies on.

  9. MODEL METADATA: We save training metadata alongside the model so that
     anyone loading the pickle knows exactly what it was trained on.

Run: python -m src.train
"""

import json
import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_score,
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
)
from sklearn.inspection import permutation_importance

from src.features import FEATURE_NAMES
from src.hard_cases import build_adversarial_test_set

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH  = pathlib.Path("data/training_pairs.csv")
MODEL_DIR  = pathlib.Path("models")
MODEL_PATH = MODEL_DIR / "svm_model.pkl"
META_PATH  = MODEL_DIR / "training_metadata.json"

# ── Split ratios ───────────────────────────────────────────────────────────────
# We use a 60 / 20 / 20 train / val / test split.
# Validation is used for: model selection, threshold tuning, early stopping.
# Test is used ONCE: final performance reporting.
VAL_SIZE  = 0.20
TEST_SIZE = 0.20
SEED      = 42


# ── Data loading ───────────────────────────────────────────────────────────────

def load_data() -> tuple[np.ndarray, np.ndarray]:
    """Load the pre-computed feature matrix and labels."""
    df = pd.read_csv(DATA_PATH)
    # Validate that all expected features are present
    missing_cols = [c for c in FEATURE_NAMES if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Training data is missing features: {missing_cols}\n"
            "Re-run 'python -m src.data_loader' to regenerate with the current feature set."
        )
    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["label"].values.astype(np.int32)
    return X, y


# ── Pipeline builders ──────────────────────────────────────────────────────────

def make_baseline_pipeline() -> Pipeline:
    """
    Logistic Regression baseline.

    Why start with Logistic Regression?
      - Extremely fast to train and interpret
      - Coefficient magnitudes give feature importance natively
      - Provides a floor: if SVM can't beat this, something is wrong
      - class_weight='balanced' handles the 1:10 class imbalance
    """
    return Pipeline([
        ("scaler", StandardScaler()),  # LR is sensitive to feature scale
        ("clf", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=SEED,
        )),
    ])


def make_svm_pipeline(kernel: str = "rbf") -> Pipeline:
    """
    SVM pipeline with StandardScaler.

    Why SVM for record linkage?
      - The feature space (similarity scores, all in [0,1]) is relatively low-
        dimensional (19 features) and clean — a good fit for kernel SVM.
      - RBF kernel captures non-linear boundaries: e.g., matching requires
        HIGH name AND address similarity simultaneously, which is non-linear.
      - The margin-maximisation objective makes SVM robust on small datasets
        by focusing on the decision boundary rather than distribution density.

    Why StandardScaler inside the Pipeline?
      - SVM with RBF kernel is scale-sensitive. Without scaling, a feature
        with range [0, 1000] dominates features with range [0, 1].
      - Wrapping in Pipeline ensures the scaler is fit only on training data
        in each CV fold — preventing leakage from val/test into the scaler.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel=kernel,
            probability=True,    # Enables predict_proba via Platt scaling
            class_weight="balanced",  # Adjusts loss for imbalanced classes
            random_state=SEED,
            cache_size=500,      # Larger cache → faster training for bigger datasets
        )),
    ])


# ── Model selection via GridSearchCV ──────────────────────────────────────────

def grid_search_svm(X_train: np.ndarray, y_train: np.ndarray) -> Pipeline:
    """
    Run 5-fold stratified GridSearchCV over SVM hyperparameters.

    Hyperparameters searched:
      C (regularisation):
        Small C → wider margin, more misclassifications tolerated (underfitting risk)
        Large C → narrower margin, fewer misclassifications (overfitting risk)
      gamma (RBF kernel width):
        Small gamma → smoother decision boundary, ignores fine detail
        Large gamma → complex boundary, can overfit
      kernel:
        We try both RBF and linear. Linear is interpretable and fast;
        RBF handles non-linear patterns between features.

    Scoring = 'f1':
      F1 is appropriate for imbalanced data because it penalises both
      false positives and false negatives. Accuracy would be misleading.
    """
    param_grid = {
        "svm__C":      [0.01, 0.1, 1, 10, 100],
        "svm__gamma":  ["scale", "auto", 0.01, 0.1, 1.0],
        "svm__kernel": ["rbf", "linear"],
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    gs = GridSearchCV(
        make_svm_pipeline(),
        param_grid,
        cv=cv,
        scoring="f1",           # Optimise for F1, not accuracy
        n_jobs=-1,              # Use all CPU cores
        verbose=1,
        refit=True,             # Re-fit best model on full X_train after search
    )
    gs.fit(X_train, y_train)

    print(f"\n  Best hyperparameters:  {gs.best_params_}")
    print(f"  Best CV F1 (5-fold):   {gs.best_score_:.4f}")
    return gs.best_estimator_


# ── Threshold tuning ──────────────────────────────────────────────────────────

def tune_threshold(model: Pipeline, X_val: np.ndarray, y_val: np.ndarray) -> float:
    """
    Find the classification threshold that maximises F1 on the validation set.

    Why tune the threshold?
      The default threshold of 0.5 is rarely optimal. With imbalanced classes,
      a lower threshold (e.g., 0.3) may improve recall at acceptable precision
      cost, raising the overall F1. We scan all thresholds implied by the
      precision-recall curve and pick the one with maximum F1.

    ML Design Principle: Threshold tuning must happen on the VALIDATION set,
      NOT the test set. Using test-set information to choose the threshold
      would be a form of data leakage — the reported test F1 would be optimistic.

    Returns:
      The float threshold value in (0, 1) that maximises val-set F1.
    """
    y_proba = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba)

    # Compute F1 at each threshold (excluding the sentinel point where
    # threshold = ∞ which has no corresponding precision/recall pair)
    f1_scores = []
    for p, r in zip(precisions[:-1], recalls[:-1]):
        denom = p + r
        f1_scores.append((2 * p * r / denom) if denom > 0 else 0.0)

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])
    best_f1 = f1_scores[best_idx]

    print(f"\n  Threshold tuning on validation set:")
    print(f"    Default (0.5)  → F1 = {f1_score(y_val, (y_proba >= 0.5).astype(int)):.4f}")
    print(f"    Optimal ({best_threshold:.3f}) → F1 = {best_f1:.4f}")
    return best_threshold


# ── Evaluation helpers ────────────────────────────────────────────────────────

def evaluate(
    model: Pipeline,
    X: np.ndarray,
    y: np.ndarray,
    threshold: float,
    label: str = "Test",
) -> dict:
    """
    Full evaluation report on a given split.

    Returns a dict of metrics for saving to metadata JSON.
    """
    y_proba = model.predict_proba(X)[:, 1]
    y_pred  = (y_proba >= threshold).astype(int)

    print(f"\n{'─'*60}")
    print(f"  Evaluation: {label} set  (threshold={threshold:.3f})")
    print(f"{'─'*60}")
    print(classification_report(y, y_pred, target_names=["not-duplicate", "duplicate"]))

    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"  Confusion Matrix:")
    print(f"    True Negatives:  {tn:5d}  |  False Positives: {fp:5d}")
    print(f"    False Negatives: {fn:5d}  |  True Positives:  {tp:5d}")

    roc_auc  = roc_auc_score(y, y_proba)
    pr_auc   = average_precision_score(y, y_proba)
    f1       = f1_score(y, y_pred)

    print(f"\n  ROC-AUC:    {roc_auc:.4f}")
    print(f"  PR-AUC:     {pr_auc:.4f}   ← more informative than ROC for imbalanced data")
    print(f"  F1:         {f1:.4f}")

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc":  round(pr_auc, 4),
        "f1":      round(f1, 4),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def feature_importance_report(model: Pipeline, X_val: np.ndarray, y_val: np.ndarray) -> None:
    """
    Report permutation feature importance on the validation set.

    Why permutation importance for SVM?
      SVM doesn't have native feature coefficients for RBF kernel.
      Permutation importance is model-agnostic: for each feature we randomly
      shuffle its values (breaking any relationship with the target) and
      measure how much the F1 drops. A larger drop → more important feature.

    We use the VALIDATION set (not training) so the importance reflects
    how much each feature helps with generalisation, not memorisation.
    """
    print(f"\n{'─'*60}")
    print("  Permutation Feature Importance (validation set)")
    print(f"{'─'*60}")

    result = permutation_importance(
        model, X_val, y_val,
        n_repeats=10,
        random_state=SEED,
        scoring="f1",
        n_jobs=-1,
    )
    # Sort by mean importance descending
    sorted_idx = result.importances_mean.argsort()[::-1]
    for i in sorted_idx:
        name = FEATURE_NAMES[i]
        mean = result.importances_mean[i]
        std  = result.importances_std[i]
        bar  = "█" * max(0, int(mean * 100))
        print(f"  {name:<25s}  {mean:+.4f} ± {std:.4f}  {bar}")


# ── Main training pipeline ────────────────────────────────────────────────────

def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("Loading training data...")
    X, y = load_data()
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    print(f"  Total samples: {len(X):,}  |  Positive: {n_pos:,}  |  Negative: {n_neg:,}")
    print(f"  Class imbalance ratio: {n_neg/max(n_pos,1):.1f}:1")

    # ── 2. Three-way stratified split ─────────────────────────────────────────
    # Split: 60% train, 20% validation, 20% test
    # Stratified to preserve the positive/negative ratio in each split.
    print("\nSplitting data (60% train / 20% val / 20% test, stratified)...")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=VAL_SIZE / (1 - TEST_SIZE),  # 0.20/0.80 = 0.25 of trainval
        stratify=y_trainval,
        random_state=SEED,
    )
    print(f"  Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")

    # ── 3. Baseline: Logistic Regression ──────────────────────────────────────
    # Always establish a baseline before complex models.
    # If SVM doesn't beat LR, the data or features need attention first.
    print("\n" + "═"*60)
    print("  STEP 1: Logistic Regression baseline")
    print("═"*60)
    baseline = make_baseline_pipeline()

    # Quick 5-fold CV on training data to estimate baseline CV score
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    lr_cv_scores = cross_val_score(baseline, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
    print(f"  LR 5-fold CV F1: {lr_cv_scores.mean():.4f} ± {lr_cv_scores.std():.4f}")

    baseline.fit(X_train, y_train)
    evaluate(baseline, X_val, y_val, threshold=0.5, label="Validation (LR baseline)")

    # ── 4. SVM with GridSearchCV ───────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 2: SVM — GridSearchCV over C, gamma, kernel")
    print("═"*60)
    svm_model = grid_search_svm(X_train, y_train)

    # Validate SVM vs baseline on val set (default threshold first)
    evaluate(svm_model, X_val, y_val, threshold=0.5, label="Validation (SVM, threshold=0.5)")

    # ── 5. Threshold tuning on validation set ─────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 3: Threshold tuning (validation set only)")
    print("═"*60)
    best_threshold = tune_threshold(svm_model, X_val, y_val)

    # Full val evaluation with tuned threshold
    val_metrics = evaluate(svm_model, X_val, y_val,
                           threshold=best_threshold, label="Validation (SVM, tuned threshold)")

    # ── 6. Feature importance ─────────────────────────────────────────────────
    print("\n" + "═"*60)
    print("  STEP 4: Permutation feature importance")
    print("═"*60)
    feature_importance_report(svm_model, X_val, y_val)

    # ── 7. FINAL evaluation on held-out test set ──────────────────────────────
    # This is the first and ONLY time we look at the test set.
    print("\n" + "═"*60)
    print("  STEP 5: FINAL evaluation on held-out TEST set")
    print("  ⚠  This is reported once. Test metrics must NOT be used to")
    print("      make further modelling decisions.")
    print("═"*60)
    test_metrics = evaluate(svm_model, X_test, y_test,
                            threshold=best_threshold, label="Test (final)")

    # ── 8. Save model and metadata ────────────────────────────────────────────
    # Save the trained pipeline. The scaler's fit parameters are stored inside
    # the Pipeline object, so loading the pickle gives a fully ready predictor.
    joblib.dump(svm_model, MODEL_PATH)
    print(f"\nModel saved → {MODEL_PATH}")

    # Save human-readable training metadata alongside the model.
    # This makes it possible to audit the model without running training again.
    metadata = {
        "trained_at":      datetime.now(timezone.utc).isoformat(),
        "dataset":         "FEBRL4 (recordlinkage package)",
        "n_train":         int(len(X_train)),
        "n_val":           int(len(X_val)),
        "n_test":          int(len(X_test)),
        "n_features":      len(FEATURE_NAMES),
        "feature_names":   FEATURE_NAMES,
        "class_imbalance": f"{n_neg}:{n_pos}",
        "svm_params":      svm_model.named_steps["svm"].get_params(),
        "threshold":       best_threshold,
        "val_metrics":     val_metrics,
        "test_metrics":    test_metrics,
    }
    META_PATH.write_text(json.dumps(metadata, indent=2))
    print(f"Metadata saved → {META_PATH}")

    # ── 9. Adversarial evaluation — the real stress test ──────────────────────
    # We now evaluate on adversarial cases NOT in the FEBRL4 training distribution:
    #   - Nickname pairs:   "William Jones" vs "Bill Jones"  → should be duplicate
    #   - Moved address:    same name/DOB, totally different address → duplicate
    #   - DOB entry error:  year off by 1, day/month swapped → duplicate
    #   - Family member:    same address + last name, different person → NOT duplicate
    #   - Common name:      identical full name, different DOB → NOT duplicate
    #
    # These cases expose the gap between benchmark accuracy and real-world accuracy.
    # A perfect FEBRL4 score means the model learned FEBRL4's noise model; it does
    # NOT mean the model will generalise to the nickname or moved-address cases below.
    print("\n" + "═"*60)
    print("  STEP 6: ADVERSARIAL evaluation (real-world failure modes)")
    print("  Cases NOT in FEBRL4 training distribution")
    print("═"*60)
    adv_df = build_adversarial_test_set(n_per_type=300)
    X_adv = adv_df[FEATURE_NAMES].values.astype(np.float32)
    y_adv = adv_df["label"].values.astype(np.int32)

    print(f"\n  Adversarial set: {len(adv_df)} cases")
    print(f"  Positives (should be duplicate): {y_adv.sum()}")
    print(f"  Negatives (should NOT be duplicate): {len(y_adv) - y_adv.sum()}")

    # Overall adversarial performance
    adv_metrics = evaluate(svm_model, X_adv, y_adv,
                           threshold=best_threshold, label="Adversarial (all cases)")

    # Per case-type breakdown
    print("\n  ── Per-case-type breakdown ──")
    y_proba_adv = svm_model.predict_proba(X_adv)[:, 1]
    y_pred_adv = (y_proba_adv >= best_threshold).astype(int)
    adv_df["predicted"] = y_pred_adv
    adv_df["probability"] = y_proba_adv.round(3)

    for case_type, grp in adv_df.groupby("case_type"):
        correct = (grp["predicted"] == grp["label"]).sum()
        total = len(grp)
        acc = correct / total
        avg_prob = grp["probability"].mean()
        true_label = "DUPLICATE" if grp["label"].iloc[0] == 1 else "NOT-DUPLICATE"
        status = "OK" if acc > 0.7 else ("PARTIAL" if acc > 0.4 else "FAILS")
        print(f"  [{status:7s}] {case_type:<30s}  acc={acc:.0%}  avg_prob={avg_prob:.3f}  ({true_label})")

    # Save adversarial results
    adv_path = MODEL_DIR / "adversarial_results.csv"
    adv_df.to_csv(adv_path, index=False)
    print(f"\n  Adversarial results saved → {adv_path}")

    # Update metadata with adversarial metrics
    metadata["adversarial_metrics"] = adv_metrics
    metadata["adversarial_note"] = (
        "Adversarial cases are outside the FEBRL4 distribution. "
        "Accuracy here reflects real-world robustness, not benchmark performance."
    )
    META_PATH.write_text(json.dumps(metadata, indent=2))

    print("\n" + "═"*60)
    print(f"  Training complete.")
    print(f"  FEBRL4 Test F1:         {test_metrics['f1']:.4f}  ← benchmark score")
    print(f"  Adversarial F1:         {adv_metrics['f1']:.4f}  ← real-world robustness")
    print(f"  Test ROC-AUC:           {test_metrics['roc_auc']:.4f}")
    print(f"  Adversarial PR-AUC:     {adv_metrics['pr_auc']:.4f}")
    print("═"*60)
    print()
    print("  Why the gap exists:")
    print("  - FEBRL4 test = same distribution as training (OCR-style noise)")
    print("  - Adversarial = nickname variants, moved addresses, DOB entry errors")
    print("  - These are the cases where real deduplication systems fail")


if __name__ == "__main__":
    main()
