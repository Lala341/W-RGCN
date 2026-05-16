#!/usr/bin/env python3
"""
baseline_classifier.py — Gene-expression baselines for patient classification.

Trains four classical/neural models directly on gene expression features
(no graph structure) using the exact same train/val/test splits produced by
create_patient_splits.py.  Results are saved in a format comparable to
models.py (R-GCN) output so all baselines can be compared in the paper.

Models
------
  LR   — Logistic Regression (L2, multi-class one-vs-rest)
  RF   — Random Forest (n_estimators=200)
  SVM  — SVM with RBF kernel  (scaled features)
  MLP  — Multi-Layer Perceptron  (most comparable to GNN; same neural family)

Feature pre-processing (mirrors buildontology.py)
--------------------------------------------------
  1. Load raw probe expression for train/val/test from split TSV files.
  2. Compute per-probe variance on TRAINING samples only.
  3. Select top --variance-percentile% most variable probes.
  4. Apply the same probe selection to val and test (no leakage).
  5. StandardScaler fitted on training data only.

Usage
-----
  # All models, one dataset, 5-fold CV:
  python baseline_classifier.py --dataset GSE57065 --splits-dir splits/

  # Specific model and fold:
  python baseline_classifier.py --dataset GSE57065 --splits-dir splits/ \\
      --models LR RF --n-folds 5

  # Single split (no CV):
  python baseline_classifier.py --dataset GSE57065 --splits-dir splits/ \\
      --no-cv

Output
------
  results/baselines/{dataset}/
    {model}_results.json       per-fold metrics + mean ± std (all metrics)
    comparison_summary.json    all models side-by-side (seed recorded)
"""

import argparse
import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    classification_report,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ── Default hyperparameters ───────────────────────────────────────────────────

MODEL_CONFIGS = {
    "LR": dict(
        max_iter=1000,
        C=1.0,
        solver="lbfgs",
        multi_class="auto",
        class_weight="balanced",
        random_state=42,
    ),
    "RF": dict(
        n_estimators=200,
        max_features="sqrt",
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ),
    "SVM": dict(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42,
    ),
    "MLP": dict(
        hidden_layer_sizes=(512, 256, 128),
        activation="relu",
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
        random_state=42,
    ),
}


def _build_model(name: str):
    cfg = MODEL_CONFIGS[name]
    if name == "LR":
        return LogisticRegression(**cfg)
    if name == "RF":
        return RandomForestClassifier(**cfg)
    if name == "SVM":
        return SVC(**cfg)
    if name == "MLP":
        return MLPClassifier(**cfg)
    raise ValueError(f"Unknown model: {name}")


# ── Data loading ──────────────────────────────────────────────────────────────

def _load_expr(path: Path) -> pd.DataFrame:
    """Load expression TSV (samples × probes). Returns DataFrame or empty."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    df = pd.read_csv(path, sep="\t", index_col=0)
    return df


def _load_labels(path: Path) -> dict:
    """Load labels TSV → {sample_id: label}."""
    if not path.exists():
        return {}
    df = pd.read_csv(path, sep="\t", dtype=str)
    # columns may be (id, label) or (sample_id, label)
    id_col  = df.columns[0]
    lbl_col = df.columns[1]
    return dict(zip(df[id_col], df[lbl_col]))


def load_fold(fold_dir: Path, variance_percentile: int):
    """
    Load and pre-process one fold.

    Returns
    -------
    X_train, y_train, X_val, y_val, X_test, y_test  (np.ndarray)
    label_names : list[str]
    """
    train_expr = _load_expr(fold_dir / "train_expression.tsv")
    val_expr   = _load_expr(fold_dir / "val_expression.tsv")
    test_expr  = _load_expr(fold_dir / "test_expression.tsv")

    if train_expr.empty:
        raise FileNotFoundError(
            f"train_expression.tsv missing or empty in {fold_dir}.\n"
            "Re-run create_patient_splits.py to regenerate it."
        )

    train_labels = _load_labels(fold_dir / "train_labels.tsv")
    val_labels   = _load_labels(fold_dir / "val_labels.tsv")
    test_labels  = _load_labels(fold_dir / "test_labels.tsv")

    # ── Variance filtering on TRAINING data only ─────────────────────────────
    train_var   = train_expr.var(axis=0)
    threshold   = np.percentile(train_var, variance_percentile)
    probe_mask  = train_var >= threshold
    selected_probes = probe_mask[probe_mask].index.tolist()

    train_expr = train_expr[selected_probes]
    # Only keep probes that exist in val/test too (some may differ across folds)
    val_probes  = [p for p in selected_probes if p in val_expr.columns]  if not val_expr.empty  else []
    test_probes = [p for p in selected_probes if p in test_expr.columns] if not test_expr.empty else []

    # ── Align samples with labels ─────────────────────────────────────────────
    def _align(expr_df, labels_map):
        ids     = [s for s in expr_df.index if s in labels_map]
        X       = expr_df.loc[ids].values.astype(np.float32)
        y_str   = [labels_map[s] for s in ids]
        return X, y_str, ids

    X_train, y_train_str, _ = _align(train_expr, train_labels)

    if val_expr.empty or not val_probes:
        X_val, y_val_str = np.empty((0, len(selected_probes))), []
    else:
        X_val, y_val_str, _ = _align(val_expr[val_probes], val_labels)
        # Pad missing probes with column mean if needed
        if len(val_probes) < len(selected_probes):
            pad = np.zeros((X_val.shape[0], len(selected_probes) - len(val_probes)),
                           dtype=np.float32)
            X_val = np.hstack([X_val, pad])

    X_test, y_test_str, _ = _align(test_expr[test_probes] if test_probes else test_expr,
                                    test_labels)
    if test_probes and len(test_probes) < len(selected_probes):
        pad = np.zeros((X_test.shape[0], len(selected_probes) - len(test_probes)),
                       dtype=np.float32)
        X_test = np.hstack([X_test, pad])

    # ── Encode labels ─────────────────────────────────────────────────────────
    all_labels  = sorted(set(y_train_str + y_val_str + y_test_str))
    le          = LabelEncoder()
    le.fit(all_labels)
    y_train = le.transform(y_train_str)
    y_val   = le.transform(y_val_str)   if y_val_str   else np.array([], dtype=int)
    y_test  = le.transform(y_test_str)  if y_test_str  else np.array([], dtype=int)

    # ── Scale on training data ────────────────────────────────────────────────
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    if X_val.size:
        X_val   = scaler.transform(X_val)
    if X_test.size:
        X_test  = scaler.transform(X_test)

    print(f"    Features: {X_train.shape[1]} probes "
          f"(top {100 - variance_percentile}% by variance)")
    print(f"    train={len(y_train)}  val={len(y_val)}  test={len(y_test)}")
    print(f"    Classes: {list(le.classes_)}")

    return X_train, y_train, X_val, y_val, X_test, y_test, list(le.classes_)


def apply_pca(X_train, X_val, X_test, n_components: int):
    """Fit PCA on training data only, transform all splits. No leakage."""
    n_components = min(n_components, X_train.shape[0] - 1, X_train.shape[1])
    pca = PCA(n_components=n_components, random_state=42)
    X_train = pca.fit_transform(X_train)
    X_val   = pca.transform(X_val)   if X_val.size   else X_val
    X_test  = pca.transform(X_test)  if X_test.size  else X_test
    var_explained = pca.explained_variance_ratio_.sum() * 100
    print(f"    PCA({n_components}) explains {var_explained:.1f}% variance")
    return X_train, X_val, X_test


# ── Metrics ───────────────────────────────────────────────────────────────────

def _compute_metrics(model, X, y_true, label_names):
    """
    Compute all classification metrics for one fold / split.

    Returns dict with:
      accuracy          — overall accuracy
      balanced_accuracy — macro-averaged recall (robust to class imbalance)
      mcc               — Matthews Correlation Coefficient (-1 to 1)
      f1_macro          — macro F1 (unweighted mean across classes)
      f1_weighted       — weighted F1 (weighted by class support)
      precision_macro   — macro precision
      recall_macro      — macro recall (= balanced_accuracy for binary)
      auc_roc           — macro OvR AUC-ROC (requires predict_proba)
      per_class         — {class_name: {precision, recall, f1, support}} per class
    """
    if len(X) == 0:
        return {}

    y_pred = model.predict(X)

    metrics = {
        "accuracy":          round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "mcc":               round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "f1_macro":          round(float(f1_score(y_true, y_pred, average="macro",    zero_division=0)), 4),
        "f1_weighted":       round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro":   round(float(precision_score(y_true, y_pred, average="macro",    zero_division=0)), 4),
        "recall_macro":      round(float(recall_score(y_true, y_pred,    average="macro",    zero_division=0)), 4),
        "auc_roc":           None,
    }

    # AUC-ROC (needs predict_proba)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        try:
            if len(label_names) == 2:
                metrics["auc_roc"] = round(float(roc_auc_score(y_true, proba[:, 1])), 4)
            else:
                metrics["auc_roc"] = round(float(roc_auc_score(
                    y_true, proba, multi_class="ovr", average="macro")), 4)
        except Exception:
            pass

    # Per-class metrics
    report = classification_report(y_true, y_pred, target_names=label_names,
                                   zero_division=0, output_dict=True)
    metrics["per_class"] = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall":    round(report[cls]["recall"],    4),
            "f1":        round(report[cls]["f1-score"],  4),
            "support":   int(report[cls]["support"]),
        }
        for cls in label_names if cls in report
    }

    return metrics


# ── Per-model training + evaluation ──────────────────────────────────────────

def run_model(model_name: str, folds_data: list, output_dir: Path) -> dict:
    """
    Train and evaluate one model across all folds.
    Returns aggregated results dict.
    """
    print(f"\n  {'─'*50}")
    print(f"  Model: {model_name}")
    print(f"  {'─'*50}")

    fold_results = []

    for fold_k, (X_tr, y_tr, X_val, y_val, X_te, y_te, label_names) in enumerate(folds_data):
        print(f"\n    Fold {fold_k} ...")
        clf = _build_model(model_name)
        clf.fit(X_tr, y_tr)

        val_metrics  = _compute_metrics(clf, X_val,  y_val,  label_names)
        test_metrics = _compute_metrics(clf, X_te,   y_te,   label_names)

        print(f"      Val  acc={val_metrics.get('accuracy', 0):.4f}  "
              f"f1={val_metrics.get('f1_macro', 0):.4f}")
        print(f"      Test acc={test_metrics.get('accuracy', 0):.4f}  "
              f"f1={test_metrics.get('f1_macro', 0):.4f}")

        fold_results.append({
            "fold":  fold_k,
            "val":   val_metrics,
            "test":  test_metrics,
        })

    # ── Aggregate across folds ────────────────────────────────────────────────
    SCALAR_KEYS = [
        "accuracy", "balanced_accuracy", "mcc",
        "f1_macro", "f1_weighted",
        "precision_macro", "recall_macro",
        "auc_roc",
    ]

    def _agg_scalar(split):
        agg = {}
        for k in SCALAR_KEYS:
            vals = [r[split][k] for r in fold_results
                    if r[split] and r[split].get(k) is not None]
            if vals:
                agg[k] = {
                    "mean":  round(float(np.mean(vals)), 4),
                    "std":   round(float(np.std(vals)),  4),
                    "folds": [round(v, 4) for v in vals],
                }
        return agg

    def _agg_per_class(split):
        """Aggregate per-class precision/recall/f1 across folds."""
        class_agg: dict = {}
        for r in fold_results:
            pc = r[split].get("per_class", {})
            for cls, vals in pc.items():
                for metric in ("precision", "recall", "f1"):
                    class_agg.setdefault(cls, {}).setdefault(metric, []).append(vals[metric])
        result_pc = {}
        for cls, metrics in class_agg.items():
            result_pc[cls] = {
                m: {
                    "mean":  round(float(np.mean(v)), 4),
                    "std":   round(float(np.std(v)),  4),
                    "folds": [round(x, 4) for x in v],
                }
                for m, v in metrics.items()
            }
        return result_pc

    result = {
        "model":       model_name,
        "n_folds":     len(fold_results),
        "label_names": folds_data[0][-1] if folds_data else [],
        "folds":       fold_results,
        "aggregated":  {
            "val":  {"scalar": _agg_scalar("val"),  "per_class": _agg_per_class("val")},
            "test": {"scalar": _agg_scalar("test"), "per_class": _agg_per_class("test")},
        },
    }

    # ── Save ──────────────────────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{model_name}_results.json"
    out_path.write_text(json.dumps(result, indent=2))

    # ── Print summary ─────────────────────────────────────────────────────────
    agg_test = result["aggregated"]["test"]["scalar"]
    print(f"\n  ── {model_name} Test Results (mean ± std over {len(fold_results)} folds) ──")
    print(f"    {'Metric':<20} {'Mean':>8}  {'Std':>8}  Folds")
    print(f"    {'-'*60}")
    for k, v in agg_test.items():
        folds_str = "  ".join(f"{x:.3f}" for x in v["folds"])
        print(f"    {k:<20} {v['mean']:>8.4f}  {v['std']:>8.4f}  [{folds_str}]")

    per_class = result["aggregated"]["test"]["per_class"]
    if per_class:
        print(f"\n    Per-class F1 (mean ± std):")
        for cls, mets in per_class.items():
            f1 = mets["f1"]
            print(f"      {cls:<25} {f1['mean']:.4f} ± {f1['std']:.4f}")

    return result


# ── Comparison summary ────────────────────────────────────────────────────────

def save_comparison(all_results: list, output_dir: Path, dataset: str, seed: int = SEED):
    summary = {"dataset": dataset, "seed": seed, "models": {}}

    SHOW_KEYS = [
        ("accuracy",          "Accuracy"),
        ("balanced_accuracy", "Bal.Acc"),
        ("mcc",               "MCC"),
        ("f1_macro",          "F1-macro"),
        ("f1_weighted",       "F1-weighted"),
        ("auc_roc",           "AUC-ROC"),
    ]

    # Header
    col = 14
    print(f"\n{'='*80}")
    print(f"  BASELINE COMPARISON — {dataset}  (test set, mean ± std)")
    print(f"{'='*80}")
    header = f"  {'Model':<6}" + "".join(f"  {label:>{col}}" for _, label in SHOW_KEYS)
    print(header)
    print(f"  {'-'*76}")

    for r in all_results:
        name   = r["model"]
        scalar = r["aggregated"]["test"]["scalar"]
        summary["models"][name] = {
            "scalar":    scalar,
            "per_class": r["aggregated"]["test"]["per_class"],
        }
        row = f"  {name:<6}"
        for key, _ in SHOW_KEYS:
            v = scalar.get(key)
            cell = f"{v['mean']:.4f}±{v['std']:.4f}" if v else "N/A"
            row += f"  {cell:>{col}}"
        print(row)

    out_path = output_dir / "comparison_summary.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n  Saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Gene-expression baseline classifiers for patient classification.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--dataset", required=True,
                   choices=["GSE57065", "GSE54514", "GSE65682", "GSE76293", "GSE40012", "GSE49454"],
                   help="Dataset name")
    p.add_argument("--splits-dir", default="splits",
                   help="Root splits directory (default: splits)")
    p.add_argument("--models", nargs="+", default=["LR", "RF", "SVM", "MLP"],
                   choices=["LR", "RF", "SVM", "MLP"],
                   help="Models to run (default: all four)")
    p.add_argument("--n-folds", type=int, default=5,
                   help="Number of CV folds (default: 5)")
    p.add_argument("--no-cv", action="store_true",
                   help="Use single split instead of CV")
    p.add_argument("--variance-percentile", type=int, default=75,
                   help="Keep probes above this variance percentile on train "
                        "(default: 75 = top 25%% most variable). "
                        "Must match --variance-percentile used in run_pipeline.py.")
    p.add_argument("--output-dir", default="results",
                   help="Output directory (default: results)")
    p.add_argument("--task", default="patient-classification",
                   help="Task subdirectory in splits-dir (default: patient-classification)")
    p.add_argument("--seed", type=int, default=SEED,
                   help=f"Random seed for reproducibility (default: {SEED})")
    p.add_argument("--pca-components", type=int, default=0,
                   help="Apply PCA after scaling, fit on train only. "
                        "0 = disabled (default). Use e.g. 50 or 150.")

    args = p.parse_args()
    _set_seed(args.seed)

    # Propagate seed into model configs
    for cfg in MODEL_CONFIGS.values():
        if "random_state" in cfg:
            cfg["random_state"] = args.seed

    task_dir = Path(args.splits_dir) / args.dataset / args.task

    if not task_dir.exists():
        p.error(f"Splits not found: {task_dir}\n"
                "Run create_patient_splits.py first.")

    output_dir = Path(args.output_dir) / "baselines" / args.dataset

    n_folds = 1 if args.no_cv else args.n_folds
    fold_names = ["single"] if args.no_cv else [f"fold_{k}" for k in range(n_folds)]

    print(f"\n{'='*65}")
    print(f"  Gene-Expression Baselines")
    print(f"  Dataset : {args.dataset}")
    print(f"  Models  : {args.models}")
    print(f"  Folds   : {fold_names}")
    print(f"  Var pct : {args.variance_percentile} (top {100-args.variance_percentile}%)")
    print(f"  Seed    : {args.seed}")
    print(f"  Output  : {output_dir}")
    print(f"{'='*65}")

    # ── Load all folds ────────────────────────────────────────────────────────
    folds_data = []
    for fold_name in fold_names:
        fold_dir = task_dir / fold_name
        if not fold_dir.exists():
            print(f"  ⚠ Missing fold dir: {fold_dir} — skipping")
            continue
        print(f"\n  Loading {fold_name} ...")
        try:
            data = load_fold(fold_dir, args.variance_percentile)
            folds_data.append(data)
        except FileNotFoundError as e:
            print(f"  ⚠ {e}")
            continue

    if not folds_data:
        print("No folds loaded. Exiting.")
        return

    # ── Apply PCA if requested ────────────────────────────────────────────────
    if args.pca_components > 0:
        print(f"\n  Applying PCA({args.pca_components}) per fold (fit on train only) ...")
        pca_folds = []
        for fold_k, (X_tr, y_tr, X_val, y_val, X_te, y_te, label_names) in enumerate(folds_data):
            print(f"    fold_{fold_k} ...")
            X_tr, X_val, X_te = apply_pca(X_tr, X_val, X_te, args.pca_components)
            pca_folds.append((X_tr, y_tr, X_val, y_val, X_te, y_te, label_names))
        folds_data = pca_folds
        output_dir = output_dir / f"pca{args.pca_components}"

    # ── Run each model ────────────────────────────────────────────────────────
    all_results = []
    for model_name in args.models:
        result = run_model(model_name, folds_data, output_dir)
        all_results.append(result)

    # ── Comparison table ──────────────────────────────────────────────────────
    save_comparison(all_results, output_dir, args.dataset, seed=args.seed)


if __name__ == "__main__":
    main()
