#!/usr/bin/env python3
"""
patch_train_labels_multilabel.py

Patches train_labels.tsv files inside graphs_multilabel/ to replace binary
(control/disease) labels with original multi-class labels read from
splits_multilabel/.

The graphs_multilabel/ label files have columns: node_id  node_uri  label
The splits_multilabel/ train label files have columns: id  label

Usage (from DS-GAT/):
    python ontoomicskg/prepare_data/patch_train_labels_multilabel.py \\
        --dataset GSE65682 \\
        --graphs-multilabel-dir ontoomicskg/graphs_multilabel \\
        --splits-multilabel-dir ontoomicskg/splits_multilabel
"""

import argparse
import sys
from pathlib import Path

import pandas as pd


def patch(graphs_multilabel_dir: str, splits_multilabel_dir: str, dataset: str):
    gm_base = Path(graphs_multilabel_dir) / dataset / "patient-classification"
    sm_base = Path(splits_multilabel_dir) / dataset / "patient-classification"

    if not gm_base.exists():
        print(f"[ERROR] Not found: {gm_base}")
        sys.exit(1)
    if not sm_base.exists():
        print(f"[ERROR] Not found: {sm_base}")
        sys.exit(1)

    # Build label map per fold from splits_multilabel/
    fold_label_maps = {}
    for fold_dir in sorted(sm_base.glob("fold_*")):
        train_file = fold_dir / "train_labels.tsv"
        if not train_file.exists():
            print(f"  [WARN] Missing: {train_file} — skipping fold {fold_dir.name}")
            continue
        df = pd.read_csv(train_file, sep="\t")
        # id column = sample accession (e.g. GSM123456)
        fold_label_maps[fold_dir.name] = dict(zip(df["id"].astype(str), df["label"].astype(str)))
        classes = sorted(set(df["label"].astype(str)))
        print(f"  Fold {fold_dir.name}: {len(df)} train samples | {len(classes)} classes: {classes}")

    if not fold_label_maps:
        print("[ERROR] No train label maps found in splits_multilabel/")
        sys.exit(1)

    patched = 0
    errors  = 0
    for train_tsv in sorted(gm_base.glob("*/fold_*/labels/train_labels.tsv")):
        fold_name = train_tsv.parent.parent.name  # fold_0, fold_1, ...
        if fold_name not in fold_label_maps:
            print(f"  [WARN] No splits label map for {fold_name} — skipping {train_tsv}")
            continue

        label_map = fold_label_maps[fold_name]
        df = pd.read_csv(train_tsv, sep="\t")

        # Extract sample accession from node_uri: "...Sample_GSM123456" → "GSM123456"
        def _lookup(uri):
            accession = str(uri).split("Sample_")[-1] if "Sample_" in str(uri) else str(uri)
            return label_map.get(accession, None)

        new_labels = df["node_uri"].apply(_lookup)
        missing = new_labels.isna().sum()
        if missing > 0:
            print(f"  [WARN] {train_tsv}: {missing} node_uris not found in splits label map")
            errors += 1
        df["label"] = new_labels.fillna(df["label"])  # keep old label if not found
        df.to_csv(train_tsv, sep="\t", index=False)
        patched += 1

    print(f"\nPatched {patched} train_labels.tsv files ({errors} with missing lookups).")
    if errors > 0:
        sys.exit(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset",               required=True)
    p.add_argument("--graphs-multilabel-dir", default="ontoomicskg/graphs_multilabel")
    p.add_argument("--splits-multilabel-dir", default="ontoomicskg/splits_multilabel")
    args = p.parse_args()
    print(f"Patching train labels for {args.dataset}")
    patch(args.graphs_multilabel_dir, args.splits_multilabel_dir, args.dataset)


if __name__ == "__main__":
    main()
