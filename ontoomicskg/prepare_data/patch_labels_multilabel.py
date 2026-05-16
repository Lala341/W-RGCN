#!/usr/bin/env python3
"""
patch_labels_multilabel.py — Patch existing binary graph label files with
original (multi-class) labels.

Why: the default pipeline collapses all disease groups to a binary
"control" / "disease" label.  For GSE40012 the dataset contains 5 original
classes:
    healthy control
    systemic inflammatory response
    bacterial pneumonia
    influenza A pneumonia
    mixed bacterial and influenza A pneumonia

This script reads the EXISTING graph label files (which already contain the
correct node_id for each graph variant/fold), replaces the binary label with
the original one looked up from the raw GEO data, and writes the new files to
an output directory that mirrors the input structure.

The output can then be passed to run_cv.py via --labels-dir-base.

Directory layout produced
-------------------------
  <output-dir>/<enrichment>/fold_N/labels/
      train_labels.tsv   (node_id  node_uri  label)
      val_labels.tsv
      test_labels.tsv

Usage
-----
  cd ontoomicskg
  python prepare_data/patch_labels_multilabel.py \\
      --dataset     GSE40012 \\
      --graphs-dir  graphs/GSE40012/patient-classification \\
      --output-dir  labels_multilabel/GSE40012/patient-classification

The script is idempotent: existing output files are overwritten.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

_SCRIPT_DIR = Path(__file__).resolve().parent
_ONTOOMICSKG_DIR = _SCRIPT_DIR.parent

sys.path.insert(0, str(_ONTOOMICSKG_DIR))

from utils.datasets import (load_geo_data, extract_sample_status_original,
                             get_representative_sample_ids)

# ── Dataset registry (subset — only datasets supported here) ─────────────────
# Paths are relative to the ontoomicskg/ directory (parent of this script).

def _p(relative: str) -> str:
    return str(_ONTOOMICSKG_DIR / relative)

POSSIBLE_DATASETS = [
    {"name": "GSE57065", "filepath": _p("data/GSE57065_family.soft.gz"),  "gpl": _p("data/GPL570.txt")},
    {"name": "GSE54514", "filepath": _p("data/GSE54514_family.soft.gz"),  "gpl": _p("data/GPL6947-13512.txt")},
    {"name": "GSE65682", "filepath": _p("data/GSE65682_family.soft.gz"),  "gpl": _p("data/GPL13667-15572.txt")},
    {"name": "GSE76293", "filepath": _p("data/GSE76293_family.soft.gz"),  "gpl": _p("data/GPL570-55999.txt")},
    {"name": "GSE40012", "filepath": _p("data/GSE40012_family.soft.gz"),  "gpl": _p("data/GPL6947-13512.txt")},
    {"name": "GSE66099", "filepath": _p("data/GSE66099_family.soft.gz"),  "gpl": _p("data/GPL570.txt")},
    {"name": "GSE95233", "filepath": _p("data/GSE95233_family.soft.gz"),  "gpl": _p("data/GPL570.txt")},
    {"name": "GSE49454", "filepath": _p("data/GSE49454_family.soft.gz"),  "gpl": _p("data/GPL10558.txt")},
    {"name": "GSE65391", "filepath": _p("data/GSE65391_family.soft.gz"),  "gpl": _p("data/GPL10558-50081.txt")},
]


def _build_sample_label_map(dataset_name: str) -> dict:
    """Return {sample_accession: original_label} for dataset_name."""
    ds = next((d for d in POSSIBLE_DATASETS if d["name"] == dataset_name), None)
    if ds is None:
        raise ValueError(f"Unknown dataset '{dataset_name}'")

    print(f"  Loading GEO data for {dataset_name} ...")
    gse, _ = load_geo_data(ds["filepath"], ds["gpl"], dataset_name)

    sample_ids = list(gse.gsms.keys())
    labels     = extract_sample_status_original(gse, dataset_name)

    rep_ids = get_representative_sample_ids(gse, dataset_name)
    if rep_ids is not None:
        pairs = [(sid, lbl) for sid, lbl in zip(sample_ids, labels)
                 if sid in rep_ids]
    else:
        pairs = list(zip(sample_ids, labels))

    label_map = {sid: lbl for sid, lbl in pairs}
    unique_labels = sorted(set(label_map.values()))
    print(f"  {len(label_map)} samples | classes ({len(unique_labels)}): {unique_labels}")
    return label_map


def _patch_label_file(src_path: Path, dst_path: Path, label_map: dict) -> int:
    """
    Read src_path (TSV: node_id  node_uri  label), replace the label column
    with the original label looked up by sample accession from node_uri,
    and write to dst_path.

    Returns the number of rows where the label was successfully replaced.
    """
    df = pd.read_csv(src_path, sep="\t")
    if df.empty:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(dst_path, sep="\t", index=False)
        return 0

    def _lookup(node_uri: str) -> str:
        if "Sample_" in node_uri:
            accession = node_uri.split("Sample_")[-1]
            return label_map.get(accession, "UNKNOWN")
        return df.loc[df["node_uri"] == node_uri, "label"].values[0] if "label" in df.columns else "UNKNOWN"

    df["label"] = df["node_uri"].apply(_lookup)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst_path, sep="\t", index=False)
    replaced = int((df["label"] != "UNKNOWN").sum())
    return replaced


def patch_graphs(graphs_dir: Path, output_dir: Path, label_map: dict) -> None:
    """
    Walk graphs_dir looking for fold_*/labels/*.tsv files under each
    enrichment variant directory and produce patched copies in output_dir.

    Expected structure:
        graphs_dir/
            {enrichment}/
                fold_0/labels/train_labels.tsv
                fold_0/labels/val_labels.tsv
                ...
    """
    enrichment_dirs = [d for d in sorted(graphs_dir.iterdir())
                       if d.is_dir() and not d.name.startswith(".")]
    if not enrichment_dirs:
        print(f"  [WARNING] No enrichment subdirectories found in {graphs_dir}")
        return

    total_patched = 0
    total_files   = 0
    for enr_dir in enrichment_dirs:
        fold_dirs = sorted([d for d in enr_dir.iterdir()
                            if d.is_dir() and d.name.startswith("fold_")])
        if not fold_dirs:
            continue
        for fold_dir in fold_dirs:
            labels_src = fold_dir / "labels"
            if not labels_src.exists():
                continue
            labels_dst = output_dir / enr_dir.name / fold_dir.name / "labels"
            for tsv_file in sorted(labels_src.glob("*_labels.tsv")):
                dst_file = labels_dst / tsv_file.name
                n = _patch_label_file(tsv_file, dst_file, label_map)
                total_patched += n
                total_files   += 1
                print(f"    {enr_dir.name}/{fold_dir.name}/{tsv_file.name} "
                      f"→ {n} labels written")

    print(f"\n  Patched {total_files} label files ({total_patched} total rows).")
    print(f"  Output: {output_dir}")


def main():
    p = argparse.ArgumentParser(
        description="Patch binary graph label files with original multi-class labels.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--dataset", required=True,
                   help="Dataset name (e.g. GSE40012)")
    p.add_argument("--graphs-dir", required=True,
                   help="Path to the task-level graph directory containing "
                        "enrichment sub-dirs (e.g. graphs/GSE40012/patient-classification)")
    p.add_argument("--output-dir", required=True,
                   help="Output directory for patched label files. "
                        "Structure mirrors the input graphs-dir.")
    args = p.parse_args()

    graphs_dir = Path(args.graphs_dir)
    output_dir = Path(args.output_dir)

    if not graphs_dir.exists():
        p.error(f"--graphs-dir does not exist: {graphs_dir}")

    print(f"\nPatching labels for {args.dataset}")
    print(f"  Source graphs : {graphs_dir}")
    print(f"  Output dir    : {output_dir}")

    label_map = _build_sample_label_map(args.dataset)
    patch_graphs(graphs_dir, output_dir, label_map)


if __name__ == "__main__":
    main()
