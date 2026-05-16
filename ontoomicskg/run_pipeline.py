#!/usr/bin/env python3
"""
run_pipeline.py — Full OntoomicsKG pipeline orchestrator.

Executes all three steps in order for every (task × dataset × fold) combination,
producing every graph version (enriched + not-enriched) in a single command.

Pipeline (per task × dataset × fold)
--------------------------------------
  Step 0  create_splits.py    split data BEFORE building any OWL
           [once per task/dataset; uses SEED throughout for reproducibility]

  Step 1  buildontology.py    build a training-only OWL per fold
           [never sees val/test patient expression or biological nodes]

  Step 2  prepare_graph.py    build graph files from the training OWL
           [adds val/test inference edges; augmentation on training only]

Split strategy (consistent with create_splits.py)
--------------------------------------------------
  patient-classification    split patient nodes by disease status
  node-type-classification  split ALL nodes by node type  (needs reference OWL)
  link-prediction           split ALL edges by relation type (needs reference OWL)
                            → ≥1 training example per relation type guaranteed

Graph versions produced per fold
---------------------------------
  Without --augment  →  enriched, not-enriched
  With    --augment  →  enriched, enriched+aug, not-enriched, not-enriched+aug

Usage
-----
  # All tasks, all datasets, 5-fold CV:
  python run_pipeline.py --datasets GSE57065 --cross-validation --n-folds 5

  # Single task and dataset, single split:
  python run_pipeline.py --datasets GSE57065 GSE54514 \\
      --tasks patient-classification --val-ratio 0.15 --test-ratio 0.15

  # node-type or link-prediction require an existing reference OWL per dataset.
  # Use --build-reference to build it automatically (runs buildontology.py once
  # with all patients before creating splits).

Key design decisions encoded here
-----------------------------------
  - SEED=42 is passed explicitly to every step (no implicit randomness)
  - The OWL is ALWAYS built with training data only (no leakage from val/test)
  - Variance filtering uses only training patient expression data
  - Augmentation is applied only to training triples
  - Link-prediction guarantees ≥1 training triple per relation type
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

SEED = 42

ALL_TASKS = [
    "patient-classification",
    "node-type-classification",
    "link-prediction",
]

POSSIBLE_DATASETS = [
    "GSE57065",
    "GSE54514",
    "GSE65682",
    "GSE76293",
    "GSE40012",
    # New datasets (infectious/inflammatory diseases)
    "GSE66099",   # Pediatric septic shock (GPSSSI pooled cohort, GPL570)
    "GSE95233",   # Adult septic shock D01, GPL570
    "GSE49454",   # SLE whole blood, GPL10558 Illumina HumanHT-12 V4
    "GSE65391",   # Pediatric longitudinal SLE, GPL10558 Illumina HumanHT-12 V4
]

# Tasks that need a reference OWL to enumerate all nodes/edges before splitting
NEEDS_REFERENCE_OWL = {"node-type-classification", "link-prediction"}


# ── Subprocess runner ─────────────────────────────────────────────────────────

def _run(cmd: list, step_label: str):
    """Run a pipeline step, print the command, raise on failure."""
    cmd_str = " ".join(str(c) for c in cmd)
    bar = "─" * 70
    print(f"\n{bar}")
    print(f"  {step_label}")
    print(f"  $ {cmd_str}")
    print(bar)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"Pipeline step failed (exit {result.returncode}):\n  {cmd_str}"
        )


# ── Step 0: create splits ─────────────────────────────────────────────────────

def step0_create_splits(dataset: str, task: str, args, reference_owl: str = None):
    """
    Run create_splits.py for (dataset, task).
    Returns the base output directory for this split.
    """
    cmd = [
        sys.executable, "prepare_data/create_splits.py",
        "--dataset", dataset,
        "--task",    task,
        "--val-ratio",  str(args.val_ratio),
        "--test-ratio", str(args.test_ratio),
        "--output",  args.splits_dir,
    ]
    if args.cross_validation:
        cmd += ["--cross-validation", "--n-folds", str(args.n_folds)]
    if reference_owl:
        cmd += ["--reference-owl", reference_owl]
    if getattr(args, "use_original_labels", False):
        cmd += ["--use-original-labels"]

    _run(cmd, f"Step 0 — create_splits  [{dataset} / {task}]")

    base = Path(args.splits_dir) / dataset / task
    return base


# ── Step 1: build OWL ────────────────────────────────────────────────────────

_TASK_ABBR = {"patient-classification": "pc", "link-prediction": "lp",
              "node-type-classification": "ntc"}


def _kg_name(dataset: str, args, fold_k: int = None, ref: bool = False,
             task: str = "patient-classification"):
    """
    Build the base filename used by buildontology.py for OWL and TSV outputs.
    Must stay in sync with the name_file logic in buildontology.py main().
    task is included so that patient-classification and link-prediction folds
    never overwrite each other's OWL files.
    """
    st_str      = str(args.string_threshold).replace(".", "")
    fold_suffix = f"_fold_{fold_k}" if fold_k is not None else ""
    version     = f"{args.version}_ref" if ref else args.version
    task_tag    = _TASK_ABBR.get(task, task)
    return (
        f"{dataset}"
        f"_{task_tag}"
        f"_vp{args.variance_percentile}"
        f"_ep{args.expr_activity_percentile}"
        f"_gd{args.go_depth_min}"
        f"_pm{args.pathway_max_size}"
        f"_st{st_str}"
        f"_{version}"
        f"{fold_suffix}"
    )


def step1_build_owl(dataset: str, task: str, fold_name: str, fold_k: int,
                    split_dir: Path, args):
    """
    Run buildontology.py for one fold, building a training-only OWL.
    Returns the expected OWL path and probe_to_protein path.
    """
    fold_k_arg  = fold_k if args.cross_validation else None
    name_file   = _kg_name(dataset, args, fold_k=fold_k_arg, task=task)
    owl_path    = Path(args.output_dir) / f"{name_file}.owl"
    ptp_path    = Path(args.output_dir) / f"{name_file}_probe_to_protein.tsv"
    ana_path    = Path(args.output_dir) / f"{name_file}_all_node_attrs.tsv"

    train_ids_file   = split_dir / fold_name / "train_patient_ids.txt"
    train_nodes_file = split_dir / fold_name / "train_nodes.txt"

    cmd = [
        sys.executable, "buildontology.py",
        "--datasets",            dataset,
        "--task",                task,
        "--version",             args.version,
        "--go-depth-min",               str(args.go_depth_min),
        "--pathway-max-size",           str(args.pathway_max_size),
        "--string-threshold",           str(args.string_threshold),
        "--variance-percentile",        str(args.variance_percentile),
        "--expr-activity-percentile",   str(args.expr_activity_percentile),
        "--train-ids",                  str(train_ids_file),
        "--output-dir",          args.output_dir,
    ]
    if task in NEEDS_REFERENCE_OWL and train_nodes_file.exists():
        cmd += ["--train-nodes", str(train_nodes_file)]
    if args.cross_validation:
        cmd += ["--fold-id", str(fold_k)]

    # Skip if OWL already exists and --skip-existing is set
    if getattr(args, 'skip_existing', False) and owl_path.exists():
        print(f"\n  [SKIP] OWL already exists: {owl_path}")
        return owl_path, ptp_path, ana_path

    _run(cmd, f"Step 1 — buildontology  [{dataset} / {task} / {fold_name}]")

    return owl_path, ptp_path, ana_path


# ── Step 1b: build reference OWL (node-type / link-prediction only) ──────────

def step1b_build_reference_owl(dataset: str, args):
    """
    Build a reference OWL with ALL patients (no --train-ids).
    Required once per dataset for node-type-classification and link-prediction.
    Returns the reference OWL path.
    """
    ref_name = _kg_name(dataset, args, ref=True)
    ref_owl  = Path(args.output_dir) / f"{ref_name}.owl"

    if ref_owl.exists() and not args.force_rebuild_reference:
        print(f"\n  Reference OWL already exists, skipping: {ref_owl}")
        return ref_owl

    cmd = [
        sys.executable, "buildontology.py",
        "--datasets",            dataset,
        "--task",                "patient-classification",   # no patient filtering
        "--version",             f"{args.version}_ref",
        "--go-depth-min",               str(args.go_depth_min),
        "--pathway-max-size",           str(args.pathway_max_size),
        "--string-threshold",           str(args.string_threshold),
        "--variance-percentile",        str(args.variance_percentile),
        "--expr-activity-percentile",   str(args.expr_activity_percentile),
        "--output-dir",                 args.output_dir,
        # No --train-ids: all patients included in reference OWL
    ]
    _run(cmd, f"Step 1b — build reference OWL  [{dataset}]")
    return ref_owl


# ── Step 2: prepare graph ─────────────────────────────────────────────────────

def step2_prepare_graph(dataset: str, task: str, fold_name: str, fold_k: int,
                         owl_path: Path, ptp_path: Path, ana_path: Path,
                         split_dir: Path, args):
    """
    Run prepare_graph.py twice per fold:
      1. Without augmentation  → enriched + not-enriched graphs
      2. With augmentation     → enriched + not-enriched graphs (aug)

    Always produces all four versions so augmented and non-augmented results
    can be compared without re-running the pipeline.
    """
    fold_dir = split_dir / fold_name

    # Base command shared by both runs
    base_cmd = [
        sys.executable, "prepare_data/prepare_graph.py",
        "--owl",        str(owl_path),
        "--task",       task,
        "--enrichment", getattr(args, "enrichment_filter", "both"),
        "--output",     args.graphs_dir,
        "--val-nodes",  str(fold_dir / "val_nodes.txt"),
        "--test-nodes", str(fold_dir / "test_nodes.txt"),
        "--val-labels",   str(fold_dir / "val_labels.tsv"),
        "--test-labels",  str(fold_dir / "test_labels.tsv"),
        "--train-labels", str(fold_dir / "train_labels.tsv"),
    ]

    if args.cross_validation:
        base_cmd += ["--fold-id", str(fold_k)]

    # All-node attributes (enables full inductive learning for all node types)
    if ana_path.exists():
        base_cmd += ["--all-node-attrs", str(ana_path)]

    # Patient inference edges
    val_expr  = fold_dir / "val_expression.tsv"
    test_expr = fold_dir / "test_expression.tsv"
    if ptp_path.exists() and val_expr.exists():
        base_cmd += [
            "--probe-to-protein", str(ptp_path),
            "--val-expression",   str(val_expr),
            "--test-expression",  str(test_expr),
        ]

    # Biological node inference edges (node-type-classification)
    val_bio  = fold_dir / "val_bio_edges.tsv"
    test_bio = fold_dir / "test_bio_edges.tsv"
    if val_bio.exists():
        base_cmd += ["--val-bio-edges",  str(val_bio),
                     "--test-bio-edges", str(test_bio)]

    # Edge split files (link-prediction)
    val_edges  = fold_dir / "val_edges.tsv"
    test_edges = fold_dir / "test_edges.tsv"
    if val_edges.exists():
        base_cmd += ["--val-edges",  str(val_edges),
                     "--test-edges", str(test_edges)]

    # Enrichment filter for the augmented run (may differ from Run 1)
    _ef      = getattr(args, "enrichment_filter",     "both")
    _aug_ef  = getattr(args, "aug_enrichment_filter", None) or _ef
    _aug_only = getattr(args, "aug_only", False)

    # Run 1: no augmentation (skipped when --aug-only)
    if not _aug_only:
        _run(base_cmd,
             f"Step 2a — prepare_graph  [{dataset} / {task} / {fold_name}]")

    # Run 2: only when --augment is requested
    if args.augment:
        cmd2 = list(base_cmd)
        if _aug_ef != _ef:
            idx = cmd2.index("--enrichment")
            cmd2[idx + 1] = _aug_ef
        _run(cmd2 + ["--augment"],
             f"Step 2b — prepare_graph  [{dataset} / {task} / {fold_name} / augmented]")


# ── Aug vs non-aug comparison ─────────────────────────────────────────────────

def _compare_aug_vs_nonaug(task: str, args):
    """
    After both augmented and non-augmented runs, call prepare_graph.py's
    save_comparison logic by reading the existing summary.json files and
    producing a comparison_{enriched}_vs_{enriched+aug}.json at the task level.

    Done for each enrichment level independently (enriched and not-enriched).
    """
    import json

    graphs_dir = Path(args.graphs_dir)
    task_dir   = graphs_dir / task

    for enr in ("enriched", "not-enriched"):
        summary_nonaug = task_dir / enr           / "summary.json"
        summary_aug    = task_dir / f"{enr}+aug"  / "summary.json"

        if not summary_nonaug.exists() or not summary_aug.exists():
            continue

        nonaug_manifests = json.loads(summary_nonaug.read_text()).get("folds", [])
        aug_manifests    = json.loads(summary_aug.read_text()).get("folds", [])

        if not nonaug_manifests or not aug_manifests:
            continue

        summaries = {enr: nonaug_manifests, f"{enr}+aug": aug_manifests}

        # Reuse prepare_graph.py's save_comparison via subprocess so we don't
        # duplicate the logic. Instead, write a minimal shim JSON and print.
        # ── inline comparison ──────────────────────────────────────────────
        numeric_keys = [
            "n_train_triples", "n_val_triples", "n_test_triples",
            "n_entities", "n_relations",
        ]

        def _mean(manifests, key):
            vals = [m[key] for m in manifests if key in m]
            return round(sum(vals) / len(vals), 1) if vals else None

        def _rel_mean(manifests):
            agg: dict = {}
            for m in manifests:
                for rel, c in m.get("relation_stats", {}).get("train", {}).items():
                    agg.setdefault(rel, []).append(c)
            return {r: round(sum(v) / len(v), 1) for r, v in agg.items()}

        tag_a, tag_b = enr, f"{enr}+aug"
        a_rels = _rel_mean(summaries[tag_a])
        b_rels = _rel_mean(summaries[tag_b])
        all_rels = sorted(set(a_rels) | set(b_rels))

        metrics = {}
        for key in numeric_keys:
            va = _mean(summaries[tag_a], key)
            vb = _mean(summaries[tag_b], key)
            if va is None or vb is None:
                continue
            metrics[key] = {
                tag_a: va, tag_b: vb,
                "delta": round(vb - va, 1),
                "ratio": round(vb / va, 3) if va else None,
            }

        rel_comparison = {
            rel: {
                tag_a: a_rels.get(rel, 0),
                tag_b: b_rels.get(rel, 0),
                "delta": round(b_rels.get(rel, 0) - a_rels.get(rel, 0), 1),
            }
            for rel in all_rels
        }

        out = {
            "task": task,
            "versions": [tag_a, tag_b],
            "metrics": metrics,
            "relation_comparison": rel_comparison,
        }

        out_path = task_dir / f"comparison_{tag_a}_vs_{tag_b}.json"
        out_path.write_text(json.dumps(out, indent=2))

        # ── print table ────────────────────────────────────────────────────
        col_w = 16
        bar = "─" * 70
        print(f"\n{bar}")
        print(f"  {tag_a.upper()} vs {tag_b.upper()}")
        print(f"{bar}")
        print(f"  {'Metric':<24} {tag_a:>{col_w}}  {tag_b:>{col_w}}  {'Delta':>10}")
        print(f"  {'-'*70}")
        for key, vals in metrics.items():
            print(f"  {key:<24} {vals[tag_a]:>{col_w}.1f}  "
                  f"{vals[tag_b]:>{col_w}.1f}  {vals['delta']:>+10.1f}")

        print(f"\n  Training triples per relation:")
        print(f"  {'Relation':<35} {tag_a:>{col_w}}  {tag_b:>{col_w}}  {'Delta':>10}")
        print(f"  {'-'*75}")
        for rel, vals in sorted(rel_comparison.items(),
                                 key=lambda x: -x[1][tag_b]):
            print(f"  {rel:<35} {vals[tag_a]:>{col_w}.0f}  "
                  f"{vals[tag_b]:>{col_w}.0f}  {vals['delta']:>+10.0f}")

        print(f"\n  Saved → {out_path}")


# ── Step 3: node embeddings ───────────────────────────────────────────────────

def step3_node_embeddings(args):
    """
    Run prepare_node_attributes.py once for the whole graphs_dir.
    Discovers all fold/enrichment subdirs automatically; shared cache avoids
    re-embedding the same URIs across folds and enrichment versions.
    """
    cmd = [
        sys.executable, "prepare_data/prepare_node_attributes.py",
        "--graphs-dir", args.graphs_dir,
        "--cache-dir",  args.node_emb_cache_dir,
        "--target-dim", str(args.node_emb_dim),
    ]
    _run(cmd, "Step 3 — prepare_node_attributes  [all folds]")


# ── Pipeline manifest ─────────────────────────────────────────────────────────

def _save_manifest(args, completed: list, failed: list):
    manifest = {
        "seed":               SEED,
        "datasets":           args.datasets,
        "tasks":              args.tasks,
        "cross_validation":   args.cross_validation,
        "n_folds":            args.n_folds if args.cross_validation else 1,
        "val_ratio":          args.val_ratio,
        "test_ratio":         args.test_ratio,
        "augment":            args.augment,
        "node_embeddings":    args.node_embeddings,
        "version":            args.version,
        "splits_dir":         args.splits_dir,
        "output_dir":         args.output_dir,
        "graphs_dir":         args.graphs_dir,
        "completed_steps":    completed,
        "failed_steps":       failed,
    }
    out = Path(args.graphs_dir) / "pipeline_manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    print(f"\nPipeline manifest saved → {out}")


# ── Main orchestrator ─────────────────────────────────────────────────────────

def run_all(args):
    import copy

    # Ensure top-level output directories exist
    for d in (args.splits_dir, args.output_dir, args.graphs_dir):
        Path(d).mkdir(parents=True, exist_ok=True)

    completed, failed = [], []
    n_folds_effective = args.n_folds if args.cross_validation else 1

    for dataset in args.datasets:
        # Each dataset gets its own graphs subdirectory to prevent fold collisions
        # when multiple datasets are processed sequentially.
        # Structure: <graphs_dir>/<dataset>/<task>/<enrichment>/fold_N/
        dataset_args = copy.copy(args)
        dataset_args.graphs_dir = str(Path(args.graphs_dir) / dataset)
        Path(dataset_args.graphs_dir).mkdir(parents=True, exist_ok=True)

        for task in args.tasks:
            print(f"\n{'='*70}")
            print(f"  DATASET: {dataset}  |  TASK: {task}")
            print(f"{'='*70}")

            # ── Reference OWL (once per dataset for node-type / link-prediction) ──
            reference_owl = None
            if task in NEEDS_REFERENCE_OWL:
                try:
                    reference_owl = step1b_build_reference_owl(dataset, dataset_args)
                    completed.append(f"step1b:{dataset}:{task}")
                except Exception as e:
                    print(f"\n  ERROR (step1b): {e}")
                    failed.append(f"step1b:{dataset}:{task}")
                    continue

            # ── Step 0: create splits ───────────────────────────────────────────
            try:
                split_dir = step0_create_splits(
                    dataset, task, dataset_args,
                    reference_owl=str(reference_owl) if reference_owl else None
                )
                completed.append(f"step0:{dataset}:{task}")
            except Exception as e:
                print(f"\n  ERROR (step0): {e}")
                failed.append(f"step0:{dataset}:{task}")
                continue

            # ── Steps 1 + 2: per fold ───────────────────────────────────────────
            for fold_k in range(n_folds_effective):
                fold_name = f"fold_{fold_k}" if dataset_args.cross_validation else "single"

                # Skip fold entirely if all expected graph dirs already have a
                # manifest.json (step 2 completed) and --skip-existing is set.
                if getattr(dataset_args, 'skip_existing', False):
                    _graphs_path = Path(dataset_args.graphs_dir) / task
                    _ef      = getattr(dataset_args, "enrichment_filter",     "both")
                    _aug_ef  = getattr(dataset_args, "aug_enrichment_filter", None) or _ef
                    _aug_only = getattr(dataset_args, "aug_only", False)
                    _variants = (["enriched", "not-enriched"] if _ef == "both" else [_ef]) \
                                if not _aug_only else []
                    if dataset_args.augment:
                        _variants += ["enriched+aug", "not-enriched+aug"] \
                                     if _aug_ef == "both" else [_aug_ef + "+aug"]
                    _all_done = all(
                        (_graphs_path / v / fold_name / "manifest.json").exists()
                        for v in _variants
                    )
                    if _all_done:
                        print(f"\n  [SKIP] All graph variants already exist for "
                              f"{dataset} / {task} / {fold_name}")
                        completed.append(f"step1:{dataset}:{task}:{fold_name}")
                        completed.append(f"step2:{dataset}:{task}:{fold_name}")
                        continue

                # Step 1: build training-only OWL
                try:
                    owl_path, ptp_path, ana_path = step1_build_owl(
                        dataset, task, fold_name, fold_k, split_dir, dataset_args
                    )
                    completed.append(f"step1:{dataset}:{task}:{fold_name}")
                except Exception as e:
                    print(f"\n  ERROR (step1 {fold_name}): {e}")
                    failed.append(f"step1:{dataset}:{task}:{fold_name}")
                    continue

                # Step 2: prepare graphs (both enrichments)
                try:
                    step2_prepare_graph(
                        dataset, task, fold_name, fold_k,
                        owl_path, ptp_path, ana_path, split_dir, dataset_args
                    )
                    completed.append(f"step2:{dataset}:{task}:{fold_name}")
                except Exception as e:
                    print(f"\n  ERROR (step2 {fold_name}): {e}")
                    failed.append(f"step2:{dataset}:{task}:{fold_name}")

    # ── Aug vs non-aug comparison (once per dataset+task, after all folds) ─────
    if args.augment and not getattr(args, "aug_only", False):
        for dataset in args.datasets:
            _dargs = copy.copy(args)
            _dargs.graphs_dir = str(Path(args.graphs_dir) / dataset)
            for task in args.tasks:
                try:
                    _compare_aug_vs_nonaug(task, _dargs)
                    completed.append(f"compare_aug:{dataset}:{task}")
                except Exception as e:
                    print(f"\n  ERROR (compare_aug {dataset} {task}): {e}")
                    failed.append(f"compare_aug:{dataset}:{task}")

    # ── Step 3: node embeddings (once per dataset, across all folds) ───────────
    if args.node_embeddings:
        for dataset in args.datasets:
            dataset_graphs_dir = str(Path(args.graphs_dir) / dataset)
            dataset_args_emb   = copy.copy(args)
            dataset_args_emb.graphs_dir = dataset_graphs_dir
            try:
                step3_node_embeddings(dataset_args_emb)
                completed.append(f"step3:node_embeddings:{dataset}")
            except Exception as e:
                print(f"\n  ERROR (step3 {dataset}): {e}")
                failed.append(f"step3:node_embeddings:{dataset}")

    # ── Summary ────────────────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"  PIPELINE COMPLETE")
    print(f"  Completed steps : {len(completed)}")
    if failed:
        print(f"  Failed steps    : {len(failed)}")
        for f in failed:
            print(f"    ✗ {f}")
    else:
        print(f"  All steps succeeded.")
    print(f"{'='*70}")

    _save_manifest(args, completed, failed)

    if failed:
        sys.exit(1)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Full OntoomicsKG pipeline orchestrator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # ── What to run ──────────────────────────────────────────────────────────
    p.add_argument("--datasets", nargs="+",
                   default=["GSE57065"],
                   choices=POSSIBLE_DATASETS,
                   help="Dataset(s) to process (default: GSE57065)")
    p.add_argument("--tasks", nargs="+",
                   default=ALL_TASKS,
                   choices=ALL_TASKS,
                   help=f"Task(s) to run (default: all three: {ALL_TASKS})")

    # ── Split config ─────────────────────────────────────────────────────────
    p.add_argument("--cross-validation", action="store_true",
                   help="K-fold CV (default: single train/val/test split)")
    p.add_argument("--n-folds", type=int, default=5,
                   help="Number of CV folds (default: 5)")
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="Validation fraction within training pool (default: 0.15)")
    p.add_argument("--test-ratio", type=float, default=0.15,
                   help="Test fraction in single-split mode (default: 0.15)")

    # ── Graph config ─────────────────────────────────────────────────────────
    p.add_argument("--augment", action="store_true",
                   help="Also produce augmented graph versions per fold. "
                        "Without this flag: enriched + not-enriched (no aug). "
                        "With this flag: all four versions — enriched, "
                        "enriched+aug, not-enriched, not-enriched+aug.")
    p.add_argument("--enrichment-filter", default="both",
                   choices=["enriched", "not-enriched", "both"],
                   help="Limit which enrichment variants are built. "
                        "'enriched' builds only enriched (and enriched+aug if --augment). "
                        "'not-enriched' builds only not-enriched (and not-enriched+aug). "
                        "'both' (default) builds all variants.")
    p.add_argument("--aug-enrichment-filter", default=None,
                   choices=["enriched", "not-enriched", "both"],
                   help="Enrichment filter for the augmented run only (Run 2). "
                        "If not set, uses --enrichment-filter. "
                        "Example: --enrichment-filter both --aug-enrichment-filter not-enriched "
                        "builds enriched/ + not-enriched/ + not-enriched+aug/ (3 variants).")
    p.add_argument("--aug-only", action="store_true",
                   help="Skip the non-augmented graph run (Step 2a). "
                        "Only builds the augmented variant (e.g. enriched+aug). "
                        "Requires --augment. Use with --enrichment-filter enriched "
                        "to build only enriched+aug without the unused enriched/ folder.")

    # ── Ontology config (passed to buildontology.py) ─────────────────────────
    p.add_argument("--version", default="v2.11",
                   help="Version tag for OWL output filenames (default: v2.11)")
    p.add_argument("--go-depth-min", type=int, default=4,
                   help="Minimum GO depth (default: 4)")
    p.add_argument("--pathway-max-size", type=int, default=500,
                   help="Max Reactome pathway size (default: 500)")
    p.add_argument("--string-threshold", type=float, default=0.7,
                   help="Minimum STRING score (default: 0.7)")
    p.add_argument("--variance-percentile", type=int, default=75,
                   help="Variance percentile for gene selection (default: 75)")
    p.add_argument("--expr-activity-percentile", type=int, default=10,
                   help="Gene-wise percentile threshold for expression edge sparsification. "
                        "Removes patient-protein edges where expression is in the bottom N%% "
                        "of that gene's training distribution. Creates patient-specific "
                        "topologies for a fair weighted vs. unweighted ablation. "
                        "Default: 10. Set 0 to disable.")

    # ── Output dirs ──────────────────────────────────────────────────────────
    p.add_argument("--splits-dir",  default="splits",
                   help="Directory for split files (default: splits)")
    p.add_argument("--output-dir",  default="output",
                   help="Directory for OWL files (default: output)")
    p.add_argument("--graphs-dir",  default="graphs",
                   help="Directory for prepared graph files (default: graphs)")

    # ── Label mode ───────────────────────────────────────────────────────────
    p.add_argument("--use-original-labels", action="store_true",
                   help="Use original (non-binarized) dataset labels for splits. "
                        "For GSE40012 this yields 5 classes instead of binary "
                        "disease/control. Splits are stored in --splits-dir.")

    # ── Reference OWL ────────────────────────────────────────────────────────
    p.add_argument("--force-rebuild-reference", action="store_true",
                   help="Force rebuild of reference OWL even if it already exists")
    p.add_argument("--skip-existing", action="store_true",
                   help="Skip folds whose graph directories (manifest.json) already exist. "
                        "Safe to use when resuming an interrupted pipeline run.")

    # ── Step 3: node embeddings ───────────────────────────────────────────────
    p.add_argument("--node-embeddings", action="store_true",
                   help="Run Step 3: generate node_initial_embeddings.pt for all folds "
                        "using ProtBERT (proteins) + BioBERT (GO/Pathway) + "
                        "numeric/categorical (patients). Shared URI cache avoids "
                        "recomputing embeddings across folds/enrichment versions.")
    p.add_argument("--node-emb-cache-dir", default="cache/node_embeddings",
                   help="URI-keyed embedding cache directory (default: cache/node_embeddings)")
    p.add_argument("--node-emb-dim", type=int, default=1024,
                   help="Target embedding dimension (default: 1024)")

    args = p.parse_args()

    if args.cross_validation and args.n_folds < 2:
        p.error("--n-folds must be >= 2 with --cross-validation")

    print(f"\n{'='*70}")
    print(f"  OntoomicsKG Pipeline")
    print(f"{'='*70}")
    print(f"  Datasets   : {args.datasets}")
    print(f"  Tasks      : {args.tasks}")
    print(f"  CV         : {args.cross_validation}"
          + (f" ({args.n_folds} folds)" if args.cross_validation else ""))
    print(f"  Val ratio  : {args.val_ratio}  |  Test ratio: {args.test_ratio}")
    print(f"  Augment    : {args.augment}"
          + (" (enriched + enriched+aug + not-enriched + not-enriched+aug)"
             if args.augment else " (enriched + not-enriched only)"))
    print(f"  Node emb.  : {args.node_embeddings}"
          + (f" (cache: {args.node_emb_cache_dir}, dim: {args.node_emb_dim})"
             if args.node_embeddings else ""))
    print(f"  Version    : {args.version}")
    print(f"  Seed       : {SEED}  (fixed, passed to all steps)")
    print(f"  Splits dir : {args.splits_dir}")
    print(f"  OWL dir    : {args.output_dir}")
    print(f"  Graphs dir : {args.graphs_dir}")
    print(f"{'='*70}")

    run_all(args)


if __name__ == "__main__":
    main()
