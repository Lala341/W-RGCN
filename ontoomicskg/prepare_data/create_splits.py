#!/usr/bin/env python3
"""
create_splits.py — Step 0: task-aware data split BEFORE building any OWL.

Must be run BEFORE buildontology.py for every task.
The task type determines what is split; the OWL is always built
from training data only (no information from val/test enters the graph).

Split strategy per task
-----------------------
  patient-classification    Split: patient NODES (stratified by disease status).
                            Input needed: GEO dataset (no OWL required).
                            OWL built later with only training patients.

  node-type-classification  Split: ALL NODES (PatientSample + Protein + GOTerm
                            + Pathway), stratified by node type.
                            Input needed: reference OWL (--reference-owl) that
                            was built once with all data to enumerate all nodes.
                            OWL rebuilt per fold with only training nodes.

  link-prediction           Split: ALL EDGES (all relation types), stratified
                            by relation type. Nodes that appear exclusively in
                            val/test edges are treated as val/test nodes.
                            Input needed: reference OWL (--reference-owl).
                            OWL rebuilt per fold with only training edges/nodes.

Output (per fold)
-----------------
  splits/{dataset}/{task}/[fold_{k} | single]/
      train_nodes.txt          one node URI per line  (all tasks)
      val_nodes.txt
      test_nodes.txt
      train_edges.tsv          head  relation  tail  weight  (link-prediction)
      val_edges.tsv
      test_edges.tsv
      train_patient_ids.txt    subset of patient sample IDs  (for buildontology.py)
      val_patient_ids.txt
      test_patient_ids.txt
      val_expression.tsv       raw probe expression for val patients
      test_expression.tsv
      val_labels.tsv           sample_id  label  (disease status for patients;
      test_labels.tsv                              node type for non-patient nodes)
      split_info.json

Usage
-----
  # patient-classification, 5-fold CV:
  python prepare_data/create_splits.py \\
      --dataset GSE57065 --task patient-classification \\
      --cross-validation --n-folds 5 --output splits

  # node-type-classification, 5-fold CV (needs reference OWL):
  python prepare_data/create_splits.py \\
      --dataset GSE57065 --task node-type-classification \\
      --reference-owl output/GSE57065_ref.owl \\
      --cross-validation --n-folds 5 --output splits

  # link-prediction, single split (needs reference OWL):
  python prepare_data/create_splits.py \\
      --dataset GSE57065 --task link-prediction \\
      --reference-owl output/GSE57065_ref.owl \\
      --val-ratio 0.15 --test-ratio 0.15 --output splits

Next steps (per fold)
---------------------
  python buildontology.py --datasets GSE57065 \\
      --task <task> \\
      --train-ids   splits/GSE57065/<task>/fold_0/train_patient_ids.txt \\
      --train-nodes splits/GSE57065/<task>/fold_0/train_nodes.txt \\
      --fold-id 0

  python prepare_data/prepare_graph.py \\
      --owl  output/GSE57065_..._fold_0.owl \\
      --task <task> --fold-id 0 \\
      --probe-to-protein output/GSE57065_..._fold_0_probe_to_protein.tsv \\
      --val-nodes   splits/GSE57065/<task>/fold_0/val_nodes.txt \\
      --test-nodes  splits/GSE57065/<task>/fold_0/test_nodes.txt \\
      [--val-expression  ... --val-labels  ... (patient nodes only)]
      [--val-edges  ...  --test-edges  ...  (link-prediction only)]
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.datasets import (load_geo_data, extract_sample_status,
                            extract_sample_status_original,
                            get_representative_sample_ids)
from utils.genes import create_expression_data

SEED = 42


# ── Edge split helper (shared with prepare_graph.py) ─────────────────────────

def _safe_relation_split(df: pd.DataFrame, val_ratio: float, test_ratio: float,
                          seed: int):
    """
    Split edges stratified by relation type with a hard guarantee:
    EVERY relation type has ≥1 example in the training set.

    n = 1  →  all to train
    n = 2  →  1 train, 1 test
    n = 3  →  1 train, 1 val, 1 test
    n ≥ 4  →  proportional; reduce val first, then test until train ≥ 1
    """
    cols = list(df.columns)
    tr_p, val_p, tst_p = [], [], []

    for _, grp in df.groupby("relation"):
        g = grp.sample(frac=1, random_state=seed).reset_index(drop=True)
        n = len(g)
        if n == 1:
            tr_p.append(g)
        elif n == 2:
            tr_p.append(g.iloc[:1])
            tst_p.append(g.iloc[1:])
        elif n == 3:
            tr_p.append(g.iloc[:1])
            val_p.append(g.iloc[1:2])
            tst_p.append(g.iloc[2:])
        else:
            nt = max(1, int(n * test_ratio))
            nv = max(1, int(n * val_ratio))
            while n - nt - nv < 1 and nv > 0:
                nv -= 1
            while n - nt - nv < 1 and nt > 0:
                nt -= 1
            n_tr = n - nt - nv
            tst_p.append(g.iloc[-nt:]          if nt > 0 else pd.DataFrame(columns=cols))
            val_p.append(g.iloc[-(nt+nv):-nt]  if nv > 0 else pd.DataFrame(columns=cols))
            tr_p.append(g.iloc[:n_tr])

    def _cat(parts):
        parts = [p for p in parts if not p.empty]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)

    return _cat(tr_p), _cat(val_p), _cat(tst_p)

POSSIBLE_DATASETS = [
    {"name": "GSE57065", "filepath": "data/GSE57065_family.soft.gz",  "gpl": "data/GPL570.txt"},
    {"name": "GSE54514", "filepath": "data/GSE54514_family.soft.gz",  "gpl": "data/GPL6947-13512.txt"},
    {"name": "GSE65682", "filepath": "data/GSE65682_family.soft.gz",  "gpl": "data/GPL13667-15572.txt"},
    {"name": "GSE76293", "filepath": "data/GSE76293_family.soft.gz",  "gpl": "data/GPL570-55999.txt"},
    {"name": "GSE40012", "filepath": "data/GSE40012_family.soft.gz",  "gpl": "data/GPL6947-13512.txt"},
    # New datasets
    {"name": "GSE66099", "filepath": "data/GSE66099_family.soft.gz",  "gpl": "data/GPL570.txt"},
    {"name": "GSE95233", "filepath": "data/GSE95233_family.soft.gz",  "gpl": "data/GPL570.txt"},
    {"name": "GSE49454", "filepath": "data/GSE49454_family.soft.gz",  "gpl": "data/GPL10558.txt"},
    {"name": "GSE65391", "filepath": "data/GSE65391_family.soft.gz",  "gpl": "data/GPL10558-50081.txt"},
]

_NS = "http://purl.obolibrary.org/obo/go.owl#"


# ── Node type helper (mirrors prepare_graph.py) ───────────────────────────────

def _node_type(uri: str) -> str:
    if "Sample_"  in uri:              return "PatientSample"
    if "Protein_" in uri:              return "Protein"
    if "/GO_" in uri or "#GO_" in uri: return "GOTerm"
    if "Event_"   in uri:              return "Pathway"
    return "Other"


def _patient_id(uri: str) -> str:
    """Extract GEO sample accession from a PatientSample URI."""
    return uri.split("Sample_")[-1]


# ── Reference OWL parsing (lightweight — only nodes and triples) ──────────────

def _parse_reference_owl(owl_file: str):
    """
    Parse a reference OWL to obtain all (head, relation, tail, weight) triples
    and the full node set.  Returns (triples_df, all_nodes_list, node_types).
    """
    from rdflib import Graph, URIRef, Literal
    from rdflib.namespace import RDF, OWL
    import re

    _BAD = re.compile(r"^(.*)#\{.*\}(.+)$")
    def _n(s):
        m = _BAD.match(s)
        return f"{m.group(1)}#{m.group(2)}" if m else s

    # Relations that carry semantic meaning (from prepare_graph.py constants)
    PATIENT_RELS = {f"{_NS}expressesGeneProduct", f"{_NS}expressedIn"}
    PPI_RELS     = {f"{_NS}hasPhysicalInteractionWith", f"{_NS}hasFunctionalInteractionWith"}
    BIO_RELS     = {
        f"{_NS}annotatedWithGO",    f"{_NS}goAnnotationOf",
        f"{_NS}isAGO",              f"{_NS}hasSubclassOfGO",
        f"{_NS}partOfGO",           f"{_NS}hasPartGO",
        f"{_NS}regulatesGO",        f"{_NS}regulatedByGO",
        f"{_NS}memberOfPathway",    f"{_NS}pathwayContainsGeneProduct",
        f"{_NS}isAPathway",         f"{_NS}hasSubpathway",
    }
    ALL_RELS = PATIENT_RELS | PPI_RELS | BIO_RELS

    WEIGHT_PROPS = {
        f"{_NS}hasExpressionValue", f"{_NS}hasScoreInteraction",
        f"{_NS}hasnscore", f"{_NS}hasfscore", f"{_NS}haspscore",
        f"{_NS}hasascore", f"{_NS}hasescore", f"{_NS}hasdscore", f"{_NS}hastscore",
    }

    print(f"  Parsing reference OWL: {owl_file} ...")
    g = Graph()
    g.parse(owl_file, format="xml")

    wp_refs = {URIRef(p) for p in WEIGHT_PROPS}
    weight_map = {}
    for ax in g.subjects(RDF.type, OWL.Axiom):
        s = g.value(ax, OWL.annotatedSource)
        p = g.value(ax, OWL.annotatedProperty)
        o = g.value(ax, OWL.annotatedTarget)
        if None in (s, p, o):
            continue
        key = (_n(str(s)), _n(str(p)), _n(str(o)))
        for wp in wp_refs:
            for lit in g.objects(ax, wp):
                if isinstance(lit, Literal):
                    try:
                        weight_map[key] = float(lit.toPython())
                    except Exception:
                        pass

    rows = []
    for s, p, o in g:
        if isinstance(o, Literal):
            continue
        ss, pp, oo = _n(str(s)), _n(str(p)), _n(str(o))
        if pp not in ALL_RELS:
            continue
        rows.append((ss, pp, oo, weight_map.get((ss, pp, oo), 1.0)))

    triples = pd.DataFrame(rows, columns=["head", "relation", "tail", "weight"])
    triples = triples.drop_duplicates(subset=["head", "relation", "tail"])

    all_nodes = list(set(triples["head"]) | set(triples["tail"]))
    node_types = [_node_type(u) for u in all_nodes]
    print(f"  {len(triples):,} triples | {len(all_nodes):,} nodes")
    print(f"  Node types: {dict(Counter(node_types))}")
    return triples, all_nodes, node_types


# ── GEO data loading ──────────────────────────────────────────────────────────

def _load_geo(dataset: dict, use_original_labels: bool = False):
    gse, _ = load_geo_data(dataset["filepath"], dataset["gpl"], dataset["name"])
    sample_ids = list(gse.gsms.keys())
    if use_original_labels:
        labels = extract_sample_status_original(gse, dataset["name"])
    else:
        labels = extract_sample_status(gse, dataset["name"])
    expr_df    = create_expression_data(gse)

    # Longitudinal deduplication / study-part filter (must happen before any split)
    rep_ids = get_representative_sample_ids(gse, dataset["name"])
    if rep_ids is not None:
        keep_mask  = [sid in rep_ids for sid in sample_ids]
        sample_ids = [s for s, k in zip(sample_ids, keep_mask) if k]
        labels     = [l for l, k in zip(labels, keep_mask) if k]
        expr_df    = expr_df[expr_df.index.isin(rep_ids)]

    return sample_ids, labels, expr_df


# ── Stratified split helpers ──────────────────────────────────────────────────

def _do_splits(items, strat_labels, cv, n_folds, val_ratio, test_ratio):
    """
    Return list of (train, val, test) index splits.
    strat_labels must align with items.
    """
    if not cv:
        tv, test, tv_lbl, _ = train_test_split(
            items, strat_labels,
            test_size=test_ratio, stratify=strat_labels, random_state=SEED
        )
        tr, val = train_test_split(
            tv, test_size=val_ratio / (1.0 - test_ratio),
            stratify=tv_lbl, random_state=SEED
        )
        return [(tr, val, test)]

    if n_folds < 2:
        raise ValueError("--n-folds must be >= 2 with --cross-validation")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    folds = []
    for tv_idx, test_idx in skf.split(items, strat_labels):
        test_ = [items[i] for i in test_idx]
        pool  = [items[i] for i in tv_idx]
        pool_lbl = [strat_labels[i] for i in tv_idx]
        tr, val = train_test_split(
            pool, test_size=val_ratio, stratify=pool_lbl, random_state=SEED
        )
        folds.append((tr, val, test_))
    return folds


# ── Per-task split builders ───────────────────────────────────────────────────

def splits_patient_classification(dataset, cv, n_folds, val_ratio, test_ratio,
                                   use_original_labels: bool = False):
    """
    Split: patient nodes only, stratified by disease-status label.
    Returns list of fold dicts (see _fold_dict).
    No reference OWL needed.
    """
    sample_ids, labels, expr_df = _load_geo(dataset, use_original_labels=use_original_labels)
    labels_map = dict(zip(sample_ids, labels))
    print(f"  {len(sample_ids)} patients | labels: {dict(Counter(labels))}")

    folds_raw = _do_splits(sample_ids, labels, cv, n_folds, val_ratio, test_ratio)

    ns = _NS
    result = []
    for tr_ids, val_ids, test_ids in folds_raw:
        # Node URIs
        tr_nodes  = [f"{ns}Sample_{s}" for s in tr_ids]
        val_nodes = [f"{ns}Sample_{s}" for s in val_ids]
        tst_nodes = [f"{ns}Sample_{s}" for s in test_ids]

        result.append({
            "train_nodes": tr_nodes,
            "val_nodes":   val_nodes,
            "test_nodes":  tst_nodes,
            # Patient IDs for buildontology.py --train-ids
            "train_patient_ids": tr_ids,
            "val_patient_ids":   val_ids,
            "test_patient_ids":  test_ids,
            # Labels: disease status
            "train_labels": {f"{ns}Sample_{s}": labels_map[s] for s in tr_ids},
            "val_labels":   {f"{ns}Sample_{s}": labels_map[s] for s in val_ids},
            "test_labels":  {f"{ns}Sample_{s}": labels_map[s] for s in test_ids},
            # Expression matrices (all probes, no variance filter yet)
            "train_expression": expr_df.loc[[s for s in tr_ids   if s in expr_df.index]],
            "val_expression":   expr_df.loc[[s for s in val_ids  if s in expr_df.index]],
            "test_expression":  expr_df.loc[[s for s in test_ids if s in expr_df.index]],
            # No edge split for this task
            "train_edges": None, "val_edges": None, "test_edges": None,
        })
    return result


def splits_node_type_classification(dataset, reference_owl, cv, n_folds,
                                     val_ratio, test_ratio):
    """
    Split: ALL nodes (all types), stratified by node type.
    Patient nodes also get expression data saved for inference.
    Reference OWL must include all patients (built without --train-ids).
    """
    sample_ids, labels, expr_df = _load_geo(dataset)
    labels_map = dict(zip(sample_ids, labels))

    triples, all_nodes, node_types = _parse_reference_owl(reference_owl)

    folds_raw = _do_splits(all_nodes, node_types, cv, n_folds, val_ratio, test_ratio)

    ns = _NS
    result = []
    for tr_nodes, val_nodes, tst_nodes in folds_raw:
        tr_set  = set(tr_nodes)
        val_set = set(val_nodes)
        tst_set = set(tst_nodes)

        # Patient IDs for buildontology.py --train-ids
        tr_pids  = [_patient_id(u) for u in tr_nodes  if "Sample_" in u]
        val_pids = [_patient_id(u) for u in val_nodes if "Sample_" in u]
        tst_pids = [_patient_id(u) for u in tst_nodes if "Sample_" in u]

        # Label = node type for all nodes
        all_type_map = dict(zip(all_nodes, node_types))
        val_labels  = {u: all_type_map[u] for u in val_set}
        test_labels = {u: all_type_map[u] for u in tst_set}

        # Expression for val/test PATIENT nodes (needed for inference edges)
        val_expr  = expr_df.loc[[s for s in val_pids  if s in expr_df.index]]
        test_expr = expr_df.loc[[s for s in tst_pids  if s in expr_df.index]]

        # Edges for val/test non-patient nodes: connections to training nodes
        # (these are used by prepare_graph.py to add inference edges)
        def _inference_edges(held_out_uris):
            """Edges from held-out nodes to training nodes (one-hop only)."""
            mask = (
                (triples["head"].isin(held_out_uris) & triples["tail"].isin(tr_set)) |
                (triples["tail"].isin(held_out_uris) & triples["head"].isin(tr_set))
            )
            return triples[mask].copy()

        val_non_patient  = {u for u in val_set  if "Sample_" not in u}
        test_non_patient = {u for u in tst_set  if "Sample_" not in u}

        result.append({
            "train_nodes": tr_nodes,
            "val_nodes":   val_nodes,
            "test_nodes":  tst_nodes,
            "train_patient_ids": tr_pids,
            "val_patient_ids":   val_pids,
            "test_patient_ids":  tst_pids,
            "train_labels": {u: labels_map.get(_patient_id(u), "") for u in tr_nodes  if "Sample_" in u},
            "val_labels":   val_labels,
            "test_labels":  test_labels,
            "train_expression": expr_df.loc[[s for s in tr_pids  if s in expr_df.index]],
            "val_expression":   val_expr,
            "test_expression":  test_expr,
            # Biological node inference edges (stored as TSV later)
            "val_bio_edges":  _inference_edges(val_non_patient),
            "test_bio_edges": _inference_edges(test_non_patient),
            # No edge split for this task
            "train_edges": None, "val_edges": None, "test_edges": None,
        })
    return result


def splits_link_prediction(dataset, reference_owl, cv, n_folds,
                            val_ratio, test_ratio):
    """
    Split: ALL edges (all relation types), stratified by relation.
    Nodes that appear ONLY in val/test edges are treated as val/test nodes.
    Reference OWL must include all patients (built without --train-ids).
    """
    sample_ids, labels, expr_df = _load_geo(dataset)
    labels_map = dict(zip(sample_ids, labels))

    triples, all_nodes, node_types = _parse_reference_owl(reference_owl)

    # Edge-level stratified split (guarantees ≥1 training example per relation)
    import numpy as np
    all_edges = triples.reset_index(drop=True)

    if not cv:
        tr, val, tst = _safe_relation_split(all_edges, val_ratio, test_ratio, SEED)
        folds_raw = [(tr, val, tst)]
    else:
        if n_folds < 2:
            raise ValueError("--n-folds must be >= 2 with --cross-validation")

        # Relations with n < n_folds: always in training (can't hold one out per fold)
        always_train: list = []
        splittable: dict = {}
        for _, grp in all_edges.groupby("relation"):
            g = grp.sample(frac=1, random_state=SEED).reset_index(drop=True)
            if len(g) < n_folds:
                always_train.append(g)
            else:
                for k, chunk in enumerate(np.array_split(g, n_folds)):
                    splittable.setdefault(k, []).append(chunk)

        always_df = (pd.concat(always_train, ignore_index=True)
                     if always_train else pd.DataFrame(columns=list(all_edges.columns)))

        folds_raw = []
        for k in range(n_folds):
            test = (pd.concat(splittable[k], ignore_index=True)
                    if splittable.get(k) else pd.DataFrame(columns=list(all_edges.columns)))
            tv = pd.concat(
                [c for fk, cs in splittable.items() if fk != k for c in cs],
                ignore_index=True
            )
            # Always-training edges added back to every fold
            tv = pd.concat([tv, always_df], ignore_index=True)
            # Val split within training pool
            # _safe_relation_split returns (train, val, test); test_ratio=0.0 → empty test
            train, val, _ = _safe_relation_split(
                tv.sample(frac=1, random_state=SEED + k).reset_index(drop=True),
                val_ratio, 0.0, SEED + k
            )
            folds_raw.append((train, val, test))

    ns = _NS
    result = []
    for tr_edges, val_edges, tst_edges in folds_raw:
        tr_nodes  = set(tr_edges["head"]) | set(tr_edges["tail"])
        val_nodes = (set(val_edges["head"]) | set(val_edges["tail"])) - tr_nodes
        tst_nodes = (set(tst_edges["head"]) | set(tst_edges["tail"])) - tr_nodes - val_nodes

        tr_pids  = [_patient_id(u) for u in tr_nodes  if "Sample_" in u]
        val_pids = [_patient_id(u) for u in val_nodes if "Sample_" in u]
        tst_pids = [_patient_id(u) for u in tst_nodes if "Sample_" in u]

        # Val/test labels: disease status for patients, empty for others
        nt_map = dict(zip(all_nodes, node_types))
        val_labels  = {}
        test_labels = {}
        for u in val_nodes:
            val_labels[u]  = labels_map.get(_patient_id(u), nt_map.get(u, ""))  if "Sample_" in u else nt_map.get(u, "")
        for u in tst_nodes:
            test_labels[u] = labels_map.get(_patient_id(u), nt_map.get(u, "")) if "Sample_" in u else nt_map.get(u, "")

        val_expr  = expr_df.loc[[s for s in val_pids  if s in expr_df.index]]
        test_expr = expr_df.loc[[s for s in tst_pids  if s in expr_df.index]]

        result.append({
            "train_nodes": list(tr_nodes),
            "val_nodes":   list(val_nodes),
            "test_nodes":  list(tst_nodes),
            "train_patient_ids": tr_pids,
            "val_patient_ids":   val_pids,
            "test_patient_ids":  tst_pids,
            "train_labels": {u: labels_map.get(_patient_id(u), "") for u in tr_nodes if "Sample_" in u},
            "val_labels":   val_labels,
            "test_labels":  test_labels,
            "train_expression": expr_df.loc[[s for s in tr_pids  if s in expr_df.index]],
            "val_expression":   val_expr,
            "test_expression":  test_expr,
            # Edge splits (all relation types)
            "train_edges": tr_edges,
            "val_edges":   val_edges,
            "test_edges":  tst_edges,
            "val_bio_edges":  None,
            "test_bio_edges": None,
        })
    return result


# ── Saving ────────────────────────────────────────────────────────────────────

def _write_ids(path: Path, uris):
    path.write_text("\n".join(uris) + ("\n" if uris else ""))


def save_fold(fold_dir: Path, fold_name: str, fold_k: int,
              fold: dict, dataset_name: str, task: str):
    fold_dir.mkdir(parents=True, exist_ok=True)

    # ─ node lists ─
    for name in ("train", "val", "test"):
        _write_ids(fold_dir / f"{name}_nodes.txt", fold[f"{name}_nodes"])

    # ─ patient ID lists (for buildontology.py --train-ids) ─
    for name in ("train", "val", "test"):
        _write_ids(fold_dir / f"{name}_patient_ids.txt", fold[f"{name}_patient_ids"])

    # ─ label TSVs (disease status or node type) ─
    for name in ("train", "val", "test"):
        labels_dict = fold.get(f"{name}_labels", {})
        if not labels_dict:
            continue
        rows = [
            (uri.split("Sample_")[-1] if "Sample_" in uri else uri, lbl)
            for uri, lbl in labels_dict.items()
        ]
        pd.DataFrame(rows, columns=["id", "label"]).to_csv(
            fold_dir / f"{name}_labels.tsv", sep="\t", index=False
        )

    # ─ raw expression for train/val/test patients ─
    # train used by baseline_classifier.py; val/test used by prepare_graph.py.
    # Variance filtering happens in buildontology.py / baseline on training data only.
    for name in ("train", "val", "test"):
        expr = fold.get(f"{name}_expression")
        if expr is not None and not expr.empty:
            expr.to_csv(fold_dir / f"{name}_expression.tsv", sep="\t")
        else:
            pd.DataFrame().to_csv(fold_dir / f"{name}_expression.tsv", sep="\t")

    # ─ edge splits (link-prediction) ─
    for name in ("train", "val", "test"):
        edges = fold.get(f"{name}_edges")
        if edges is not None:
            edges.to_csv(fold_dir / f"{name}_edges.tsv", sep="\t", index=False)

    # ─ biological node inference edges (node-type-classification) ─
    for name in ("val", "test"):
        bio_edges = fold.get(f"{name}_bio_edges")
        if bio_edges is not None and not bio_edges.empty:
            bio_edges.to_csv(fold_dir / f"{name}_bio_edges.tsv", sep="\t", index=False)

    # ─ split_info.json ─
    tr_lbls = [fold["val_labels"].get(u, "") for u in fold["train_nodes"]]  # unused, just for reference
    info = {
        "dataset":  dataset_name,
        "task":     task,
        "fold":     fold_k,
        "fold_name": fold_name,
        "n_train_nodes": len(fold["train_nodes"]),
        "n_val_nodes":   len(fold["val_nodes"]),
        "n_test_nodes":  len(fold["test_nodes"]),
        "n_train_patients": len(fold["train_patient_ids"]),
        "n_val_patients":   len(fold["val_patient_ids"]),
        "n_test_patients":  len(fold["test_patient_ids"]),
        "label_distribution": {
            "val":  dict(Counter(fold["val_labels"].values())),
            "test": dict(Counter(fold["test_labels"].values())),
        },
    }
    if fold.get("train_edges") is not None:
        info["n_train_edges"] = len(fold["train_edges"])
        info["n_val_edges"]   = len(fold["val_edges"])
        info["n_test_edges"]  = len(fold["test_edges"])

    (fold_dir / "split_info.json").write_text(json.dumps(info, indent=2))

    print(f"  [{fold_name}] nodes train={info['n_train_nodes']} | "
          f"val={info['n_val_nodes']} | test={info['n_test_nodes']}")
    print(f"    patients: train={info['n_train_patients']} | "
          f"val={info['n_val_patients']} | test={info['n_test_patients']}")
    if fold.get("val_labels"):
        print(f"    val label dist: {info['label_distribution']['val']}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Step 0: task-aware data split before building any OWL.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--dataset", required=True,
                   help="Dataset name (e.g. GSE57065)")
    p.add_argument("--task", required=True,
                   choices=["patient-classification",
                            "node-type-classification",
                            "link-prediction"],
                   help="Task type determines what is split")
    p.add_argument("--reference-owl", default=None,
                   help="Path to a reference OWL built with ALL data (all patients). "
                        "Required for node-type-classification and link-prediction "
                        "to enumerate all nodes/edges before splitting.")
    p.add_argument("--cross-validation", action="store_true",
                   help="K-fold CV instead of a single split")
    p.add_argument("--n-folds", type=int, default=5,
                   help="Number of CV folds (default: 5)")
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="Validation fraction within the training pool (default: 0.15)")
    p.add_argument("--test-ratio", type=float, default=0.15,
                   help="Test fraction in single-split mode (default: 0.15)")
    p.add_argument("--output", default="splits",
                   help="Base output directory (default: splits)")
    p.add_argument("--use-original-labels", action="store_true",
                   help="Use original (non-binarized) dataset labels instead of "
                        "collapsing to binary disease/control. "
                        "For GSE40012 this yields 5 classes.")
    args = p.parse_args()

    dataset = next((d for d in POSSIBLE_DATASETS if d["name"] == args.dataset), None)
    if dataset is None:
        p.error(f"Unknown dataset '{args.dataset}'. "
                f"Available: {[d['name'] for d in POSSIBLE_DATASETS]}")

    if args.task in ("node-type-classification", "link-prediction") \
            and not args.reference_owl:
        p.error(f"--reference-owl is required for --task {args.task}. "
                f"Build a reference OWL first with all patients:\n"
                f"  python buildontology.py --datasets {args.dataset} "
                f"--version ref  (no --train-ids)")

    print(f"Task: {args.task} | Dataset: {args.dataset}")

    if args.task == "patient-classification":
        folds = splits_patient_classification(
            dataset, args.cross_validation, args.n_folds,
            args.val_ratio, args.test_ratio,
            use_original_labels=args.use_original_labels,
        )
    elif args.task == "node-type-classification":
        folds = splits_node_type_classification(
            dataset, args.reference_owl, args.cross_validation,
            args.n_folds, args.val_ratio, args.test_ratio,
        )
    else:  # link-prediction
        folds = splits_link_prediction(
            dataset, args.reference_owl, args.cross_validation,
            args.n_folds, args.val_ratio, args.test_ratio,
        )

    base_out = Path(args.output) / args.dataset / args.task
    for fold_k, fold in enumerate(folds):
        fold_name = f"fold_{fold_k}" if args.cross_validation else "single"
        save_fold(base_out / fold_name, fold_name, fold_k,
                  fold, args.dataset, args.task)

    print(f"\nSplits saved → {base_out}")
    print("\nNext: build per-fold OWL with training data only:")
    fold_name = "fold_0" if args.cross_validation else "single"
    fold_dir  = base_out / fold_name
    print(f"  python buildontology.py --datasets {args.dataset} "
          f"--task {args.task} "
          f"--train-ids   {fold_dir}/train_patient_ids.txt "
          f"--train-nodes {fold_dir}/train_nodes.txt "
          f"--fold-id 0")


if __name__ == "__main__":
    main()
