#!/usr/bin/env python3
"""
prepare_graph.py — Data-leakage-free graph preparation for R-GCN.

Pipeline
--------
Patient-classification (inductive — recommended, leakage-free):
  Step 0  create_patient_splits.py   → train/val/test IDs + val/test expression
  Step 1  buildontology.py --train-ids  → training-only OWL + probe_to_protein.tsv
  Step 2  prepare_graph.py --probe-to-protein  → adds inference edges for val/test
          (no internal patient splitting; the fold is already encoded in the OWL)

Link-prediction / node-type-classification (transductive — internal CV):
  Step 1  buildontology.py (all patients)
  Step 2  prepare_graph.py --cross-validation (splits internally)

Tasks
-----
  patient-classification    Inductive. When --probe-to-protein is provided the
                            OWL already contains only training patients. Val/test
                            inference edges are built from expression files.
                            (Legacy mode: without --probe-to-protein the script
                            falls back to splitting from the OWL directly.)

  link-prediction           Transductive. Edges split stratified by relation
                            type. Val/test edges must have both endpoints in
                            the training node set.

  node-type-classification  Transductive. All edges always visible. Node
                            label = ontological type (PatientSample / Protein
                            / GOTerm / Pathway). Label masks change per fold.

Enrichment
----------
  enriched      PPI + patients + GO terms + pathways
  not-enriched  PPI + patients only (no GO / pathway nodes)
  both          Generate enriched AND not-enriched at the same time

Augmentation (--augment, applied to TRAINING only)
---------------------------------------------------
  Symmetry   : hasPhysicalInteractionWith, hasFunctionalInteractionWith
  Transitivity: isAGO, partOfGO, isAPathway (one compositional step)
  (Inversion removed — inverse edges are added at model-load time in models.py
   so TSVs stay leakage-free for LP evaluation)

Output structure
----------------
  output/{task}/{enrichment}/[fold_{k} | single]/
      graph/
          train.tsv          head_id  rel_id  tail_id  weight  (augmented)
          val.tsv            head_id  rel_id  tail_id  weight  (original)
          test.tsv           head_id  rel_id  tail_id  weight  (original)
          entities.tsv       id  uri
          relations.tsv      id  uri
      labels/
          train_labels.tsv   node_id  node_uri  label
          val_labels.tsv
          test_labels.tsv
      attributes/
          node_attributes.tsv  node_id  node_uri  attribute  value
                               (hasDiseaseStatus excluded — lives in labels/)
      manifest.json

Usage examples
--------------
  # Patient-classification (leakage-free — recommended):
  #   First run create_patient_splits.py, then buildontology.py with --train-ids,
  #   then this script once per fold:
  python prepare_graph.py \\
      --owl output/GSE57065_enriched_ontology_varfilter_v2.11_fold_0.owl \\
      --task patient-classification --enrichment enriched --fold-id 0 --augment \\
      --probe-to-protein output/GSE57065_enriched_ontology_varfilter_v2.11_fold_0_probe_to_protein.tsv \\
      --val-expression  splits/GSE57065/fold_0/val_expression.tsv \\
      --val-labels      splits/GSE57065/fold_0/val_labels.tsv \\
      --test-expression splits/GSE57065/fold_0/test_expression.tsv \\
      --test-labels     splits/GSE57065/fold_0/test_labels.tsv \\
      --all-node-attrs output/GSE57065_enriched_ontology_varfilter_v2.11_fold_0_all_node_attrs.tsv

  # Link prediction, single split, both enrichment versions
  python prepare_graph.py --owl output/GSE57065.owl \\
      --task link-prediction --enrichment both

  # Node-type classification, 5-fold CV
  python prepare_graph.py --owl output/GSE57065.owl \\
      --task node-type-classification --cross-validation --n-folds 5

Full inductive learning (--all-node-attrs)
------------------------------------------
  When buildontology.py is run with --train-ids / --train-nodes, the OWL contains
  only training nodes. Val/test nodes are added later as inference nodes, but their
  attributes (age/gender for patients, hasUniprotID for proteins, hasName for
  pathways) would be missing from node_attributes.tsv — causing zero-vector
  initial embeddings for those nodes.

  buildontology.py now saves {name_file}_all_node_attrs.tsv automatically,
  capturing attributes for ALL nodes BEFORE any train/val/test filter.
  Passing it here via --all-node-attrs merges the missing rows into
  node_attributes.tsv so every node — regardless of split — starts from a
  meaningful feature vector.

  Node type coverage:
    Patients  → hasAge, hasGender, hasSeverity, … (demographic attrs)
    Proteins  → hasUniprotID (used by ProtBERT embedding in prepare_node_attributes.py)
    Pathways  → hasName (used by BioBERT embedding)
    GO terms  → hasName is never set in the OWL; zero-vector regardless

  - hasDiseaseStatus is never written here (it lives in labels/, not attributes/).
  - Rows already present in the OWL (training nodes) are not duplicated.
  - Works for all three task types.
  - When using run_pipeline.py this is passed automatically; no action needed.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph, URIRef, Literal
from rdflib.namespace import RDF, OWL
from sklearn.model_selection import StratifiedKFold, train_test_split

# ── JSON encoder (handles numpy int64 / float64) ─────────────────────────────

class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ── Namespace & relation sets ────────────────────────────────────────────────

_NS = "http://purl.obolibrary.org/obo/go.owl#"
SEED = 42

PATIENT_RELS = {
    f"{_NS}expressesGeneProduct",
    # expressedIn is the structural inverse — added dynamically at model-load time,
    # never stored in TSVs to avoid LP data leakage.
}

PPI_RELS = {
    f"{_NS}hasPhysicalInteractionWith",
    f"{_NS}hasFunctionalInteractionWith",
}

BIO_RELS = {
    # Canonical directions only.  Each inverse is added dynamically at model-load
    # time (r + num_canonical_relations) so LP evaluation is leakage-free.
    f"{_NS}annotatedWithGO",    # inverse goAnnotationOf added at load time
    f"{_NS}isAGO",              # inverse hasSubclassOfGO added at load time
    f"{_NS}partOfGO",           # inverse hasPartGO added at load time
    f"{_NS}regulatesGO",        # inverse regulatedByGO added at load time
    f"{_NS}memberOfPathway",    # inverse pathwayContainsGeneProduct added at load time
    f"{_NS}isAPathway",         # inverse hasSubpathway added at load time
}

ALL_RELS          = PATIENT_RELS | PPI_RELS | BIO_RELS
NOT_ENRICHED_RELS = PATIENT_RELS | PPI_RELS

WEIGHT_PROPS = {
    f"{_NS}hasExpressionValue",
    f"{_NS}hasScoreInteraction",
    f"{_NS}hasnscore",  f"{_NS}hasfscore",  f"{_NS}haspscore",
    f"{_NS}hasascore",  f"{_NS}hasescore",  f"{_NS}hasdscore",  f"{_NS}hastscore",
}

DISEASE_STATUS_PROP = f"{_NS}hasDiseaseStatus"

# Augmentation rules — only applied to training
AUG = {
    "symmetry": [
        f"{_NS}hasPhysicalInteractionWith",
        f"{_NS}hasFunctionalInteractionWith",
    ],
    # One compositional step of transitivity (avoids exponential blowup)
    "transitive": [
        f"{_NS}isAGO",
        f"{_NS}partOfGO",
        f"{_NS}hasPartGO",
        f"{_NS}isAPathway",
    ],
    # Relations used for co-containment: nodes sharing the same parent get connected
    "contain_relations": [
        f"{_NS}isAGO",
    ],
}

# ── OWL parsing ──────────────────────────────────────────────────────────────

_BAD_IRI = re.compile(r"^(.*)#\{.*\}(.+)$")


def _norm(s: str) -> str:
    m = _BAD_IRI.match(s)
    return f"{m.group(1)}#{m.group(2)}" if m else s


def parse_owl(owl_file: str):
    """
    Parse an OWL file produced by buildontology.py.

    Returns
    -------
    triples : pd.DataFrame  [head, relation, tail, weight]  (string URIs)
    attrs   : pd.DataFrame  [node_uri, attribute, value]
    """
    print(f"Parsing {owl_file} ...")
    g = Graph()
    g.parse(owl_file, format="xml")

    # ─ extract edge weights from OWL:Axiom annotations ─
    # Priority: hasScoreInteraction (combined_score) first, then any sub-score.
    # wp_refs is a set so iteration order is non-deterministic — iterating over
    # all props and overwriting would leave a random sub-score as the final
    # weight for STRING edges that carry 8 annotations (many sub-scores are 0).
    _PRIMARY_WEIGHT = URIRef(f"{_NS}hasScoreInteraction")
    _FALLBACK_WEIGHTS = {URIRef(p) for p in WEIGHT_PROPS if p != f"{_NS}hasScoreInteraction"}
    weight_map: dict = {}
    for ax in g.subjects(RDF.type, OWL.Axiom):
        s = g.value(ax, OWL.annotatedSource)
        p = g.value(ax, OWL.annotatedProperty)
        o = g.value(ax, OWL.annotatedTarget)
        if None in (s, p, o):
            continue
        key = (_norm(str(s)), _norm(str(p)), _norm(str(o)))
        # Try primary weight first
        for lit in g.objects(ax, _PRIMARY_WEIGHT):
            if isinstance(lit, Literal):
                try:
                    weight_map[key] = float(lit.toPython())
                    break
                except Exception:
                    pass
        # Only use fallback sub-scores if primary was not found
        if key not in weight_map:
            for wp in _FALLBACK_WEIGHTS:
                for lit in g.objects(ax, wp):
                    if isinstance(lit, Literal):
                        try:
                            weight_map[key] = float(lit.toPython())
                            break
                        except Exception:
                            pass
                if key in weight_map:
                    break

    # ─ object-property triples ─
    rows = []
    for s, p, o in g:
        if isinstance(o, Literal):
            continue
        ss, pp, oo = _norm(str(s)), _norm(str(p)), _norm(str(o))
        if pp not in ALL_RELS:
            continue
        rows.append((ss, pp, oo, weight_map.get((ss, pp, oo), 1.0)))

    triples = pd.DataFrame(rows, columns=["head", "relation", "tail", "weight"])
    triples = triples.drop_duplicates(subset=["head", "relation", "tail"])

    # ─ data-property attributes (node features) ─
    attr_rows = []
    for s, p, o in g:
        if not isinstance(o, Literal):
            continue
        val = str(o).replace("\t", " ").replace("\n", " ")
        attr_rows.append((_norm(str(s)), _norm(str(p)), val))

    attrs = pd.DataFrame(attr_rows, columns=["node_uri", "attribute", "value"])
    print(f"  {len(triples):,} triples | {len(attrs):,} attribute values")
    return triples, attrs


# ── Enrichment filter ────────────────────────────────────────────────────────

def filter_enrichment(triples: pd.DataFrame, enrichment: str) -> pd.DataFrame:
    keep = ALL_RELS if enrichment == "enriched" else NOT_ENRICHED_RELS
    return triples[triples["relation"].isin(keep)].copy()


# ── Label extraction ─────────────────────────────────────────────────────────

def extract_labels(attrs: pd.DataFrame) -> dict:
    """Return {patient_uri: label} for all PatientSample nodes."""
    mask = (attrs["attribute"] == DISEASE_STATUS_PROP) & attrs["node_uri"].str.contains("Sample_")
    return dict(zip(attrs.loc[mask, "node_uri"], attrs.loc[mask, "value"]))


# ── Node type helper ─────────────────────────────────────────────────────────

def node_type_of(uri: str) -> str:
    if "Sample_"  in uri:                 return "PatientSample"
    if "Protein_" in uri:                 return "Protein"
    if "/GO_" in uri or "#GO_" in uri:    return "GOTerm"
    if "Event_"   in uri:                 return "Pathway"
    return "Other"


# ── Augmentation (training only) ─────────────────────────────────────────────

def augment_training(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply structural augmentation rules to training triples ONLY.
    Returns a new DataFrame (original + inferred triples).

    Rules applied:
      - Symmetry:       add (t, r, h) for symmetric PPI relations
      - Transitivity:   one compositional step for isAGO, partOfGO, hasPartGO, isAPathway
      - Co-containment: siblings sharing the same isAGO parent get connected
    Note: inversion is intentionally NOT applied here — inverse edges are added
    dynamically at model-load time (models.py) so TSVs stay leakage-free for LP.
    """
    existing = set(zip(train_df["head"], train_df["relation"], train_df["tail"]))
    new_rows = []
    available = set(train_df["relation"].unique())

    by_rel: dict = defaultdict(list)
    for _, r in train_df.iterrows():
        by_rel[r["relation"]].append((r["head"], r["tail"], r["weight"]))

    def _add(h, rel, t, w=1.0):
        if (h, rel, t) not in existing:
            new_rows.append((h, rel, t, w))
            existing.add((h, rel, t))
            by_rel[rel].append((h, t, w))   # keep by_rel current for later steps

    # ─ Symmetry ─
    for rel in AUG["symmetry"]:
        for h, t, w in list(by_rel.get(rel, [])):
            _add(t, rel, h, w)

    # ─ Transitivity (one step) ─
    for rel in AUG["transitive"]:
        if rel not in available:
            continue
        fwd: dict = defaultdict(set)
        for h, t, _ in list(by_rel[rel]):
            fwd[h].add(t)
        for h in list(fwd):
            for mid in list(fwd[h]):
                for t in fwd.get(mid, set()):
                    _add(h, rel, t, 1.0)

    # ─ Co-containment: siblings sharing the same parent get connected ─
    # e.g. if A isAGO C and B isAGO C  →  add A isAGO B
    for rel in AUG["contain_relations"]:
        if rel not in available:
            continue
        target_to_heads: dict = defaultdict(list)
        for h, t, _ in list(by_rel[rel]):
            target_to_heads[t].append(h)
        for t, heads in target_to_heads.items():
            for h in heads:
                for h2 in heads:
                    if h2 != h:
                        _add(h, rel, h2, 1.0)

    n_new = len(new_rows)
    if n_new:
        aug_df = pd.DataFrame(new_rows, columns=["head", "relation", "tail", "weight"])
        result = pd.concat([train_df, aug_df], ignore_index=True)
        print(f"  Augmentation: +{n_new:,} triples → {len(result):,} training triples")
        return result

    print("  Augmentation: 0 new triples added")
    return train_df


# ── Patient-classification: pre-split OWL (recommended, leakage-free) ────────

def build_inference_fold(triples_train: pd.DataFrame, attrs: pd.DataFrame,
                         val_expr_file: str, test_expr_file: str,
                         val_labels_file: str, test_labels_file: str,
                         probe_to_protein_file: str) -> dict:
    """
    Build the fold data dict for patient-classification when the OWL was
    already built with training patients only (Step 1 of the pipeline).

    The training graph comes directly from the OWL (all its triples).
    Val/test patient nodes are new: their expression edges are created here
    using the probe→protein mapping saved by buildontology.py.
    Their disease-status labels are loaded from label files — never from the
    graph (hasDiseaseStatus is the target, not an input feature).

    Parameters
    ----------
    triples_train       All triples parsed from the training-only OWL.
    attrs               Node attributes from the OWL.
    val_expr_file       TSV: samples × probes (raw, all probes).
    test_expr_file      TSV: samples × probes.
    val_labels_file     TSV: sample_id  label
    test_labels_file    TSV: sample_id  label
    probe_to_protein_file  TSV: probe_id  protein_name  protein_uri
                           (saved by buildontology.py alongside the OWL)
    """
    # ─ probe → protein URI (only proteins that exist in the training OWL) ─
    ptp_df = pd.read_csv(probe_to_protein_file, sep="\t")
    probe_to_uri = dict(zip(ptp_df["probe_id"].astype(str),
                            ptp_df["protein_uri"].astype(str)))

    # ─ protein URIs present in the training graph (subset check) ─
    owl_proteins = (
        set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "head"]) |
        set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "tail"])
    )
    owl_proteins = {u for u in owl_proteins if "Protein_" in u}

    def _make_inference_edges(expr_file: str, sample_ids: list) -> pd.DataFrame:
        """Create expressesGeneProduct edges for a set of patients (canonical only).

        expressedIn (the structural inverse) is added dynamically at model-load
        time in models.py, so it never appears in TSVs and cannot leak into LP splits.
        """
        expr_df = pd.read_csv(expr_file, sep="\t", index_col=0)
        rows = []
        for sid in sample_ids:
            if sid not in expr_df.index:
                continue
            pat_uri = f"{_NS}Sample_{sid}"
            for probe, val in expr_df.loc[sid].items():
                probe_str = str(probe)
                if probe_str not in probe_to_uri:
                    continue
                prot_uri = probe_to_uri[probe_str]
                if prot_uri not in owl_proteins:
                    continue  # protein not in training graph — skip
                try:
                    w = float(val)
                except (ValueError, TypeError):
                    w = 1.0
                rows.append((pat_uri, f"{_NS}expressesGeneProduct", prot_uri, w))
                # expressedIn intentionally omitted — added dynamically at load time
        df = pd.DataFrame(rows, columns=["head", "relation", "tail", "weight"])
        return df.drop_duplicates(subset=["head", "relation", "tail"])

    def _load_labels(labels_file: str) -> dict:
        """Return {patient_uri: label} from a sample_id/label TSV."""
        df = pd.read_csv(labels_file, sep="\t")
        return {
            f"{_NS}Sample_{row['sample_id']}": str(row["label"])
            for _, row in df.iterrows()
        }

    val_labels  = _load_labels(val_labels_file)  if val_labels_file  else {}
    test_labels = _load_labels(test_labels_file) if test_labels_file else {}

    val_ids  = [uri.split("Sample_")[-1] for uri in val_labels]
    test_ids = [uri.split("Sample_")[-1] for uri in test_labels]

    val_edges  = _make_inference_edges(val_expr_file,  val_ids)  if val_expr_file  else pd.DataFrame(columns=["head", "relation", "tail", "weight"])
    test_edges = _make_inference_edges(test_expr_file, test_ids) if test_expr_file else pd.DataFrame(columns=["head", "relation", "tail", "weight"])

    # ─ training labels from OWL attributes ─
    all_train_labels = extract_labels(attrs)
    train_patient_uris = (
        set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "head"]) |
        set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "tail"])
    )
    train_labels = {
        u: all_train_labels[u]
        for u in train_patient_uris
        if "Sample_" in u and u in all_train_labels
    }

    print(f"  Inference fold: {len(train_labels)} train patients | "
          f"{len(val_labels)} val | {len(test_labels)} test")
    print(f"  Val edges: {len(val_edges):,} | Test edges: {len(test_edges):,}")

    return {
        "train":        triples_train,
        "val":          val_edges,
        "test":         test_edges,
        "train_labels": train_labels,
        "val_labels":   val_labels,
        "test_labels":  test_labels,
    }


# ── Generic inductive fold (node-type / link-prediction pre-split) ────────────

def build_inference_fold_generic(triples_train: pd.DataFrame, attrs: pd.DataFrame,
                                  val_nodes_file: str, test_nodes_file: str,
                                  val_labels_file: str, test_labels_file: str,
                                  probe_to_protein_file: str,
                                  val_expression_file: str,
                                  test_expression_file: str,
                                  val_edges_file: str = None,
                                  test_edges_file: str = None,
                                  val_bio_edges_file: str = None,
                                  test_bio_edges_file: str = None,
                                  train_labels_file: str = None) -> dict:
    """
    Generic inductive fold for node-type-classification and link-prediction
    when the OWL was built with training data only (Step 1 of the pipeline).

    Works for any held-out node type (patients, proteins, GO terms, pathways):
      - Patient nodes  : inference edges built from expression files
                         (same as build_inference_fold for patient-classification)
      - Biological nodes: inference edges loaded from pre-computed bio_edges files
                          (connections to training nodes, saved by create_splits.py)
      - Link-prediction : val/test edges loaded directly from edge split files

    Parameters
    ----------
    triples_train           All triples from the training-only OWL.
    attrs                   Node attributes from the OWL.
    val/test_nodes_file     txt files: one node URI per line.
    val/test_labels_file    TSV: id  label  (disease status or node type).
    probe_to_protein_file   TSV: probe_id  protein_name  protein_uri  (from buildontology.py).
    val/test_expression_file TSV: raw expression for val/test patient nodes.
    val/test_edges_file     TSV: head  relation  tail  weight  (link-prediction).
    val/test_bio_edges_file TSV: edges for held-out biological nodes (node-type-classification).
    """
    def _load_nodes(path):
        if not path:
            return []
        return [l.strip() for l in open(path) if l.strip()]

    def _load_labels(path):
        if not path:
            return {}
        df = pd.read_csv(path, sep="\t")
        result = {}
        for _, row in df.iterrows():
            raw_id = str(row["id"])
            # Reconstruct URI: patients have GEO accession IDs, others have full URIs
            if raw_id.startswith("http"):
                uri = raw_id
            else:
                uri = f"{_NS}Sample_{raw_id}"
            result[uri] = str(row["label"])
        return result

    def _load_edges(path):
        if not path:
            return pd.DataFrame(columns=["head", "relation", "tail", "weight"])
        return pd.read_csv(path, sep="\t")

    # ─ load split data ─
    val_nodes  = set(_load_nodes(val_nodes_file))
    test_nodes = set(_load_nodes(test_nodes_file))
    val_labels  = _load_labels(val_labels_file)
    test_labels = _load_labels(test_labels_file)

    # ─ probe → protein mapping ─
    probe_to_uri: dict = {}
    if probe_to_protein_file:
        ptp = pd.read_csv(probe_to_protein_file, sep="\t")
        probe_to_uri = dict(zip(ptp["probe_id"].astype(str),
                                ptp["protein_uri"].astype(str)))

    # Proteins present in the training OWL
    owl_proteins = (
        set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "head"]) |
        set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "tail"])
    )
    owl_proteins = {u for u in owl_proteins if "Protein_" in u}

    def _patient_inference_edges(expr_file, patient_uris):
        """Expression-based edges for held-out patient nodes."""
        if not expr_file or not patient_uris:
            return pd.DataFrame(columns=["head", "relation", "tail", "weight"])
        expr_df = pd.read_csv(expr_file, sep="\t", index_col=0)
        rows = []
        for pat_uri in patient_uris:
            sid = pat_uri.split("Sample_")[-1]
            if sid not in expr_df.index:
                continue
            for probe, val in expr_df.loc[sid].items():
                pstr = str(probe)
                if pstr not in probe_to_uri:
                    continue
                prot_uri = probe_to_uri[pstr]
                if prot_uri not in owl_proteins:
                    continue
                try:
                    w = float(val)
                except (ValueError, TypeError):
                    w = 1.0
                if not np.isfinite(w):
                    continue  # skip NaN / Inf expression values
                rows.append((pat_uri, f"{_NS}expressesGeneProduct", prot_uri, w))
                # expressedIn intentionally omitted — added dynamically at model-load time
        df = pd.DataFrame(rows, columns=["head", "relation", "tail", "weight"])
        return df.drop_duplicates(subset=["head", "relation", "tail"])

    # ─ build val/test edge sets ─
    if val_edges_file or test_edges_file:
        # link-prediction: use pre-computed edge splits directly
        val_edges  = _load_edges(val_edges_file)
        test_edges = _load_edges(test_edges_file)
    else:
        # node-type / patient-classification: build inference edges per node type
        val_patient_uris  = {u for u in val_nodes  if "Sample_" in u}
        test_patient_uris = {u for u in test_nodes if "Sample_" in u}

        val_pat_edges  = _patient_inference_edges(val_expression_file,  val_patient_uris)
        test_pat_edges = _patient_inference_edges(test_expression_file, test_patient_uris)

        val_bio_edges  = _load_edges(val_bio_edges_file)
        test_bio_edges = _load_edges(test_bio_edges_file)

        val_edges  = pd.concat([val_pat_edges,  val_bio_edges],  ignore_index=True)
        test_edges = pd.concat([test_pat_edges, test_bio_edges], ignore_index=True)
        val_edges  = val_edges.drop_duplicates(subset=["head", "relation", "tail"])
        test_edges = test_edges.drop_duplicates(subset=["head", "relation", "tail"])

    # ─ training labels ─
    if train_labels_file:
        train_labels = _load_labels(train_labels_file)
    else:
        all_train_labels = extract_labels(attrs)
        train_patient_uris = (
            set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "head"]) |
            set(triples_train.loc[triples_train["relation"].isin(PATIENT_RELS), "tail"])
        )
        train_labels = {
            u: all_train_labels[u]
            for u in train_patient_uris
            if "Sample_" in u and u in all_train_labels
        }

    print(f"  Inference fold: {len(train_labels)} train-patient labels | "
          f"val nodes={len(val_nodes)} | test nodes={len(test_nodes)}")
    print(f"  Val edges: {len(val_edges):,} | Test edges: {len(test_edges):,}")

    return {
        "train":        triples_train,
        "val":          val_edges,
        "test":         test_edges,
        "train_labels": train_labels,
        "val_labels":   val_labels,
        "test_labels":  test_labels,
    }


# ── Split helpers ─────────────────────────────────────────────────────────────

def _node_fold_list(uris, labels, cv, n_folds, val_ratio, test_ratio):
    """
    Returns list of (train_set, val_set, test_set) URI sets.
    Stratified by label.
    """
    if not cv:
        tv, test, tv_labels, _ = train_test_split(
            uris, labels, test_size=test_ratio, stratify=labels, random_state=SEED
        )
        tr, val = train_test_split(
            tv, test_size=val_ratio / (1.0 - test_ratio),
            stratify=tv_labels, random_state=SEED
        )
        return [(set(tr), set(val), set(test))]

    if n_folds < 2:
        raise ValueError("--n-folds must be >= 2 when --cross-validation is set")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    folds = []
    for tv_idx, test_idx in skf.split(uris, labels):
        test_set  = {uris[i] for i in test_idx}
        pool      = [uris[i] for i in tv_idx]
        pool_lbl  = [labels[i] for i in tv_idx]
        tr, val   = train_test_split(pool, test_size=val_ratio,
                                     stratify=pool_lbl, random_state=SEED)
        folds.append((set(tr), set(val), test_set))
    return folds


# ── Task: patient-classification ─────────────────────────────────────────────

def split_patient_classification(triples, labels, cv, n_folds, val_ratio, test_ratio):
    """
    Inductive split at patient-node level.

    Training graph  : all biological edges + train-patient edges
    Val/test output : only their expressesGeneProduct edges
                      (used for inductive R-GCN inference, not in loss)
    Unlabeled patients (label NA / empty) are always in the training graph
    but excluded from any evaluation split.
    """
    labeled   = {u: l for u, l in labels.items() if l not in ("", None, "NA", "-1")}
    unlabeled = {u for u, l in labels.items()     if l     in ("", None, "NA", "-1")}

    if not labeled:
        raise ValueError("No labeled patient nodes found. Check hasDiseaseStatus values.")

    uris   = list(labeled.keys())
    lvals  = [labeled[u] for u in uris]

    # Class distribution report
    from collections import Counter
    print(f"  Label distribution: {dict(Counter(lvals))}")

    fold_list = _node_fold_list(uris, lvals, cv, n_folds, val_ratio, test_ratio)

    patient_mask  = triples["relation"].isin(PATIENT_RELS)
    patient_edges = triples[patient_mask]
    bio_edges     = triples[~patient_mask]

    folds = []
    for train_set, val_set, test_set in fold_list:
        all_train = train_set | unlabeled

        # Training: all biological edges + train-patient edges
        tr_mask    = patient_edges["head"].isin(all_train) | patient_edges["tail"].isin(all_train)
        train_triples = pd.concat([bio_edges, patient_edges[tr_mask]], ignore_index=True)

        # Val / test: only inference edges (no labels in graph)
        val_mask   = patient_edges["head"].isin(val_set)  | patient_edges["tail"].isin(val_set)
        test_mask  = patient_edges["head"].isin(test_set) | patient_edges["tail"].isin(test_set)

        folds.append({
            "train":        train_triples,
            "val":          patient_edges[val_mask].copy(),
            "test":         patient_edges[test_mask].copy(),
            "train_labels": {u: labeled[u] for u in train_set},
            "val_labels":   {u: labeled[u] for u in val_set},
            "test_labels":  {u: labeled[u] for u in test_set},
        })
    return folds


# ── Edge split helper ─────────────────────────────────────────────────────────

def _safe_relation_split(df: pd.DataFrame, val_ratio: float, test_ratio: float,
                          seed: int):
    """
    Split edges stratified by relation type with a hard guarantee:
    EVERY relation type has ≥1 example in the training set.

    Small-group rules (applied before ratio arithmetic):
      n = 1  →  all to train, val/test empty
      n = 2  →  1 train, 1 test, val empty
      n = 3  →  1 train, 1 val, 1 test
      n ≥ 4  →  proportional; reduce val first, then test until train ≥ 1

    This is rigorous: a model cannot learn a relation it has never seen.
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
            # Reduce val first, then test, to guarantee ≥1 in train
            while n - nt - nv < 1 and nv > 0:
                nv -= 1
            while n - nt - nv < 1 and nt > 0:
                nt -= 1
            n_tr = n - nt - nv
            tst_p.append(g.iloc[-nt:]           if nt > 0 else pd.DataFrame(columns=cols))
            val_p.append(g.iloc[-(nt+nv):-nt]   if nv > 0 else pd.DataFrame(columns=cols))
            tr_p.append(g.iloc[:n_tr])

    def _cat(parts):
        parts = [p for p in parts if not p.empty]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)

    return _cat(tr_p), _cat(val_p), _cat(tst_p)


# ── Task: link-prediction ────────────────────────────────────────────────────

def split_link_prediction(triples, cv, n_folds, val_ratio, test_ratio):
    """
    Transductive edge-level split, stratified by relation type.
    Val/test edges are filtered to only include endpoints seen in training.
    Guarantees ≥1 training example per relation type (see _safe_relation_split).
    """
    def _filter_seen(df, train_nodes):
        return df[df["head"].isin(train_nodes) & df["tail"].isin(train_nodes)].copy()

    _empty = {"train_labels": {}, "val_labels": {}, "test_labels": {}}

    if not cv:
        train, val, test = _safe_relation_split(triples, val_ratio, test_ratio, SEED)
        tr_nodes = set(train["head"]) | set(train["tail"])
        return [{**_empty,
                 "train": train,
                 "val":   _filter_seen(val,  tr_nodes),
                 "test":  _filter_seen(test, tr_nodes)}]

    # K-fold: for each relation separately assign examples to folds so that
    # EVERY fold's training set sees at least one example of every relation.
    # Relations with n < n_folds are kept entirely in training for all folds.
    always_train: list = []          # edges that must be in every fold's train
    splittable:   dict = defaultdict(list)   # fold_k → list of DataFrames

    for _, grp in triples.groupby("relation"):
        g = grp.sample(frac=1, random_state=SEED).reset_index(drop=True)
        n = len(g)
        if n < n_folds:
            # Too few to put ≥1 in each fold's train after holding out a test fold
            # → keep all examples in training for every fold
            always_train.append(g)
        else:
            for k, chunk in enumerate(np.array_split(g, n_folds)):
                splittable[k].append(chunk)

    always_df = (pd.concat(always_train, ignore_index=True)
                 if always_train else pd.DataFrame(columns=list(triples.columns)))

    folds = []
    for k in range(n_folds):
        test = (pd.concat(splittable[k], ignore_index=True)
                if splittable[k] else pd.DataFrame(columns=list(triples.columns)))
        tv   = pd.concat(
            [c for fk, cs in splittable.items() if fk != k for c in cs],
            ignore_index=True
        )
        # always_train edges are added to every fold's training pool
        tv = pd.concat([tv, always_df], ignore_index=True)

        # Val split within training pool (per-relation, same guarantee)
        train, val, _ = _safe_relation_split(
            tv.sample(frac=1, random_state=SEED + k).reset_index(drop=True),
            val_ratio, 0.0, SEED + k  # test_ratio=0 here: test is already set
        )
        tr_nodes = set(train["head"]) | set(train["tail"])
        folds.append({**_empty,
                      "train": train,
                      "val":   _filter_seen(val,  tr_nodes),
                      "test":  _filter_seen(test, tr_nodes)})
    return folds


# ── Task: node-type-classification ───────────────────────────────────────────

def split_node_type_classification(triples, cv, n_folds, val_ratio, test_ratio):
    """
    Transductive. All edges always visible.
    Label = ontological node type (PatientSample / Protein / GOTerm / Pathway).
    Only the label masks change per fold.
    """
    all_nodes = list(set(triples["head"]) | set(triples["tail"]))
    type_labels = [node_type_of(u) for u in all_nodes]

    fold_list = _node_fold_list(all_nodes, type_labels, cv, n_folds, val_ratio, test_ratio)
    label_map = dict(zip(all_nodes, type_labels))

    folds = []
    for train_set, val_set, test_set in fold_list:
        folds.append({
            "train":        triples.copy(),
            "val":          triples.copy(),
            "test":         triples.copy(),
            "train_labels": {u: label_map[u] for u in train_set},
            "val_labels":   {u: label_map[u] for u in val_set},
            "test_labels":  {u: label_map[u] for u in test_set},
        })
    return folds


# ── ID assignment ─────────────────────────────────────────────────────────────

def build_id_maps(*dfs):
    """
    Build entity → integer and relation → integer maps.
    Training entities are numbered first; val/test entities appended.
    """
    ent2id: dict = {}
    rel2id: dict = {}

    def _e(u):
        if u not in ent2id:
            ent2id[u] = len(ent2id)
        return ent2id[u]

    def _r(r):
        if r not in rel2id:
            rel2id[r] = len(rel2id)
        return rel2id[r]

    for df in dfs:
        for _, row in df.iterrows():
            _e(row["head"]); _e(row["tail"]); _r(row["relation"])

    return ent2id, rel2id


def _apply_ids(df, ent2id, rel2id):
    out = df.copy()
    out["head"]     = out["head"].map(ent2id)
    out["tail"]     = out["tail"].map(ent2id)
    out["relation"] = out["relation"].map(rel2id)
    return out[["head", "relation", "tail", "weight"]]


# ── Saving ────────────────────────────────────────────────────────────────────

def save_fold(fold_dir, fold_data, attrs_df, ent2id, rel2id,
              enrichment, task, fold_k):
    """Save all artefacts for one fold."""
    d = Path(fold_dir)
    (d / "graph").mkdir(parents=True, exist_ok=True)
    (d / "labels").mkdir(exist_ok=True)
    (d / "attributes").mkdir(exist_ok=True)

    # ─ triples ─
    for name in ("train", "val", "test"):
        _apply_ids(fold_data[name], ent2id, rel2id).to_csv(
            d / "graph" / f"{name}.tsv", sep="\t", header=False, index=False
        )

    # ─ entity and relation maps ─
    pd.DataFrame(
        sorted(ent2id.items(), key=lambda x: x[1]), columns=["uri", "id"]
    ).to_csv(d / "graph" / "entities.tsv", sep="\t", index=False)

    pd.DataFrame(
        [{"uri": k, "id": v, "symmetric": int(k in PPI_RELS)}
         for k, v in sorted(rel2id.items(), key=lambda x: x[1])]
    ).to_csv(d / "graph" / "relations.tsv", sep="\t", index=False)

    # ─ labels (hasDiseaseStatus kept here, never in node_attributes) ─
    for name in ("train", "val", "test"):
        lmap = fold_data[f"{name}_labels"]
        rows = [(ent2id.get(uri, -1), uri, lbl) for uri, lbl in lmap.items()]
        pd.DataFrame(rows, columns=["node_id", "node_uri", "label"]).to_csv(
            d / "labels" / f"{name}_labels.tsv", sep="\t", index=False
        )

    # ─ node attributes (hasDiseaseStatus excluded — lives in labels/) ─
    fold_nodes = set(ent2id.keys())
    attr_filtered = attrs_df[
        attrs_df["node_uri"].isin(fold_nodes) &
        (attrs_df["attribute"] != DISEASE_STATUS_PROP)
    ].copy()
    attr_filtered["node_id"] = attr_filtered["node_uri"].map(ent2id)
    attr_filtered[["node_id", "node_uri", "attribute", "value"]].to_csv(
        d / "attributes" / "node_attributes.tsv", sep="\t", index=False
    )

    # ─ node type distribution (across all entities in this fold) ─
    node_type_counts: dict = {}
    for uri in ent2id:
        t = node_type_of(uri)
        node_type_counts[t] = node_type_counts.get(t, 0) + 1

    # ─ relation type stats per split ─
    def _rel_counts(df):
        short = {uri: uri.split("#")[-1] for uri in rel2id}
        counts = df["relation"].value_counts().to_dict()
        return {short.get(r, r): int(c) for r, c in counts.items()}

    relation_stats = {
        split: _rel_counts(fold_data[split])
        for split in ("train", "val", "test")
    }

    # ─ manifest ─
    manifest = {
        "task":              task,
        "enrichment":        enrichment,
        "fold":              fold_k,
        "n_train_triples":   len(fold_data["train"]),
        "n_val_triples":     len(fold_data["val"]),
        "n_test_triples":    len(fold_data["test"]),
        "n_entities":        len(ent2id),
        "n_relations":       len(rel2id),
        "n_train_labels":    len(fold_data["train_labels"]),
        "n_val_labels":      len(fold_data["val_labels"]),
        "n_test_labels":     len(fold_data["test_labels"]),
        "node_type_counts":  node_type_counts,
        "relation_stats":    relation_stats,
        "label_distribution": {
            split: dict(pd.Series(list(fold_data[f"{split}_labels"].values())).value_counts())
            for split in ("train", "val", "test")
            if fold_data[f"{split}_labels"]
        },
    }
    with open(d / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2, cls=_NumpyEncoder)

    print(f"  fold {fold_k}: {manifest['n_train_triples']:,} train | "
          f"{manifest['n_val_triples']:,} val | "
          f"{manifest['n_test_triples']:,} test | "
          f"{manifest['n_entities']:,} entities "
          f"({', '.join(f'{t}:{c}' for t, c in sorted(node_type_counts.items()))}) → {d}")

    return manifest


# ── Aggregate summary ────────────────────────────────────────────────────────

def save_summary(base_out: Path, manifests: list, args):
    """
    Save summary.json at the enrichment level aggregating all fold manifests.

    Includes:
      - per-fold stats
      - mean ± std across folds for numeric metrics
      - class distribution per fold and overall (imbalance check)
    """
    numeric_keys = [
        "n_train_triples", "n_val_triples", "n_test_triples",
        "n_entities", "n_relations",
        "n_train_labels", "n_val_labels", "n_test_labels",
    ]

    agg = {}
    for k in numeric_keys:
        vals = [m[k] for m in manifests if k in m]
        if vals:
            agg[k] = {
                "mean":  round(float(np.mean(vals)), 1),
                "std":   round(float(np.std(vals)),  1),
                "min":   int(np.min(vals)),
                "max":   int(np.max(vals)),
                "folds": vals,
            }

    # Collect label distributions across folds
    label_stats: dict = {}
    for m in manifests:
        for split, dist in m.get("label_distribution", {}).items():
            if split not in label_stats:
                label_stats[split] = {}
            for cls, cnt in dist.items():
                label_stats[split].setdefault(cls, []).append(cnt)

    label_summary: dict = {}
    for split, cls_dict in label_stats.items():
        label_summary[split] = {
            cls: {
                "mean": round(float(np.mean(counts)), 1),
                "std":  round(float(np.std(counts)),  1),
                "folds": counts,
            }
            for cls, counts in cls_dict.items()
        }

    # Aggregate node type counts across folds
    node_type_agg: dict = {}
    for m in manifests:
        for t, c in m.get("node_type_counts", {}).items():
            node_type_agg.setdefault(t, []).append(c)
    node_type_summary = {
        t: {"mean": round(float(np.mean(vals)), 1), "std": round(float(np.std(vals)), 1)}
        for t, vals in node_type_agg.items()
    }

    # Aggregate relation stats across folds (train split)
    rel_agg: dict = {}
    for m in manifests:
        for rel, cnt in m.get("relation_stats", {}).get("train", {}).items():
            rel_agg.setdefault(rel, []).append(cnt)
    relation_summary = {
        rel: {"mean": round(float(np.mean(vals)), 1), "std": round(float(np.std(vals)), 1)}
        for rel, vals in sorted(rel_agg.items())
    }

    summary = {
        "task":              args.task,
        "enrichment":        manifests[0]["enrichment"] if manifests else "",
        "cross_validation":  args.cross_validation,
        "n_folds":           len(manifests),
        "augment":           args.augment,
        "val_ratio":         args.val_ratio,
        "test_ratio":        args.test_ratio,
        "owl_file":          args.owl,
        "aggregate_metrics": agg,
        "node_type_distribution": node_type_summary,
        "relation_counts_train":  relation_summary,
        "label_distribution_across_folds": label_summary,
        "per_fold": manifests,
    }

    out_path = base_out / "summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2, cls=_NumpyEncoder)

    print(f"\n  Summary saved → {out_path}")

    # Print compact table to stdout
    print(f"\n  {'Metric':<22} {'Mean':>10}  {'Std':>8}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*60}")
    for k, v in agg.items():
        print(f"  {k:<22} {v['mean']:>10.1f}  {v['std']:>8.1f}  "
              f"{v['min']:>8,}  {v['max']:>8,}")

    if node_type_summary:
        print(f"\n  Node types (mean across folds):")
        for t, v in sorted(node_type_summary.items()):
            print(f"    {t:<20} {v['mean']:>8.0f}  ±{v['std']:.1f}")

    if relation_summary:
        print(f"\n  Training triples per relation (mean across folds):")
        for rel, v in sorted(relation_summary.items(), key=lambda x: -x[1]["mean"]):
            print(f"    {rel:<35} {v['mean']:>10.0f}  ±{v['std']:.1f}")

    if label_summary:
        print(f"\n  Label distribution (mean count across folds):")
        for split, cls_dict in label_summary.items():
            row = "  | ".join(f"{cls}: {v['mean']:.0f}±{v['std']:.1f}"
                               for cls, v in sorted(cls_dict.items()))
            print(f"    {split:8s}: {row}")


# ── All-patient attribute merge ───────────────────────────────────────────────

def _merge_all_node_attrs(attrs: pd.DataFrame, all_node_attrs_path: str) -> pd.DataFrame:
    """
    Merge all-node attribute rows (from buildontology.py) into attrs.

    Ensures val/test nodes of any type get their feature rows in
    node_attributes.tsv even when the OWL was built from training nodes only.
    Covers patients (hasAge/hasGender), proteins (hasUniprotID), and
    pathways (hasName). GO terms have no literal attributes in the OWL.
    Rows already present in attrs (by node_uri + attribute) are not duplicated.
    hasDiseaseStatus is excluded — it lives in labels/, not attributes/.
    """
    extra = pd.read_csv(all_node_attrs_path, sep="\t")
    extra = extra[extra["attribute"] != DISEASE_STATUS_PROP].copy()
    if extra.empty:
        return attrs
    # Drop rows already covered in attrs
    existing = set(zip(attrs["node_uri"], attrs["attribute"]))
    mask = ~extra.apply(
        lambda r: (r["node_uri"], r["attribute"]) in existing, axis=1
    )
    new_rows = extra[mask]
    if new_rows.empty:
        return attrs
    merged = pd.concat([attrs, new_rows], ignore_index=True)
    print(f"  Merged {len(new_rows)} extra node attribute rows "
          f"from {all_node_attrs_path}")
    return merged


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(args, enrichment: str):
    print(f"\n{'='*60}")
    print(f"Task: {args.task} | Enrichment: {enrichment}")

    # ─ pre-split OWL mode: activated for any task when --val-nodes is provided ─
    # This is the leakage-free pipeline:
    #   create_splits.py → buildontology.py (training only) → prepare_graph.py
    if args.val_nodes:
        print("  Mode: pre-split OWL  "
              "(create_splits → buildontology --train-nodes → prepare_graph)")
        print(f"{'='*60}")

        triples, attrs = parse_owl(args.owl)
        triples = filter_enrichment(triples, enrichment)
        print(f"  {len(triples):,} triples after enrichment filter")

        if getattr(args, "all_node_attrs", None):
            attrs = _merge_all_node_attrs(attrs, args.all_node_attrs)

        fold_data = build_inference_fold_generic(
            triples, attrs,
            val_nodes_file=args.val_nodes,
            test_nodes_file=args.test_nodes,
            val_labels_file=args.val_labels,
            test_labels_file=args.test_labels,
            probe_to_protein_file=args.probe_to_protein,
            val_expression_file=args.val_expression,
            test_expression_file=args.test_expression,
            val_edges_file=getattr(args, "val_edges", None),
            test_edges_file=getattr(args, "test_edges", None),
            val_bio_edges_file=getattr(args, "val_bio_edges", None),
            train_labels_file=getattr(args, "train_labels", None),
            test_bio_edges_file=getattr(args, "test_bio_edges", None),
        )

        fold_name = f"fold_{args.fold_id}" if args.fold_id is not None else "single"
        fold_k    = int(args.fold_id) if args.fold_id is not None else 0
        enr_tag   = enrichment + ("+aug" if args.augment else "")
        base_out  = Path(args.output) / args.task / enr_tag
        fold_dir  = base_out / fold_name

        if args.augment:
            fold_data["train"] = augment_training(fold_data["train"])

        ent2id, rel2id = build_id_maps(
            fold_data["train"], fold_data["val"], fold_data["test"]
        )
        manifest = save_fold(fold_dir, fold_data, attrs, ent2id, rel2id,
                             enrichment, args.task, fold_k)
        save_summary(base_out, [manifest], args)
        return [manifest]

    # ─ transductive tasks or legacy patient-classification (internal CV) ─
    print(f"  CV: {args.cross_validation}"
          + (f" ({args.n_folds} folds)" if args.cross_validation else ""))
    print(f"{'='*60}")

    triples, attrs = parse_owl(args.owl)
    triples = filter_enrichment(triples, enrichment)
    print(f"  {len(triples):,} triples after enrichment filter")

    if getattr(args, "all_node_attrs", None):
        attrs = _merge_all_node_attrs(attrs, args.all_node_attrs)

    if args.task == "patient-classification":
        # Legacy mode: split patient nodes directly from the OWL.
        # Note: variance filtering may include val/test patient expression —
        # use create_splits.py + --train-ids/--train-nodes to avoid leakage.
        labels = extract_labels(attrs)
        print(f"  {len(labels):,} patient nodes with hasDiseaseStatus")
        folds = split_patient_classification(
            triples, labels,
            cv=args.cross_validation, n_folds=args.n_folds,
            val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        )
    elif args.task == "link-prediction":
        folds = split_link_prediction(
            triples,
            cv=args.cross_validation, n_folds=args.n_folds,
            val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        )
    else:  # node-type-classification
        folds = split_node_type_classification(
            triples,
            cv=args.cross_validation, n_folds=args.n_folds,
            val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        )

    enr_tag  = enrichment + ("+aug" if args.augment else "")
    base_out = Path(args.output) / args.task / enr_tag

    all_manifests = []
    for fold_k, fold_data in enumerate(folds):
        fold_name = f"fold_{fold_k}" if args.cross_validation else "single"
        fold_dir  = base_out / fold_name

        if args.augment:
            fold_data["train"] = augment_training(fold_data["train"])

        ent2id, rel2id = build_id_maps(
            fold_data["train"], fold_data["val"], fold_data["test"]
        )
        manifest = save_fold(fold_dir, fold_data, attrs, ent2id, rel2id,
                             enrichment, args.task, fold_k)
        all_manifests.append(manifest)

    save_summary(base_out, all_manifests, args)
    return all_manifests


# ── Cross-enrichment comparison ──────────────────────────────────────────────

def save_comparison(task_dir: Path, summaries: dict, args):
    """
    Save comparison.json at the task level comparing the two graph versions.

    summaries: {version_tag: [manifests], ...}  (exactly 2 keys)
    version_tag examples: "enriched", "not-enriched", "enriched+aug", "not-enriched+aug"

    Reports per metric and per fold:
      - absolute values for each version
      - delta (version_a - version_b)
      - ratio (version_a / version_b)
    """
    numeric_keys = [
        "n_train_triples", "n_val_triples", "n_test_triples",
        "n_entities", "n_relations",
    ]

    def _agg(manifests, key):
        vals = [m[key] for m in manifests if key in m]
        return {"mean": round(float(np.mean(vals)), 1), "folds": vals} if vals else {}

    def _type_mean(manifests):
        agg: dict = {}
        for m in manifests:
            for t, c in m.get("node_type_counts", {}).items():
                agg.setdefault(t, []).append(c)
        return {t: round(float(np.mean(v)), 1) for t, v in agg.items()}

    def _rel_mean(manifests):
        agg: dict = {}
        for m in manifests:
            for rel, c in m.get("relation_stats", {}).get("train", {}).items():
                agg.setdefault(rel, []).append(c)
        return {rel: round(float(np.mean(v)), 1) for rel, v in agg.items()}

    # Determine the two version keys dynamically
    version_keys = list(summaries.keys())
    tag_a, tag_b = version_keys[0], version_keys[1]

    a_types  = _type_mean(summaries[tag_a])
    b_types  = _type_mean(summaries[tag_b])
    a_rels   = _rel_mean(summaries[tag_a])
    b_rels   = _rel_mean(summaries[tag_b])

    all_types = sorted(set(a_types) | set(b_types))
    all_rels  = sorted(set(a_rels)  | set(b_rels))

    node_type_comparison = {
        t: {
            tag_a:   a_types.get(t, 0),
            tag_b:   b_types.get(t, 0),
            "delta": round(a_types.get(t, 0) - b_types.get(t, 0), 1),
        }
        for t in all_types
    }
    relation_comparison = {
        rel: {
            tag_a:   a_rels.get(rel, 0),
            tag_b:   b_rels.get(rel, 0),
            "delta": round(a_rels.get(rel, 0) - b_rels.get(rel, 0), 1),
        }
        for rel in all_rels
    }

    comparison = {
        "task":                  args.task,
        "owl_file":              args.owl,
        "cross_validation":      args.cross_validation,
        "n_folds":               max(len(v) for v in summaries.values()),
        "augment":               args.augment,
        "versions":              [tag_a, tag_b],
        "metrics":               {},
        "node_type_comparison":  node_type_comparison,
        "relation_comparison":   relation_comparison,
    }

    for key in numeric_keys:
        agg_a = _agg(summaries[tag_a], key)
        agg_b = _agg(summaries[tag_b], key)
        if not agg_a or not agg_b:
            continue
        delta = round(agg_a["mean"] - agg_b["mean"], 1)
        ratio = round(agg_a["mean"] / agg_b["mean"], 3) if agg_b["mean"] else None
        comparison["metrics"][key] = {
            tag_a:   agg_a,
            tag_b:   agg_b,
            "delta": delta,
            "ratio": ratio,
        }

    out_path = task_dir / f"comparison_{tag_a}_vs_{tag_b}.json"
    with open(out_path, "w") as f:
        json.dump(comparison, f, indent=2, cls=_NumpyEncoder)

    # ─ print tables ─
    col_w = 14
    print(f"\n{'='*70}")
    print(f"  {tag_a.upper()} vs {tag_b.upper()}")
    print(f"{'='*70}")

    print(f"\n  {'Metric':<24} {tag_a:>{col_w}}  {tag_b:>{col_w}}  {'Delta':>10}  {'Ratio':>8}")
    print(f"  {'-'*72}")
    for key, vals in comparison["metrics"].items():
        ratio_str = f"{vals['ratio']:>7.2f}x" if vals['ratio'] is not None else "     N/A"
        print(f"  {key:<24} {vals[tag_a]['mean']:>{col_w}.1f}  "
              f"{vals[tag_b]['mean']:>{col_w}.1f}  "
              f"{vals['delta']:>+10.1f}  "
              f"{ratio_str}")

    print(f"\n  Node types (mean per fold):")
    print(f"  {'Type':<22} {tag_a:>{col_w}}  {tag_b:>{col_w}}  {'Delta':>10}")
    print(f"  {'-'*62}")
    for t, vals in node_type_comparison.items():
        print(f"  {t:<22} {vals[tag_a]:>{col_w}.0f}  "
              f"{vals[tag_b]:>{col_w}.0f}  {vals['delta']:>+10.0f}")

    print(f"\n  Training triples per relation (mean per fold):")
    print(f"  {'Relation':<35} {tag_a:>{col_w}}  {tag_b:>{col_w}}  {'Delta':>10}")
    print(f"  {'-'*75}")
    for rel, vals in sorted(relation_comparison.items(),
                             key=lambda x: -x[1][tag_a]):
        print(f"  {rel:<35} {vals[tag_a]:>{col_w}.0f}  "
              f"{vals[tag_b]:>{col_w}.0f}  {vals['delta']:>+10.0f}")

    print(f"\n  Comparison saved → {out_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(
        description="Data-leakage-free graph preparation for R-GCN",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--owl", required=True,
                   help="Path to the .owl file produced by buildontology.py")
    p.add_argument("--task", required=True,
                   choices=["patient-classification",
                            "link-prediction",
                            "node-type-classification"],
                   help="Classification task")
    p.add_argument("--enrichment", default="enriched",
                   choices=["enriched", "not-enriched", "both"],
                   help="Graph enrichment level (default: enriched)")

    # ── Pre-split OWL mode (leakage-free, all tasks) ─────────────────────────
    # Activated when --val-nodes is provided.
    # The split files are produced by create_splits.py and the OWL was built
    # by buildontology.py with --train-ids / --train-nodes.
    p.add_argument("--val-nodes", default=None,
                   help="txt: val node URIs from create_splits.py. "
                        "Activates the pre-split OWL pipeline for any task.")
    p.add_argument("--test-nodes", default=None,
                   help="txt: test node URIs from create_splits.py.")
    p.add_argument("--train-labels", default=None,
                   help="TSV (id, label) with training labels — overrides OWL-derived labels")
    p.add_argument("--val-labels", default=None,
                   help="TSV (id / label) for val nodes (create_splits.py).")
    p.add_argument("--test-labels", default=None,
                   help="TSV (id / label) for test nodes.")
    # Patient-node inference edges (needed for any task that holds out patients)
    p.add_argument("--probe-to-protein", default=None,
                   help="TSV (probe_id / protein_name / protein_uri) saved by "
                        "buildontology.py alongside the training OWL. "
                        "Required when val/test nodes include patient nodes.")
    p.add_argument("--val-expression", default=None,
                   help="TSV of raw expression for val patient nodes.")
    p.add_argument("--test-expression", default=None,
                   help="TSV of raw expression for test patient nodes.")
    # Biological-node inference edges (node-type-classification)
    p.add_argument("--val-bio-edges", default=None,
                   help="TSV of inference edges for val biological nodes "
                        "(proteins/GO/pathways); produced by create_splits.py.")
    p.add_argument("--test-bio-edges", default=None,
                   help="TSV of inference edges for test biological nodes.")
    # Edge splits (link-prediction)
    p.add_argument("--val-edges", default=None,
                   help="TSV of val edges from create_splits.py "
                        "(link-prediction only).")
    p.add_argument("--test-edges", default=None,
                   help="TSV of test edges from create_splits.py.")
    p.add_argument("--fold-id", default=None,
                   help="Fold identifier (e.g. 0, 1, 2…) for output directory naming. "
                        "Must match the --fold-id used in buildontology.py.")

    # ── Internal CV (link-prediction / node-type-classification) ─────────────
    p.add_argument("--cross-validation", action="store_true",
                   help="Use k-fold CV instead of a single train/val/test split. "
                        "Not needed for patient-classification (folds are upstream).")
    p.add_argument("--n-folds", type=int, default=5,
                   help="Number of CV folds (default: 5); only with --cross-validation")
    p.add_argument("--val-ratio", type=float, default=0.15,
                   help="Validation fraction within the training pool (default: 0.15)")
    p.add_argument("--test-ratio", type=float, default=0.15,
                   help="Test fraction in single-split mode (default: 0.15); "
                        "ignored in CV mode")
    p.add_argument("--augment", action="store_true",
                   help="Apply structural augmentation to training triples only "
                        "(symmetry, inversion, transitivity)")
    p.add_argument("--all-node-attrs", default=None,
                   help="TSV (node_uri / attribute / value) saved by buildontology.py "
                        "containing attributes for ALL nodes (patients, proteins, pathways) "
                        "before any train/val/test filtering. When provided, missing "
                        "val/test node feature rows are merged into node_attributes.tsv "
                        "enabling full inductive learning for all node types.")
    p.add_argument("--output", default="output",
                   help="Base output directory (default: output)")

    args = p.parse_args()

    if args.cross_validation and args.n_folds < 2:
        p.error("--n-folds must be >= 2 when --cross-validation is set")

    if args.val_nodes:
        missing = [
            f"--{a}" for a, v in [
                ("test-nodes",  args.test_nodes),
                ("val-labels",  args.val_labels),
                ("test-labels", args.test_labels),
            ] if v is None
        ]
        if missing:
            p.error(f"--val-nodes requires {', '.join(missing)}")

    enrichments = (["enriched", "not-enriched"]
                   if args.enrichment == "both"
                   else [args.enrichment])

    all_summaries = {}
    for enrichment in enrichments:
        enr_tag = enrichment + ("+aug" if args.augment else "")
        all_summaries[enr_tag] = run_pipeline(args, enrichment)

    if len(enrichments) == 2:
        task_dir = Path(args.output) / args.task
        save_comparison(task_dir, all_summaries, args)

    print("\nDone.")


if __name__ == "__main__":
    main()
