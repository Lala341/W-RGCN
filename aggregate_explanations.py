"""
aggregate_explanations.py
=========================
Post-hoc aggregation of per-patient gradient-based explanation JSONs.

Loads all *_explanations.json files from a results/explanations/ directory
and produces five CSV files:

  global_nodes.csv         — summed importance per biological node (all patients)
  perclass_nodes.csv       — summed importance per node, split by true_label
  cross_patient.csv        — % of patients where node appears in top-K
  gene_hubs.csv            — genes ranked by total edge importance (centrality)
  patient_summary.csv      — per-patient top nodes (for individual inspection)

Usage
-----
  python aggregate_explanations.py \\
      --exp-dir  results/gnn/final_rgcnw_pca/explanations \\
      --out-dir  results/gnn/final_rgcnw_pca/aggregations \\
      --top-k    20
"""

import argparse
import json
import os
import csv
from collections import defaultdict


# ── URI → node type classifier ────────────────────────────────────────────────

def _node_type(uri: str) -> str:
    uri_low = uri.lower()
    if "go_" in uri_low or "/go/" in uri_low:
        return "go_term"
    if "reactome" in uri_low or "pathway" in uri_low or "r-hsa" in uri_low:
        return "pathway"
    if "uniprot" in uri_low:
        return "protein"
    if "string" in uri_low:
        return "protein"
    if "ncbi" in uri_low or "gene" in uri_low:
        return "gene"
    if "patient" in uri_low or "sample" in uri_low or "gsm" in uri_low:
        return "patient"
    return "other"


def _is_biological(uri: str) -> bool:
    return _node_type(uri) in {"go_term", "pathway", "protein", "gene"}


# ── Load all explanation JSONs from directory ─────────────────────────────────

def load_explanations(exp_dir: str):
    """Returns list of (patient_uri, true_label, pred_label, edges) tuples."""
    records = []
    for fname in os.listdir(exp_dir):
        if not fname.endswith("_explanations.json"):
            continue
        fpath = os.path.join(exp_dir, fname)
        with open(fpath) as f:
            data = json.load(f)
        for patient_uri, entry in data.items():
            if isinstance(entry, dict) and "edges" in entry:
                # New format: {true_label, pred_label, edges}
                records.append((
                    patient_uri,
                    entry.get("true_label", "unknown"),
                    entry.get("pred_label", "unknown"),
                    entry["edges"],
                ))
            elif isinstance(entry, list):
                # Old format: list of edges directly
                records.append((patient_uri, "unknown", "unknown", entry))
    return records


# ── Aggregations ──────────────────────────────────────────────────────────────

def aggregate_global(records):
    """Sum importance of each biological node across all patients."""
    node_scores  = defaultdict(float)
    node_type    = {}
    node_count   = defaultdict(int)   # how many patients have this node

    for _, _, _, edges in records:
        seen = set()
        for e in edges:
            for uri in (e["src_uri"], e["dst_uri"]):
                if _is_biological(uri):
                    node_scores[uri] += e["importance"]
                    node_type[uri]    = _node_type(uri)
                    if uri not in seen:
                        node_count[uri] += 1
                        seen.add(uri)

    rows = [
        {"node_uri": uri, "node_type": node_type[uri],
         "total_importance": node_scores[uri], "n_patients": node_count[uri]}
        for uri in node_scores
    ]
    rows.sort(key=lambda r: r["total_importance"], reverse=True)
    return rows


def aggregate_per_class(records):
    """Sum importance per node, broken down by true_label."""
    class_scores = defaultdict(lambda: defaultdict(float))
    node_type    = {}

    for _, true_label, _, edges in records:
        for e in edges:
            for uri in (e["src_uri"], e["dst_uri"]):
                if _is_biological(uri):
                    class_scores[uri][true_label] += e["importance"]
                    node_type[uri] = _node_type(uri)

    # Collect all labels seen
    all_labels = sorted({lbl for scores in class_scores.values() for lbl in scores})
    rows = []
    for uri, scores in class_scores.items():
        row = {"node_uri": uri, "node_type": node_type[uri]}
        for lbl in all_labels:
            row[f"importance_{lbl}"] = scores.get(lbl, 0.0)
        row["total_importance"] = sum(scores.values())
        rows.append(row)
    rows.sort(key=lambda r: r["total_importance"], reverse=True)
    return rows, all_labels


def aggregate_cross_patient(records, top_k: int = 20):
    """For each biological node, compute % of patients where it appears in top-K."""
    n_patients   = len(records)
    node_in_topk = defaultdict(int)
    node_type    = {}

    for _, _, _, edges in records:
        # Top-K biological nodes for this patient by importance
        bio_edges = [
            (max(e["src_uri"], e["dst_uri"], key=lambda u: e["importance"]
                 if _is_biological(u) else -1), e["importance"])
            for e in edges
            if _is_biological(e["src_uri"]) or _is_biological(e["dst_uri"])
        ]
        # Collect unique biological nodes ranked by their best edge importance
        seen_nodes = {}
        for e in edges:
            for uri in (e["src_uri"], e["dst_uri"]):
                if _is_biological(uri):
                    if uri not in seen_nodes or e["importance"] > seen_nodes[uri]:
                        seen_nodes[uri] = e["importance"]
                        node_type[uri] = _node_type(uri)
        # Take top-K by importance
        topk_nodes = sorted(seen_nodes, key=seen_nodes.get, reverse=True)[:top_k]
        for uri in topk_nodes:
            node_in_topk[uri] += 1

    rows = [
        {"node_uri": uri, "node_type": node_type.get(uri, "other"),
         "n_patients_in_topk": cnt,
         "pct_patients": round(100.0 * cnt / n_patients, 2) if n_patients > 0 else 0.0}
        for uri, cnt in node_in_topk.items()
    ]
    rows.sort(key=lambda r: r["pct_patients"], reverse=True)
    return rows


def aggregate_gene_hubs(records):
    """Rank genes/proteins by total importance of ALL their incident edges."""
    hub_scores = defaultdict(float)
    hub_type   = {}

    for _, _, _, edges in records:
        for e in edges:
            for uri in (e["src_uri"], e["dst_uri"]):
                t = _node_type(uri)
                if t in {"protein", "gene"}:
                    hub_scores[uri] += e["importance"]
                    hub_type[uri]    = t

    rows = [
        {"node_uri": uri, "node_type": hub_type[uri],
         "hub_importance": hub_scores[uri]}
        for uri in hub_scores
    ]
    rows.sort(key=lambda r: r["hub_importance"], reverse=True)
    return rows


def aggregate_patient_summary(records, top_k: int = 20):
    """Top-K biological nodes per patient for individual inspection."""
    rows = []
    for patient_uri, true_label, pred_label, edges in records:
        seen_nodes = {}
        for e in edges:
            for uri in (e["src_uri"], e["dst_uri"]):
                if _is_biological(uri):
                    if uri not in seen_nodes or e["importance"] > seen_nodes[uri]:
                        seen_nodes[uri] = e["importance"]
        topk = sorted(seen_nodes, key=seen_nodes.get, reverse=True)[:top_k]
        for rank, uri in enumerate(topk, 1):
            rows.append({
                "patient_uri":  patient_uri,
                "true_label":   true_label,
                "pred_label":   pred_label,
                "correct":      true_label == pred_label,
                "rank":         rank,
                "node_uri":     uri,
                "node_type":    _node_type(uri),
                "importance":   round(seen_nodes[uri], 6),
            })
    return rows


# ── CSV writer ────────────────────────────────────────────────────────────────

def write_csv(rows, path, fieldnames=None):
    if not rows:
        print(f"  [SKIP] No data for {os.path.basename(path)}")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f"  Saved {len(rows):>6} rows → {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Aggregate explanation JSONs")
    parser.add_argument("--exp-dir",  required=True,
                        help="Directory containing *_explanations.json files")
    parser.add_argument("--out-dir",  default=None,
                        help="Output directory for CSVs (default: exp-dir/aggregations)")
    parser.add_argument("--top-k",   type=int, default=20,
                        help="Top-K threshold for cross-patient consistency (default: 20)")
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.exp_dir, "aggregations")
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading explanations from: {args.exp_dir}")
    records = load_explanations(args.exp_dir)
    print(f"  {len(records)} patient records loaded")

    if not records:
        print("No explanation records found. Check that files end in _explanations.json.")
        return

    print("\nComputing aggregations...")

    global_rows = aggregate_global(records)
    write_csv(global_rows, os.path.join(out_dir, "global_nodes.csv"))

    perclass_rows, all_labels = aggregate_per_class(records)
    perclass_fields = ["node_uri", "node_type"] + \
                      [f"importance_{l}" for l in all_labels] + ["total_importance"]
    write_csv(perclass_rows, os.path.join(out_dir, "perclass_nodes.csv"),
              fieldnames=perclass_fields)

    cross_rows = aggregate_cross_patient(records, top_k=args.top_k)
    write_csv(cross_rows, os.path.join(out_dir, "cross_patient.csv"))

    hub_rows = aggregate_gene_hubs(records)
    write_csv(hub_rows, os.path.join(out_dir, "gene_hubs.csv"))

    patient_rows = aggregate_patient_summary(records, top_k=args.top_k)
    write_csv(patient_rows, os.path.join(out_dir, "patient_summary.csv"))

    print(f"\nDone. Results in: {out_dir}")


if __name__ == "__main__":
    main()
