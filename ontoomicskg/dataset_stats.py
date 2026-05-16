#!/usr/bin/env python3
"""
dataset_stats.py — Graph and weight-distribution statistics for OntoomicKG datasets.

Outputs (in ./stats_output/):
  graph_stats.csv              — node/edge/imbalance mean ± std across folds
  graph_stats_latex.tex        — ready-to-paste LaTeX table
  weight_stats_<DS>.csv        — per-relation weight statistics per dataset
  weight_stats.xlsx            — same, one sheet per dataset
  weight_stats_latex.tex       — ready-to-paste LaTeX table (weight stats)
  weight_hist_<relation>.pdf   — one histogram per non-binary relation, all datasets overlaid

Usage:
  python dataset_stats.py [--graphs-base PATH] [--enrichment VARIANT] [--n-folds N]
"""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ── CLI ───────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument(
    "--graphs-base",
    default=str(Path(__file__).parent / "graphs"),
)
parser.add_argument("--enrichment", default="enriched+aug")
parser.add_argument("--n-folds", type=int, default=5)
parser.add_argument(
    "--datasets",
    nargs="+",
    default=["GSE40012", "GSE54514", "GSE65391", "GSE65682"],
)
parser.add_argument("--output-dir", default=str(Path(__file__).parent / "stats_output"))
args = parser.parse_args()

GRAPHS_BASE = Path(args.graphs_base)
DATASETS = args.datasets
ENRICHMENT = args.enrichment
N_FOLDS = args.n_folds
OUTPUT_DIR = Path(args.output_dir)
OUTPUT_DIR.mkdir(exist_ok=True)

# colour per dataset (colour-blind friendly)
DS_COLORS = {
    "GSE40012": "#0072B2",
    "GSE54514": "#D55E00",
    "GSE65391": "#009E73",
    "GSE65682": "#CC79A7",
}

RELATION_LABELS = {
    "expressesGeneProduct":       "expressesGeneProduct",
    "annotatedWithGO":            "annotatedWithGO",
    "hasPhysicalInteractionWith": "hasPhysicalInteractionWith",
    "hasFunctionalInteractionWith": "hasFunctionalInteractionWith",
    "memberOfPathway":            "memberOfPathway",
    "isAGO":                      "isAGO",
    "isAPathway":                 "isAPathway",
    "regulatesGO":                "regulatesGO",
    "partOfGO":                   "partOfGO",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def rel_shortname(uri: str) -> str:
    return uri.split("#")[-1].split("/")[-1]


def node_type(uri: str) -> str:
    name = uri.split("#")[-1].split("/")[-1]
    if name.startswith("Sample_") or "GSM" in name:
        return "Patient"
    if name.startswith("Protein_"):
        return "Protein"
    if name.startswith("Event_") or "Pathway" in name or "R-HSA" in name:
        return "Pathway"
    if "GO_" in name or name.startswith("GO:"):
        return "GO Term"
    return "Other"


def load_fold(dataset: str, fold: int):
    base = GRAPHS_BASE / dataset / "patient-classification" / ENRICHMENT / f"fold_{fold}"

    rels_df = pd.read_csv(base / "graph" / "relations.tsv", sep="\t")
    rel_id2name = {int(row["id"]): rel_shortname(row["uri"]) for _, row in rels_df.iterrows()}

    ent_df = pd.read_csv(base / "graph" / "entities.tsv", sep="\t")
    ent_id2uri = {int(row["id"]): row["uri"] for _, row in ent_df.iterrows()}

    edge_parts = []
    for split in ("train", "val", "test"):
        df = pd.read_csv(
            base / "graph" / f"{split}.tsv",
            sep="\t", header=None,
            names=["head", "rel_id", "tail", "weight"],
        )
        edge_parts.append(df)
    edges = pd.concat(edge_parts, ignore_index=True).drop_duplicates()
    edges["relation"] = edges["rel_id"].map(rel_id2name)

    label_parts = []
    for split in ("train", "val", "test"):
        df = pd.read_csv(base / "labels" / f"{split}_labels.tsv", sep="\t")
        label_parts.append(df)
    labels = pd.concat(label_parts, ignore_index=True).drop_duplicates(subset="node_id")

    return edges, labels, ent_id2uri


def fold_graph_stats(dataset: str, fold: int) -> dict:
    edges, labels, ent_id2uri = load_fold(dataset, fold)

    node_ids = set(edges["head"]).union(edges["tail"])
    type_counts: dict[str, int] = defaultdict(int)
    for nid in node_ids:
        type_counts[node_type(ent_id2uri.get(nid, ""))] += 1

    n_disease = int((labels["label"] == "disease").sum())
    n_control  = int((labels["label"] == "control").sum())
    total_edges = len(edges)
    n_weighted  = int((edges["weight"] != 1.0).sum())

    return {
        "Nodes":       len(node_ids),
        "Patient":     type_counts["Patient"],
        "Protein":     type_counts["Protein"],
        "Pathway":     type_counts["Pathway"],
        "GO Term":     type_counts["GO Term"],
        "Edges":       total_edges,
        "Disease":     n_disease,
        "Control":     n_control,
        "D:C ratio":   round(n_disease / n_control, 2) if n_control else float("nan"),
        "Weighted (%)": round(100 * n_weighted / total_edges, 1),
    }


# ── Graph stats across folds (mean ± std) ────────────────────────────────────

print("Computing graph statistics across folds...")
graph_rows = []

for ds in DATASETS:
    fold_stats = [fold_graph_stats(ds, f) for f in range(N_FOLDS)]
    keys = list(fold_stats[0].keys())
    row = {"Dataset": ds}
    for k in keys:
        vals = [s[k] for s in fold_stats]
        mu  = round(float(np.mean(vals)), 1)
        std = round(float(np.std(vals)), 1)
        row[k]          = mu
        row[f"{k}_std"] = std
    graph_rows.append(row)
    print(f"  {ds}: {row['Edges']:,} edges  {row['Weighted (%)']:.1f}% weighted  D:C={row['D:C ratio']}")

gdf = pd.DataFrame(graph_rows)
gdf.to_csv(OUTPUT_DIR / "graph_stats.csv", index=False)


# ── LaTeX: graph stats table with mean ± std ─────────────────────────────────

def fmt(mu, std, decimals=0):
    if std == 0.0:
        return f"{mu:,.{decimals}f}" if decimals else f"{int(mu):,}"
    if decimals:
        return f"${mu:.{decimals}f} \\pm {std:.{decimals}f}$"
    return f"${int(mu):,} \\pm {int(std):,}$"


def latex_graph_stats(df: pd.DataFrame) -> str:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Graph structure statistics (mean $\pm$ std across 5 folds, enriched+aug variant). "
        r"Weighted: $w_{ij}^r \neq 1$; D:C: disease-to-control ratio.}",
        r"\label{tab:graph_stats}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\hline",
        r"\textbf{Dataset} & \textbf{Nodes} & \textbf{Patients} & \textbf{Proteins} "
        r"& \textbf{Pathways} & \textbf{GO Terms} & \textbf{Edges} "
        r"& \textbf{Disease} & \textbf{Control} & \textbf{Weighted (\%)} \\",
        r"\hline",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['Dataset']} "
            f"& {fmt(r['Nodes'], r['Nodes_std'])} "
            f"& {fmt(r['Patient'], r['Patient_std'])} "
            f"& {fmt(r['Protein'], r['Protein_std'])} "
            f"& {fmt(r['Pathway'], r['Pathway_std'])} "
            f"& {fmt(r['GO Term'], r['GO Term_std'])} "
            f"& {fmt(r['Edges'], r['Edges_std'])} "
            f"& {fmt(r['Disease'], r['Disease_std'])} "
            f"& {fmt(r['Control'], r['Control_std'])} "
            f"& {fmt(r['Weighted (%)'], r['Weighted (%)_std'], decimals=1)} \\\\"
        )
    lines += [r"\hline", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(lines)


latex_g = latex_graph_stats(gdf)
(OUTPUT_DIR / "graph_stats_latex.tex").write_text(latex_g)
print("\n=== LaTeX graph stats ===")
print(latex_g)


# ── Weight statistics (fold 0, used for plots) ────────────────────────────────

print("\nComputing per-relation weight statistics (fold 0)...")
weight_stats_all: dict[str, pd.DataFrame] = {}
# collect weights per relation per dataset for histograms
rel_weights: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

for ds in DATASETS:
    edges, _, _ = load_fold(ds, fold=0)
    wrows = []
    for rel, grp in edges.groupby("relation"):
        w = grp["weight"].values
        wrows.append({
            "Relation":   rel,
            "N edges":    len(w),
            "Mean":       round(float(w.mean()), 3),
            "Median":     round(float(np.median(w)), 3),
            "Std":        round(float(w.std()), 3),
            "P25":        round(float(np.percentile(w, 25)), 3),
            "P75":        round(float(np.percentile(w, 75)), 3),
            "P95":        round(float(np.percentile(w, 95)), 3),
            "Binary (%)": round(100 * float((w == 1.0).mean()), 1),
        })
        rel_weights[rel][ds] = w
    wdf = pd.DataFrame(wrows).sort_values("N edges", ascending=False)
    weight_stats_all[ds] = wdf

with pd.ExcelWriter(OUTPUT_DIR / "weight_stats.xlsx") as writer:
    for ds, df in weight_stats_all.items():
        df.to_excel(writer, sheet_name=ds, index=False)
        df.to_csv(OUTPUT_DIR / f"weight_stats_{ds}.csv", index=False)


# ── LaTeX: weight stats table ─────────────────────────────────────────────────

def latex_weight_stats(stats_dict: dict) -> str:
    lines = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Edge weight statistics by relation type (fold~0). "
        r"Binary~(\%): edges with $w_{ij}^r=1$.}",
        r"\label{tab:weight_stats}",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\hline",
        r"\textbf{Dataset} & \textbf{Relation} & \textbf{N} & \textbf{Mean} "
        r"& \textbf{Median} & \textbf{Std} & \textbf{P25} & \textbf{P75} "
        r"& \textbf{P95} & \textbf{Bin.~(\%)} \\",
        r"\hline",
    ]
    for ds, df in stats_dict.items():
        first = True
        for _, row in df.iterrows():
            ds_col = ds if first else ""
            first = False
            rel = row["Relation"].replace("_", r"\_")
            lines.append(
                f"{ds_col} & \\texttt{{{rel}}} & {row['N edges']:,} "
                f"& {row['Mean']} & {row['Median']} & {row['Std']} "
                f"& {row['P25']} & {row['P75']} & {row['P95']} "
                f"& {row['Binary (%)']} \\\\"
            )
        lines.append(r"\hline")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


latex_w = latex_weight_stats(weight_stats_all)
(OUTPUT_DIR / "weight_stats_latex.tex").write_text(latex_w)


# ── Histograms: one combined figure, 2 rows × 4 cols ─────────────────────────
# Layout: 2 datasets per row, each dataset occupies 2 adjacent columns
#   Row 0: GSE40012 (col 0-1)  |  GSE54514 (col 2-3)
#   Row 1: GSE65391 (col 0-1)  |  GSE65682 (col 2-3)
# Each dataset pair = [expressesGeneProduct, hasFunctionalInteractionWith]

WEIGHTED_RELS = ["expressesGeneProduct", "hasFunctionalInteractionWith"]
LOG_X_RELS    = {"expressesGeneProduct"}

# DS pairs per row: (row, col_offset)
DS_POSITIONS = [
    ("GSE40012", 0, 0),
    ("GSE54514", 0, 2),
    ("GSE65391", 1, 0),
    ("GSE65682", 1, 2),
]

print("\nGenerating combined weighted-relations histogram figure...")

# Use GridSpec to add a narrow gap column between the two dataset blocks
from matplotlib.gridspec import GridSpec

FIG_W, FIG_H = 20, 16
fig = plt.figure(figsize=(FIG_W, FIG_H))
# 2 rows, 5 "columns": [ds1_rel0, ds1_rel1, gap, ds2_rel0, ds2_rel1]
gs = GridSpec(
    2, 5,
    figure=fig,
    width_ratios=[1, 1, 0.08, 1, 1],
    hspace=0.65,
    wspace=0.45,
)

FS_LABEL  = 28
FS_TICK   = 22
FS_LEGEND = 20

# map (row, col_off) → GridSpec col indices (skip gap col at index 2)
GS_COL = {0: [0, 1], 2: [3, 4]}

# col headers (relation names) — placed once above each col pair
REL_SHORT = {
    "expressesGeneProduct":       "expressesGeneProduct",
    "hasFunctionalInteractionWith": "hasFunctionalInteractionWith",
}

for ds, row, col_off in DS_POSITIONS:
    edges, _, _ = load_fold(ds, fold=0)
    color = DS_COLORS[ds]

    ds_rel_weights: dict[str, np.ndarray] = {
        rel: grp["weight"].values
        for rel, grp in edges.groupby("relation")
    }

    for rel_idx, rel in enumerate(WEIGHTED_RELS):
        gs_col = GS_COL[col_off][rel_idx]
        ax = fig.add_subplot(gs[row, gs_col])

        w = ds_rel_weights.get(rel, np.array([]))
        if len(w) == 0:
            ax.set_visible(False)
            continue

        log_x      = rel in LOG_X_RELS
        cap        = np.percentile(w, 99)
        w_plot     = w[w <= cap]
        if log_x:
            w_plot = w_plot[w_plot > 0]

        median_val = float(np.median(w))
        p25        = float(np.percentile(w, 25))
        p75        = float(np.percentile(w, 75))

        if log_x:
            bins = np.logspace(np.log10(w_plot.min()), np.log10(w_plot.max()), 51)
        else:
            bins = 50

        ax.hist(w_plot, bins=bins, color=color, alpha=0.80, density=True)
        ax.axvline(median_val, color="black", linewidth=1.6, linestyle="--",
                   label=f"median = {median_val:.2f}")
        ax.axvspan(p25, p75, color=color, alpha=0.20, label=f"IQR [{p25:.2f}, {p75:.2f}]")

        if log_x:
            ax.set_xscale("log")
            ax.set_xlabel("$w_{ij}^r$", fontsize=FS_LABEL)
            # exactly 3 ticks: min, geometric mean, max — always ≥2, never crowded
            raw = np.geomspace(w_plot.min(), w_plot.max(), 3)
            ticks = sorted({float(f"{v:.2g}") for v in raw})
            if len(ticks) < 2:
                ticks = [float(f"{w_plot.min():.2g}"), float(f"{w_plot.max():.2g}")]
            ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(plt.matplotlib.ticker.ScalarFormatter())
            ax.xaxis.set_minor_formatter(plt.matplotlib.ticker.NullFormatter())
            ax.tick_params(axis="x", which="major", labelsize=FS_TICK, rotation=30)
        else:
            ax.set_xlabel("$w_{ij}^r$", fontsize=FS_LABEL)
            ax.xaxis.set_major_locator(plt.matplotlib.ticker.MaxNLocator(nbins=4, min_n_ticks=2))
            ax.tick_params(axis="x", which="major", labelsize=FS_TICK, rotation=30)

        rel_title = REL_SHORT.get(rel, rel)
        ax.set_title(rel_title, fontsize=FS_LABEL - 8, pad=6, style="italic")

        ax.set_ylabel("Density", fontsize=FS_LABEL)
        ax.legend(fontsize=FS_LEGEND, handlelength=1.2,
                  loc="upper left", bbox_to_anchor=(0.0, -0.26),
                  ncol=1, framealpha=0.90, borderpad=0.05,
                  edgecolor="#AAAAAA")
        ax.grid(axis="y", linestyle=":", alpha=0.35)
        ax.tick_params(labelsize=FS_TICK)

        # dataset name as bold ylabel on the first relation subplot
        if rel_idx == 0:
            ax.set_ylabel(f"{ds}\nDensity", fontsize=FS_LABEL,
                          fontweight="bold", color=color, labelpad=6)

plt.savefig(OUTPUT_DIR / "weight_hist_weighted_rels.pdf", bbox_inches="tight", dpi=150)
plt.savefig(OUTPUT_DIR / "weight_hist_weighted_rels.png", bbox_inches="tight", dpi=150)
plt.close(fig)
print("  saved weight_hist_weighted_rels.pdf")

print(f"\nAll outputs saved to: {OUTPUT_DIR.resolve()}")
