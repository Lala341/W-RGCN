#!/usr/bin/env python3
"""
Attribution subgraph — patient GSM1594272 (GSE65391, paediatric SLE).
Publication-quality figure. Real edges only from attribution JSON.
Layout: Patient | Expression (1-hop) | Hub | Bio sources (2-hop)
Node colours reflect OntoomicsKG entity classes.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

MAX_IMP = 7.061e-17   # ERBIN expression edge — normalisation baseline

# ── OntoomicsKG entity class colours ─────────────────────────────────────────
NODE_COL = {
    "PatientSample": "#212121",
    "Protein":       "#1E88E5",
    "Pathway":       "#43A047",
    "GoTerm":        "#FFA000",
}

# ── Relation type colours (edges) ─────────────────────────────────────────────
COL = {
    "expression": "#1565C0",
    "ppi":        "#C62828",
    "pathway":    "#2E7D32",
}

# ── Real data from attribution JSON ──────────────────────────────────────────
EXPR_NODES = [
    ("ERBIN",   1.000, 5.79),
    ("ABCB1",   0.864, 5.61),
    ("CYSLTR1", 0.706, 9.33),
]

# Intermediate hub protein: expressed by patient (expressesGeneProduct_inv edge
# exists in KG but is below the top-20 attribution cutoff in the JSON).
HUB_NODES = [("RNF182", -1.6)]

# Real edges from attribution JSON: (src, dst, attr_norm, rtype)
# AP2B1 omitted: real target is C1orf226, which has no stored expression edge
# for this patient in the top-20 cutoff.
BIO_EDGES = [
    ("LAMP3",                              "ABCB1",   1.048e-25 / MAX_IMP, "ppi"),
    ("R-HSA-983169\n(antigen processing)", "RNF182",  2.593e-26 / MAX_IMP, "pathway"),
    ("R-HSA-983168\n(MHC-I loading)",      "RNF182",  1.245e-26 / MAX_IMP, "pathway"),
]

FIXED_LW    = 5.0
FIXED_ALPHA = 0.85

FONT_NODE  = 40
FONT_EXPR  = 33
FONT_EDGE  = 35
FONT_HEAD  = 40

# ── Layout ────────────────────────────────────────────────────────────────────
X_PAT  = 0.0
X_EXPR = 4.0
X_HUB  = 7.2
X_BIO  = 10.8

EXPR_SPACING = 3.2
n_expr  = len(EXPR_NODES)
expr_ys = np.linspace((n_expr-1)/2, -(n_expr-1)/2, n_expr) * EXPR_SPACING

BIO_Y = {
    "LAMP3":                               1.6,
    "R-HSA-983169\n(antigen processing)": -0.2,
    "R-HSA-983168\n(MHC-I loading)":      -2.0,
}

POS = {}
POS["GSM1594272"] = (X_PAT, 0.0)
for (label, _, _), y in zip(EXPR_NODES, expr_ys):
    POS[label] = (X_EXPR, y)
for name, y in HUB_NODES:
    POS[name] = (X_HUB, y)
for lbl, y in BIO_Y.items():
    POS[lbl] = (X_BIO, y)

SUPER = {"0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵",
         "6":"⁶","7":"⁷","8":"⁸","9":"⁹","-":"⁻"}
def superscript(n):
    return "".join(SUPER.get(c, "") for c in str(n))
def fmt_attr(v):
    if v >= 0.01:
        return f"{v:.2f}"
    exp = int(np.floor(np.log10(v)))
    mant = v / 10**exp
    return f"{mant:.1f}×10{superscript(exp)}"

# ── Figure ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(34, 16))
ax.axis("off")
fig.patch.set_facecolor("white")


def arrow_edge(p0, p1, color, label=None, label_frac=0.45,
               curve=0.0, label_side=1, label_xy=None,
               shrink0=0.38, shrink1=0.36, lw=None, alpha=None):
    x0, y0 = p0; x1, y1 = p1
    dx, dy  = x1 - x0, y1 - y0
    length  = np.hypot(dx, dy)
    if length < 1e-6:
        return
    ux, uy = dx/length, dy/length
    sx0, sy0 = x0 + ux*shrink0, y0 + uy*shrink0
    sx1, sy1 = x1 - ux*shrink1, y1 - uy*shrink1
    _lw    = lw    if lw    is not None else FIXED_LW
    _alpha = alpha if alpha is not None else FIXED_ALPHA
    ax.annotate("", xy=(sx1, sy1), xytext=(sx0, sy0),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=_lw,
                                alpha=_alpha, mutation_scale=18,
                                connectionstyle=f"arc3,rad={curve}"),
                zorder=2)
    if label:
        if label_xy is not None:
            lx, ly = label_xy
        else:
            lx = x0 + label_frac*(x1-x0)
            ly = y0 + label_frac*(y1-y0)
            offset = 0.42 * label_side
            px, py = -uy*offset, ux*offset
            lx, ly = lx+px, ly+py
        ax.text(lx, ly, label, ha="center", va="center",
                fontsize=FONT_EDGE, color=color,
                bbox=dict(boxstyle="round,pad=0.14", fc="white",
                          ec="none", alpha=0.93),
                zorder=4)


def circle_node(pos, color, r=0.38, zorder=5):
    ax.add_patch(plt.Circle(pos, r, color=color, ec="white", lw=2.5, zorder=zorder))


# ── Expression edges → Patient ────────────────────────────────────────────────
for (gene, attr_n, _), y in zip(EXPR_NODES, expr_ys):
    arrow_edge((X_EXPR, y), POS["GSM1594272"], COL["expression"],
               label=f"attr={fmt_attr(attr_n)}", label_frac=0.30)

# ── RNF182 → Patient (expressesGeneProduct_inv; edge exists in KG, below
#    top-20 attribution cutoff — shown without attr label to complete the path)
# curve=+0.20 bows the arc toward lower-left, away from ABCB1 (which sits
# above the straight RNF182→Patient line at y≈−0.89 when x=4)
arrow_edge(POS["RNF182"], POS["GSM1594272"], COL["expression"],
           label=None, curve=0.22, lw=2.5, alpha=0.45)

# ── PPI edges ─────────────────────────────────────────────────────────────────
for src_lbl, dst_lbl, attr_n, rtype in BIO_EDGES:
    if rtype != "ppi":
        continue
    arrow_edge(POS[src_lbl], POS[dst_lbl], COL[rtype],
               label=f"attr={fmt_attr(attr_n)}", label_frac=0.50)

# ── Pathway → RNF182 edges ────────────────────────────────────────────────────
# Both edges converge on the same RNF182 node, so fraction-based label
# placement always places labels close together.  Use explicit label_xy
# coordinates verified to be clear of all other text and nodes.
pathway_cfg = {
    "R-HSA-983169\n(antigen processing)": {"label_xy": (9.2, -0.30)},
    "R-HSA-983168\n(MHC-I loading)":      {"label_xy": (9.2, -2.40)},
}
for src_lbl, dst_lbl, attr_n, rtype in BIO_EDGES:
    if rtype != "pathway":
        continue
    cfg = pathway_cfg.get(src_lbl, {})
    arrow_edge(POS[src_lbl], POS[dst_lbl], COL[rtype],
               label=f"attr={fmt_attr(attr_n)}",
               label_xy=cfg.get("label_xy"))

# ── Draw nodes ────────────────────────────────────────────────────────────────
# Patient
circle_node(POS["GSM1594272"], NODE_COL["PatientSample"], r=0.82)
ax.text(*POS["GSM1594272"], "GSM\n1594272\nSLE",
        ha="center", va="center", fontsize=38,
        color="white", fontweight="bold", linespacing=1.35, zorder=7)

# Expression nodes (all Protein)
for (gene, attr_n, expr_w), y in zip(EXPR_NODES, expr_ys):
    circle_node((X_EXPR, y), NODE_COL["Protein"], r=0.40)
    ax.text(X_EXPR, y + 0.60, gene, ha="center", va="bottom",
            fontsize=FONT_NODE, fontweight="bold", style="italic",
            color="#111111", zorder=6)
    ax.text(X_EXPR, y - 0.56, f"expr={expr_w:.2f}", ha="center", va="top",
            fontsize=FONT_EXPR, color=COL["expression"], zorder=6)

# Hub node (Protein) — expression weight retrieved from SOFT file (GSM1594272)
HUB_EXPR_W = {"RNF182": 5.86}
for name, y in HUB_NODES:
    circle_node((X_HUB, y), NODE_COL["Protein"], r=0.36)
    ax.text(X_HUB, y + 0.54, name, ha="center", va="bottom",
            fontsize=FONT_NODE, fontweight="bold", style="italic",
            color="#111111", zorder=6)
    if name in HUB_EXPR_W:
        ax.text(X_HUB, y - 0.50, f"expr={HUB_EXPR_W[name]:.2f}", ha="center", va="top",
                fontsize=FONT_EXPR, color=COL["expression"], zorder=6)

# Bio source nodes
seen = set()
for src_lbl, _, _, rtype in BIO_EDGES:
    if src_lbl in seen:
        continue
    seen.add(src_lbl)
    pos = POS[src_lbl]; x, y = pos
    ent_col = NODE_COL["Protein"] if rtype == "ppi" else NODE_COL["Pathway"]
    circle_node(pos, ent_col, r=0.34)
    if "R-HSA" in src_lbl:
        parts = src_lbl.split("\n")
        ax.text(x, y - 0.52, parts[0], ha="center", va="top",
                fontsize=FONT_EXPR, fontweight="bold",
                color=COL["pathway"], zorder=6)
        ax.text(x, y - 0.92, parts[1] if len(parts) > 1 else "",
                ha="center", va="top", fontsize=FONT_EXPR - 4,
                color=COL["pathway"], zorder=6)
    else:
        ax.text(x - 0.50, y, src_lbl, ha="right", va="center",
                fontsize=FONT_NODE, fontweight="bold", style="italic",
                color="#111111", zorder=6)

# ── Column headers ────────────────────────────────────────────────────────────
y_top = max(v[1] for v in POS.values()) + 1.8
for xc, lbl, col in [
    (X_PAT,  "Patient",                     "#333333"),
    (X_EXPR, "Expressed genes\n(1-hop)",     COL["expression"]),
    (X_HUB,  "Intermediate\nprotein",        NODE_COL["Protein"]),
    (X_BIO,  "Biological sources\n(2-hop)",  "#333333"),
]:
    ax.text(xc, y_top, lbl, ha="center", va="bottom",
            fontsize=FONT_HEAD, fontweight="bold", color=col,
            linespacing=1.3, zorder=6)

# ── Legends ───────────────────────────────────────────────────────────────────
# Legend 1: Node type — OntoomicsKG entity classes
node_handles = [
    mpatches.Patch(color=NODE_COL["PatientSample"], label="PatientSample"),
    mpatches.Patch(color=NODE_COL["Protein"],       label="Protein"),
    mpatches.Patch(color=NODE_COL["Pathway"],       label="Pathway"),
    mpatches.Patch(color=NODE_COL["GoTerm"],        label="GoTerm"),
]
leg1 = ax.legend(handles=node_handles, loc="lower left", ncol=1,
                 fontsize=FONT_EXPR - 2, framealpha=0.96, edgecolor="#CCCCCC",
                 title="Node type", title_fontsize=FONT_EXPR - 2,
                 bbox_to_anchor=(0.0, -0.02))
ax.add_artist(leg1)

# Legend 2: Relation type — edge colours
edge_handles = [
    mpatches.Patch(color=COL["expression"], label="expressesGeneProduct⁻\xb9"),
    mpatches.Patch(color=COL["ppi"],        label="hasPhysicalInteractionWith"),
    mpatches.Patch(color=COL["pathway"],    label="memberOfPathway⁻\xb9"),
]
ax.legend(handles=edge_handles, loc="lower right", ncol=1,
          fontsize=FONT_EXPR - 2, framealpha=0.96, edgecolor="#CCCCCC",
          title="Relation type", title_fontsize=FONT_EXPR - 2,
          bbox_to_anchor=(1.0, -0.02))

# ── Axis limits ───────────────────────────────────────────────────────────────
all_x = [p[0] for p in POS.values()]
all_y = [p[1] for p in POS.values()]
ax.set_xlim(min(all_x) - 2.8, max(all_x) + 0.8)
ax.set_ylim(min(all_y) - 2.4, max(all_y) + 3.2)

plt.tight_layout(pad=0.3)
for ext, dpi in [("pdf", 300), ("png", 200)]:
    path = f"images/attribution_graph_GSM1594272.{ext}"
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    print(f"Saved → {path}")
