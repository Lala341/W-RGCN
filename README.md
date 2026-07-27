# W-RGCN: Weighted Relational Graph Convolutional Network

![W-RGCN Architecture](images/architecture.png)

A Bayesian weighted relational GCN for patient classification over biomedical knowledge graphs, applied to the **OntoomicsKG** framework.

## Overview

W-RGCN extends the standard R-GCN with **relation-specific Bayesian weight distributions**. For each edge, two shared MLPs compute a per-edge mean and variance; relation-specific learnable scalars (α_r, β_r) modulate them:

- μ_{ij}^r = α_r · f_μ(w_{ij}^r)
- (σ_{ij}^r)² = softplus(β_r) · f_σ(w_{ij}^r) + ε
- Inference weight: ŵ_{ij}^r = μ / (1 + σ²)

## Repository structure

```
W-RGCN/
├── models_base/
│   ├── wrgcn.py            # W-RGCN (Bayesian RGCN) — main model
│   ├── rgcn.py             # Baseline unweighted RGCN
│   ├── egat.py             # EGAT baseline
│   ├── rgat.py             # RGAT baseline
│   ├── wsgat.py            # WSGAT baseline
│   ├── task_heads.py       # Classification head + post-hoc interpretability
│   └── appnp_rgcn.py       # Shared node-embedding initialisation
├── ontoomicskg/            # KG construction pipeline
│   ├── run_pipeline.py     # Main pipeline entry point
│   ├── buildontology.py    # OntoomicsKG builder
│   ├── dataset_stats.py    # Statistics and weight distribution plots
│   ├── prepare_data/       # Graph preparation scripts
│   └── utils/              # Shared utilities
├── results/gnn/
│   ├── wrgcn_pca/          # W-RGCN results (enriched+aug, PCA init)
│   ├── egat_pca/           # EGAT results
│   ├── rgat_pca/           # RGAT results
│   ├── wsgat_pca/          # WSGAT results
│   └── a3_RGCN_noweights/  # Ablation: RGCN without edge weights
├── images/
│   └── attribution_graph_GSM1594272.pdf/png   # Post-hoc attribution subgraph
├── models.py               # Training loop, cross-validation, argument parsing
├── run_cv.py               # Cross-validation runner
├── utils.py                # Data loading utilities
├── aggregate_explanations.py  # Aggregate per-fold attribution JSON files
├── visualize_attribution_graph.py  # Publication-quality attribution figure
└── requirements.txt
```

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: PyTorch, PyTorch Geometric, DGL, scikit-learn, torch-scatter.

## Running OntoomicsKG

OntoomicsKG builds a heterogeneous knowledge graph from GEO expression datasets, UniProt proteins, Reactome pathways, and Gene Ontology terms.

```bash
cd ontoomicskg/
python run_pipeline.py \
    --dataset GSE65391 \
    --task patient-classification \
    --enrichment enriched+aug
```

This produces a `graphs/` folder with the prepared graph (edge lists, node features, labels).

### Key pipeline options

| Flag | Description |
|------|-------------|
| `--dataset` | GEO accession (e.g. `GSE65391`, `GSE65682`) |
| `--task` | `patient-classification` or `link-prediction` |
| `--enrichment` | `enriched+aug` (recommended), `enriched`, `plain` |

## Running W-RGCN

### Single run

```bash
python models.py \
    --modelname WRGCN \
    --dataset ontoomicskg/graphs/GSE65391/patient-classification/enriched+aug \
    --task patient-classification \
    --weighted \
    --embedding_dim 100 \
    --numhops 2 \
    --dropout 0.2 \
    --n-epochs 3000 \
    --embedding_init pca
```

### 5-fold cross-validation

```bash
python run_cv.py \
    --graphs-base ontoomicskg/graphs/GSE65391/patient-classification \
    --enrichment enriched+aug \
    --dataset-name GSE65391 \
    --n-folds 5 \
    --modelname WRGCN --weighted \
    --task patient-classification \
    --n-epochs 3000 --evaluate-every 100 \
    --embedding_dim 100 --numhops 2 --dropout 0.2
```

### Running baselines

Replace `--modelname WRGCN --weighted` with any of:
- `--modelname RGCN` — unweighted RGCN ablation
- `--modelname EGAT --weighted`
- `--modelname RGAT --weighted`
- `--modelname WSGAT --weighted`

### Key model arguments

| Flag | Description | Default |
|------|-------------|---------|
| `--modelname` | `WRGCN`, `RGCN`, `EGAT`, `RGAT`, `WSGAT` | `RGCN` |
| `--weighted` | Enable Bayesian edge weights | off |
| `--embedding_init` | `random`, `pca`, `learnable` | `random` |
| `--embedding_dim` | Node embedding dimension | 100 |
| `--numhops` | Number of GCN layers | 2 |
| `--n_bases` | Basis decomposition for RGCN | 2 |
| `--edge_weight_mode` | `normalize`, `raw`, `deviation` | `normalize` |

## Post-hoc interpretability

After running W-RGCN with `--explain`, per-patient attribution files are saved in `results/gnn/<run>/fold_*/explanations/`. To aggregate across folds:

```bash
python aggregate_explanations.py \
    --results-dir results/gnn/wrgcn_pca/GSE65391 \
    --dataset GSE65391
```

To reproduce the attribution subgraph figure (Figure in the paper):

```bash
python visualize_attribution_graph.py
# Output saved to images/attribution_graph_GSM1594272.pdf/.png
```

## Datasets

Results are provided for four GEO datasets:

| Dataset | Task | Patients | Disease |
|---------|------|----------|---------|
| Onto-Omics-GSE40012 | binary | 75 | MS |
| Onto-Omics-GSE54514 | binary | 53 | SLE |
| Onto-Omics-GSE65391 | binary | 208 | paediatric SLE |
| Onto-Omics-GSE65682 | multi-label | 802 | sepsis (ICU) |

## Citation

If you use this code, please cite the accompanying paper.
