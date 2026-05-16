# Ontology Design Decisions — ontoomicskg

Knowledge graph for inflammatory/infectious disease (sepsis, ARDS, lung infection) classification using R-GCN. Built from microarray transcriptomics data integrated with Gene Ontology, Reactome, STRING, and BioGRID.

---

## Pipeline Usage

### Prerequisites

Place raw GEO and GPL files in the `data/` directory. Subdirectories `output/`, `splits/`, and `graphs/` are created automatically.

#### External knowledge source files (`sources/`)

The pipeline reads biological knowledge databases from local files in `sources/` to avoid API rate limits and ensure reproducibility. The following files must be present before running `buildontology.py`:

| File | Source | Download URL | Used for |
|---|---|---|---|
| `sources/go.owl` | Gene Ontology | https://purl.obolibrary.org/obo/go.owl | OWL ontology backbone loaded by owlready2 (`load_ontologies()`) |
| `sources/go.obo` | Gene Ontology | https://purl.obolibrary.org/obo/go.obo | GO DAG traversal for parent-term linking (`GODag`) |
| `sources/9606.protein.links.detailed.v12.0.txt.gz` | STRING v12.0 | https://string-db.org/cgi/download?species_text=Homo+sapiens | Functional PPI scores per channel (neighborhood, fusion, coexpression, experiments, database, textmining, combined) |
| `sources/9606.protein.info.v12.0.txt.gz` | STRING v12.0 | https://string-db.org/cgi/download?species_text=Homo+sapiens | Maps Ensembl protein IDs (`9606.ENSP…`) to preferred gene names (`TP53`, `BRCA1`, …) |

**Why local files instead of API:**
- STRING API returns error 522 (Cloudflare timeout) under load — local files are always available
- Results are reproducible: the exact database version is fixed and cited in the paper
- No batch-size limits or rate limiting — entire proteome is available in one read

**Fallback behaviour:** if the STRING files are absent, `get_functional_protein_interactionsv2()` automatically falls back to the STRING API (original behaviour). GO files have no fallback — `sources/go.owl` and `sources/go.obo` must always be present.

**Taxon ID:** `9606` is the NCBI taxon identifier for *Homo sapiens* — used by both STRING and BioGRID to filter human-specific interactions.

| Dataset | Disease / Condition | SOFT file | GPL file |
|---|---|---|---|
| GSE57065 | Sepsis (bacterial) vs healthy controls. Whole blood, longitudinal (H0/H24/H48). | `data/GSE57065_family.soft.gz` | `data/GPL570.txt` |
| GSE54514 | Sepsis survivors vs non-survivors vs healthy controls. Whole blood, longitudinal (Day 1–5). | `data/GSE54514_family.soft.gz` | `data/GPL6947-13512.txt` |
| GSE65682 | Sepsis with CAP, HAP, abdominal sepsis vs healthy controls. Whole blood, longitudinal (multiple ICU days). | `data/GSE65682_family.soft.gz` | `data/GPL13667-15572.txt` |
| GSE76293 | ARDS vs healthy volunteers (Part A only; Part B in vitro excluded). Whole blood, cross-sectional. | `data/GSE76293_family.soft.gz` | `data/GPL570-55999.txt` |
| GSE40012 | SIRS / sepsis vs healthy controls. Whole blood, longitudinal (Day 1–5). | `data/GSE40012_family.soft.gz` | `data/GPL6947-13512.txt` |

### Running the full pipeline (recommended)

```bash
# Patient classification, 5-fold CV, with augmentation.
# --augment produces 4 versions: enriched, enriched+aug, not-enriched, not-enriched+aug.
# Without --augment: only enriched + not-enriched (no aug).
python run_pipeline.py  --datasets GSE54514 GSE40012 GSE76293  --tasks patient-classification --cross-validation --n-folds 5 --augment --val-ratio 0.15 --test-ratio 0.15 --node-embeddings


python run_pipeline.py  --datasets GSE76293  --tasks patient-classification --cross-validation --n-folds 5 --augment --val-ratio 0.15 --test-ratio 0.15 --node-embeddings


python run_pipeline.py  --datasets GSE40012 --tasks patient-classification --cross-validation --n-folds 5 --augment --val-ratio 0.15 --test-ratio 0.15 --node-embeddings


# All tasks, single dataset, single split:
python run_pipeline.py \
  --datasets GSE57065 \
  --tasks patient-classification node-type-classification link-prediction \
  --val-ratio 0.15 --test-ratio 0.15

# Stricter KG filters (smaller, higher-confidence graph):
python run_pipeline.py \
  --datasets GSE57065 \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --variance-percentile 90 \
  --go-depth-min 5 \
  --pathway-max-size 200 \
  --string-threshold 0.9
```

### Running steps manually (advanced)

```bash
# Step 0 — split patients (patient-classification):
python prepare_data/create_splits.py \
  --dataset GSE57065 --task patient-classification \
  --cross-validation --n-folds 5

# Step 1 — build training-only OWL per fold (repeat for each fold_k):
python buildontology.py \
  --datasets GSE57065 --task patient-classification \
  --train-ids splits/GSE57065/patient-classification/fold_0/train_patient_ids.txt \
  --fold-id 0 --output-dir output

# Step 2 — build graph files:
# Run without augmentation:
python prepare_data/prepare_graph.py \
  --owl output/GSE57065_vp75_gd4_pm500_st07_v2.11_fold_0.owl \
  --task patient-classification --fold-id 0 \
  --probe-to-protein output/GSE57065_vp75_gd4_pm500_st07_v2.11_fold_0_probe_to_protein.tsv \
  --val-nodes   splits/GSE57065/patient-classification/fold_0/val_nodes.txt \
  --test-nodes  splits/GSE57065/patient-classification/fold_0/test_nodes.txt \
  --val-labels  splits/GSE57065/patient-classification/fold_0/val_labels.tsv \
  --test-labels splits/GSE57065/patient-classification/fold_0/test_labels.tsv \
  --val-expression  splits/GSE57065/patient-classification/fold_0/val_expression.tsv \
  --test-expression splits/GSE57065/patient-classification/fold_0/test_expression.tsv \
  --enrichment both

# Add --augment to the same command for the augmented version.

# For node-type-classification / link-prediction: build a reference OWL first
# (all patients, no --train-ids), then use --reference-owl in create_splits.py
python buildontology.py --datasets GSE57065 --version ref --output-dir output
python prepare_data/create_splits.py \
  --dataset GSE57065 --task link-prediction \
  --reference-owl output/GSE57065_enriched_ontology_varfilter_ref.owl \
  --cross-validation --n-folds 5
```

### Key CLI parameters

| Parameter | Script | Default | Effect |
|---|---|---|---|
| `--datasets` | `run_pipeline.py`, `buildontology.py` | GSE57065 | Dataset(s) to process |
| `--tasks` | `run_pipeline.py` | all three | Task type(s) to run |
| `--cross-validation` | all | off | K-fold CV instead of single split |
| `--n-folds` | all | 5 | Number of CV folds |
| `--val-ratio` | all | 0.15 | Validation fraction |
| `--test-ratio` | all | 0.15 | Test fraction (single-split only) |
| `--augment` | `run_pipeline.py`, `prepare_graph.py` | off | Without this flag: enriched + not-enriched (2 versions). With this flag: also produces augmented versions — enriched+aug + not-enriched+aug (4 versions total). Augmentation applied to training triples only. Applies: PPI symmetry closure, GO/pathway transitivity (one step), GO co-containment. Inversion is NOT applied here — see *Structural inverse edges at model load* below. |
| `--variance-percentile` | all | 75 | Gene selection threshold (top N% most variable probes). Higher = fewer genes, more specific |
| `--go-depth-min` | all | 4 | Minimum GO term depth. Higher = removes more generic terms |
| `--pathway-max-size` | all | 500 | Max Reactome pathway member count. Lower = removes generic pathways |
| `--string-threshold` | all | 0.7 | Minimum STRING combined score (0–1). Higher = fewer, higher-confidence interactions |
| `--output-dir` | `run_pipeline.py`, `buildontology.py` | output | Where OWL and TSV files are saved |
| `--splits-dir` | `run_pipeline.py`, `create_splits.py` | splits | Where split files are saved |
| `--graphs-dir` | `run_pipeline.py`, `prepare_graph.py` | graphs | Where final graph files are saved |
| `--version` | all | v2.11 | Version tag appended to output filenames |
| `--force-rebuild-reference` | `run_pipeline.py` | off | Rebuild reference OWL even if it exists |

### Adding a new dataset

To add a new GEO transcriptomics dataset, four components must be updated:

#### 1. Data files (`data/`)

| File | Format | Required columns |
|---|---|---|
| `data/GSExxxxx_family.soft.gz` | GEO SOFT | — (standard GEO format) |
| `data/GPLxxxxx.txt` | GPL annotation (tab-separated, `#`-commented header) | `ID`, `Entrez_Gene_ID` |

#### 2. `utils/datasets.py`

| Location | What to add |
|---|---|
| `DATASET_CONFIG` | Entry with `longitudinal`, `representative_timepoint`, `timepoint_source`, and optionally `study_part_filter`. See existing entries for reference. |
| `get_representative_sample_ids` | `elif dataset_name == "GSExxxxx":` block implementing the timepoint/study-part filter logic. |
| `extract_sample_status` | `elif dataset_name == "GSExxxxx":` block returning a list of status labels per sample (e.g. `"Patient"` / `"Healthy"`). |
| `create_only_sample_instances` | Update the `control_label` elif chain with the dataset's control group string. |

#### 3. `buildontology.py` — `possible_datasets` list

```python
{"name": "GSExxxxx", "filepath": "data/GSExxxxx_family.soft.gz", "gpl": "data/GPLxxxxx.txt"},
```

Also add to `POSSIBLE_DATASETS` in `run_pipeline.py` and `POSSIBLE_DATASETS` in `prepare_data/create_splits.py`.

#### 4. `utils/datasets.py` — `load_geo_data` (if GPL format differs)

If the new dataset's GPL file uses non-standard column names for `Entrez_Gene_ID`, add a dataset-specific `if/elif` block in `load_geo_data` following the pattern for GSE65682 / GSE76293.

#### Checklist

- [ ] GPL file placed in `data/`, columns verified (`ID`, `Entrez_Gene_ID`)
- [ ] `DATASET_CONFIG` entry added with longitudinal strategy
- [ ] `get_representative_sample_ids` handling added
- [ ] `extract_sample_status` handling added (correct characteristic field and index)
- [ ] `create_only_sample_instances` control label added
- [ ] `load_geo_data` GPL parsing updated if needed
- [ ] Dataset name added to `possible_datasets` in `buildontology.py`
- [ ] Dataset name added to `POSSIBLE_DATASETS` in `run_pipeline.py` and `create_splits.py`
- [ ] Test with `--task patient-classification --datasets GSExxxxx` before running full pipeline

---

## Classes

| Class (code name) | Recommended name | Node count est. |
|---|---|---|
| `PatientSample` | Patient | 500–5000 |
| `Protein` | GeneProduct | 15000–20000 |
| `Event` | Pathway / GOTerm | 2000–5000 / 10000–15000 |

### PatientSample
Represents a biological sample from a patient enrolled in a GEO transcriptomic study. Carries clinical metadata used for classification: `hasDiseaseStatus`, `hasAge`, `hasGender`, `hasSeverity`, `hasSiteOfInfection`, `hasTissue`, `hasNeutrophilProportion`, `hasGroupId`, `hasGroupDay`.

**Decision:** Named `PatientSample` instead of `Patient` to reflect GEO's sample-centric model — one patient can have multiple timepoints/samples. Primary classification target.

### Protein (GeneProduct)
Represents both the gene locus and its protein product as a single unified node. Only transcriptomic data is available; no patient-level protein abundance distinguishes the two layers.

**Decision:** Kept as `Protein` (not renamed to `GeneProduct`) but functionally acts as a unified entity. Carries `hasUniprotID`. The deprecated properties `hasLog2_FC`, `hasPValue`, and `hasTypeRegulation` have been removed — they belonged to the old DEG-based approach and are never populated under variance filtering. **If proteomics data becomes available, split into Gene + Protein with `encoded_by`.**

### Event (Pathway)
Represents Reactome biological pathways. Shared class name with other biological events for OWL flexibility, but in practice only populated with pathways from gProfiler REAC.

**Decision:** Reactions excluded — they create high-degree super-hub nodes (ATP, ubiquitin) causing over-smoothing in R-GCN. Pathway level is sufficient for patient classification.

### Dataset
**Not implemented.** `create_dataset_instance` returns `None`. Dataset provenance (batch, platform, normalization method) is not currently modeled as a node. Each dataset is processed independently so batch effects are partially handled by computing log2FC relative to each dataset's own control group.

---

## Object Properties (Relations)

### `expressesGeneProduct` — PatientSample → Protein
**Inverse:** `expressedIn` — structural only, not stored in TSVs (see *Structural inverse edges at model load* below)

Links a patient sample to the proteins encoded by its high-variance genes. The edge weight (`hasExpressionValue`) carries the raw expression value per sample.

**Properties:** Asymmetric, non-transitive, non-symmetric.

**Decision: variance filtering instead of DEG for gene selection.**
Gene selection uses variance across all samples (top 25% most variable probes, configurable via `--variance-percentile`). No patient labels are used at any stage of feature selection.

Previous approach used differential expression analysis (DEG, t-test + BH correction) to select genes. DEG was replaced for two reasons:

1. **Supervised feature selection bias**: DEG uses `hasDiseaseStatus` labels to rank genes. Even when computed only on training patients, the graph topology is pre-filtered to reflect exactly the signal the model is trying to predict. Reviewers correctly flag this as circular reasoning that may inflate evaluation estimates.
2. **Evaluation validity for cross-validation**: with a variance-based filter, the protein node set is selected independently of any label, making train/test splits at the patient level fully rigorous. No label information leaks into the graph construction step.

The trade-off is that variance filtering includes genes that vary for reasons unrelated to disease (cell-type composition, platform noise). However, the R-GCN learns to weight these during training — variance filtering defines the candidate space, the model learns what is discriminative.

**Over-smoothing mitigation:** Top-25% variance threshold reduces probes from ~50,000 to ~12,000, limiting `expressesGeneProduct` edge density.

**Decision: gene-wise activity threshold (percentile sparsification).**
After variance filtering selects the candidate gene set, a second filter removes patient-protein edges where the patient's expression for that gene falls in the bottom 10th percentile of that gene's training distribution. Only edges where `expr_ij > percentile_10(gene_j)` are created.

*Motivation:* Without this step, all patients are connected to the same set of proteins (the full high-variance gene set), with only edge weights differing. In that setting, an RGCN model without edge weights sees structurally identical subgraphs for every patient — making the weighted vs. unweighted ablation a trivial comparison. The percentile threshold creates genuinely patient-specific topologies: each patient connects only to proteins for which that gene is meaningfully expressed in that individual.

*Choice of gene-wise percentile over alternatives:*
- A global absolute threshold would be scale-dependent and non-generalizable across datasets with different normalizations (microarray, RNA-seq, TPM, log2FC).
- A z-score threshold assumes approximate normality and is sensitive to outliers, which are common in critically ill patient cohorts (sepsis, ARDS).
- A gene-wise percentile is distribution-free and invariant to data scale: the bottom 10% is always the bottom 10% regardless of normalization, making it consistent across the three heterogeneous datasets.

*The baseline classifiers (LR, RF, SVM, MLP) are NOT subject to this filter:* they receive the full high-variance expression matrix as input features. Giving the baselines more information strengthens the comparison — if RGCNW outperforms them despite using a sparser representation, the contribution of graph structure is more clearly demonstrated.

Controlled via `--expr-activity-percentile` (default: 10). Set to 0 to disable (backward-compatible with prior runs).

---

### `annotatedWithGO` — Protein → GOTerm
**Inverse:** `goAnnotationOf` — structural only, not stored in TSVs (see *Structural inverse edges at model load* below)

Links a protein to its Gene Ontology functional descriptors (BP, MF, CC).

**Properties:** Asymmetric, non-transitive.

**Filters applied:**
- **Significant enrichments only** (`significant=True` from gProfiler) — proxy for experimentally supported annotations; removes IEA-dominated noise.
- **Depth ≥ 4** in GO DAG — terms at depth < 4 (e.g., `biological_process`, `metabolic process`) annotate thousands of proteins and become over-connected hub nodes that destroy discriminative signal in R-GCN message passing.

**Decision:** True IEA evidence code filtering requires per-gene-term annotation files (gene2go). The gProfiler `significant` flag is used as a practical proxy. Revisit with direct GO annotation files if more precision is needed.

---

### `isAGO` — GOTerm → GOTerm (is_a hierarchy)
**Inverse:** `hasSubclassOfGO` — structural only, not stored in TSVs

Encodes the subsumption hierarchy of the GO DAG. Enables propagation of biological meaning from specific annotated terms to more general parent concepts.

**Properties:** Asymmetric, **transitive** (if A is_a B and B is_a C → A is_a C; standard GO annotation propagation rule), non-symmetric.

**Over-smoothing mitigation:** Depth < 4 terms are excluded upstream, so the traversal never reaches root-adjacent terms.

---

### `partOfGO` — GOTerm → GOTerm (part_of)
**Inverse:** `hasPartGO` — structural only, not stored in TSVs

Mereological part-whole relationship within the GO DAG; important for cellular component and biological process hierarchies.

**Properties:** Asymmetric, **transitive**, non-symmetric.

**Decision:** Kept separate from `isAGO`. Can be merged into a single `go_parent` relation type if training cohort < 500 patients to reduce R-GCN relation-specific transformation matrices.

---

### `regulatesGO` — GOTerm → GOTerm
**Inverse:** `regulatedByGO` — structural only, not stored in TSVs

Regulatory relationships between biological processes in GO. Relevant for upstream/downstream signaling cascades (e.g., NF-κB regulation of cytokine production).

**Properties:** Asymmetric, **non-transitive**, non-symmetric.

**Decision:** `positively_regulates` and `negatively_regulates` are **completely excluded** from the OWL. They are GO sub-relations of `regulates` but produce very sparse triples that harm R-GCN training (too few examples per relation type). The parent relation `regulates → regulatesGO` already captures the regulatory semantics at the appropriate granularity. Any such triple encountered during GO DAG traversal is silently dropped in `_link_go_to_parent` (see `utils/proteins.py`).

---

### `memberOfPathway` — Protein → Event (Pathway)
**Inverse:** `pathwayContainsGeneProduct` — structural only, not stored in TSVs

Links a protein to the Reactome pathways in which it participates. Populated directly from gProfiler REAC enrichment results.

**Properties:** Asymmetric, non-transitive, non-symmetric.

**Filters applied:**
- **`significant=True`** — pathway statistically enriched in the query gene set.
- **`term_size ≤ 500`** — excludes overly generic pathways (e.g., "Metabolism" with 1500+ genes) that become super-hub nodes. Specific pathways like Cytokine Signaling, Complement Cascade, and Coagulation are the discriminative ones for sepsis vs. ARDS.

**Decision:** Previously Protein→Pathway links went through Reaction nodes. Reactions were removed (over-smoothing risk), so direct gProfiler REAC mapping was enabled to restore this critical 2-hop path: Patient → expressesGeneProduct → Protein → memberOfPathway → Pathway.

---

### `isAPathway` — Event → Event (pathway hierarchy)
**Inverse:** `hasSubpathway` — structural only, not stored in TSVs

Encodes the Reactome hierarchical decomposition from top-level pathways to sub-pathways. Populated from Reactome ancestor traversal API.

**Properties:** Asymmetric, **transitive**, non-symmetric.

Populated by querying the Reactome ancestor traversal API (`/ContentService/data/event/{id}/ancestors`) for each pathway in `pathways_instances`. Parent pathway instances are created on-the-fly and linked via `isAPathway`.

---

### `hasPhysicalInteractionWith` — Protein ↔ Protein
**No inverse** (symmetric — self-inverse)

Experimentally validated direct physical contact between proteins (co-complex, binding, affinity). Sourced exclusively from BioGRID.

**Properties:** **Symmetric**, non-transitive.

**Edge weight:** Always `1.0` (uniform).

**Decision — BioGRID does not provide a confidence score:**
BioGRID provides a catalogue of experimentally reported interactions with the type of experiment, but does not compute an integrated confidence score comparable to STRING's combined_score. The `Score` field in the BioGRID API response is `-` for the vast majority of physical interactions (qualitative assays: co-IP, affinity-MS, co-fractionation) and an unnormalized numeric value for rare quantitative experiments — neither is comparable across entries or to STRING's [0,1] probability scale.

Assigning weight `1.0` represents "this interaction has been experimentally confirmed to exist." This is semantically correct for binary existence data. The RGCNW model learns a relation-specific scale parameter `mean_scale[hasPhysicalInteractionWith]` that calibrates the global contribution of BioGRID edges relative to other relation types — no within-relation score variation is needed for this calibration to work.

**Filters applied:**
- BioGRID `Experimental System Type = physical` only — excludes genetic interactions (synthetic lethality, epistasis). Genetic interactions reflect gene-level functional relationships, not direct protein contact.

**Decision:** BioGRID is preferred over STRING experimental channel for physical interactions because BioGRID curates evidence types more explicitly (affinity-MS, co-IP, co-fractionation), and keeping them as a separate relation from STRING functional interactions maintains semantic separation between physical binding and functional co-regulation.

---

### `hasFunctionalInteractionWith` — Protein ↔ Protein
**No inverse** (symmetric — self-inverse)

Functional co-regulation and co-occurrence between proteins. Sourced from STRING.

**Properties:** **Symmetric**, non-transitive. Full score breakdown stored: `hasScoreInteraction` (combined), `hasnscore`, `hasfscore`, `haspscore`, `hasascore`, `hasescore`, `hasdscore`, `hastscore`.

**Filters applied:**
- `combined_score ≥ 0.7` (700/1000) — high confidence threshold.
- `nscore + fscore + ascore > 0` — requires at least some functional channel signal (coexpression, neighborhood, or fusion). Excludes interactions whose evidence is purely experimental (physical), keeping semantic separation from `hasPhysicalInteractionWith`.

**Decision:** STRING combined score used because it represents a probabilistically integrated evidence score. Individual channel scores stored as edge features so the R-GCN can learn channel-specific weights during training.

---

## Structural Inverse Edges at Model Load

### Motivation

Knowledge graph link prediction benchmarks require that inverse relations be handled carefully to avoid **data leakage**. The canonical example is FB15k: Bordes et al. (2013) showed that ~89% of test triples had a near-inverse in the training set, allowing models to achieve inflated scores by simply detecting the inverse relation rather than learning semantic structure. FB15k-237 was created specifically to remove near-inverse pairs, yielding a harder and more realistic benchmark.

The same issue applies here. If `(PatientA, expressesGeneProduct, ProteinX)` is in the test set and `(ProteinX, expressedIn, PatientA)` is in the training set, a model can trivially score the test triple by learning "detect the inverse of `expressedIn`." Evaluation metrics (MRR, Hits@K) would reflect inverse detection rather than genuine relational reasoning.

### Architecture Decision

**Canonical relations only are stored in TSV files.** Inverse edges are never materialized in graph files on disk. They are added dynamically at model load time (`models.py`), after the train/val/test split has been established.

| Storage layer | What is stored |
|---|---|
| TSV files on disk | Canonical direction only (`expressesGeneProduct`, `annotatedWithGO`, `memberOfPathway`, etc.) |
| `relations.tsv` `id` column | IDs 0 … N−1 (canonical only) |
| `relations.tsv` `symmetric` column | `1` for PPI relations, `0` for asymmetric relations |
| Runtime (model load) | Asymmetric inverse edges added in memory; `_inv` relation IDs assigned as N … N+K−1 |

### Symmetric vs Asymmetric Relations

Symmetric relations (PPI) are **self-inverse**: `(A, hasFunctionalInteractionWith, B)` carries the same meaning as `(B, hasFunctionalInteractionWith, A)`. Creating a formal `_inv` relation for these would be semantically redundant and wasteful of R-GCN's relation-specific weight matrices. Instead, both directions are written directly into the TSV (symmetry closure in `augment_training`).

Asymmetric relations have a distinct semantic inverse that is needed for message passing: proteins must be able to send signals back to patients, GO terms must be reachable from proteins, etc. These inverses are added structurally at load time.

| Relation | Direction stored in TSV | Symmetric? | `_inv` added at load? |
|---|---|---|---|
| `expressesGeneProduct` | Patient → Protein | No | Yes → `expressedIn` |
| `annotatedWithGO` | Protein → GOTerm | No | Yes → `goAnnotationOf` |
| `isAGO` | Specific → General | No | Yes → `hasSubclassOfGO` |
| `partOfGO` | Part → Whole | No | Yes → `hasPartGO` |
| `regulatesGO` | Regulator → Target | No | Yes → `regulatedByGO` |
| `memberOfPathway` | Protein → Pathway | No | Yes → `pathwayContainsGeneProduct` |
| `isAPathway` | Sub → Parent | No | Yes → `hasSubpathway` |
| `hasPhysicalInteractionWith` | Both (symmetric closure) | Yes | No |
| `hasFunctionalInteractionWith` | Both (symmetric closure) | Yes | No |

**Total relations for enriched+aug:** 9 canonical + 7 asymmetric inverses = **16 relations**. `N_BASES=8` in the RGCN basis decomposition is set to half this value.

### Task-Aware Inverse Assignment

The inverse-adding logic is task-aware to prevent LP leakage:

**Patient classification:** All three splits (train, val, test) receive inverse edges. Val/test patient nodes arrive at inference time with `expressesGeneProduct` edges; without `expressedIn_inv`, protein nodes could not propagate messages back to these patients. No LP leakage risk here because patient classification does not evaluate whether edges exist.

**Link prediction:** Only `train_triplets` receive inverse edges. Val and test triplets are evaluation queries — adding their inverses to the training graph would constitute direct leakage (the model sees `(B, r_inv, A)` during training, then must score `(A, r, B)` at test time). Code in `models.py`:

```python
train_triplets, train_conf = _add_inverse_edges(train_triplets, train_conf)
if is_classification:
    valid_triplets, valid_conf = _add_inverse_edges(valid_triplets, valid_conf)
    test_triplets,  test_conf  = _add_inverse_edges(test_triplets,  test_conf)
# LP: val/test are evaluation queries — inverses must NOT be added
```

### Why Not Store Inverses in TSVs

1. **LP data leakage prevention**: as above — canonical-only TSVs make it structurally impossible for an inverse to appear in train when its canonical form is in val/test.
2. **Single source of truth**: graph files contain exactly the semantic facts from the OWL ontology; structural augmentation is clearly separated into the model layer.
3. **Matches RGCN paper convention**: Schlichtkrull et al. (2018) add inverse relations at model-load time (see their `load_data()` utility), not in the dataset files. This is the established standard for RGCN on LP benchmarks.
4. **No regen needed for relation count changes**: if the set of asymmetric relations changes, only `models.py` needs updating — no pipeline reruns.

### `symmetric` Column in `relations.tsv`

`prepare_graph.py:save_fold()` writes a `symmetric` column (integer 0/1) to `relations.tsv`. `models.py` reads this column to determine which relation IDs should receive an `_inv` counterpart. If the column is absent (older graph files), all relations are treated as asymmetric (conservative fallback: adds `_inv` for everything, which is suboptimal but not wrong for classification).

```python
_sym_col = _rel_df.get('symmetric', _pd.Series(0, index=_rel_df.index))
_symmetric_rel_ids = set(_rel_df.loc[_sym_col.astype(bool), 'id'].tolist())
_asymmetric_rel_ids = [rid for rid in range(num_original_relations)
                       if rid not in _symmetric_rel_ids]
```

---

## Excluded Elements

| Element | Reason |
|---|---|
| `Reaction` class | Over-smoothing from super-hubs (ATP, ubiquitin); ~13,000 nodes; Pathway level sufficient for classification |
| `hasModification` | Requires phosphoproteomics/PTM data not available from RNA-seq |
| `hasGeneticInteractionWith` | No canonical continuous weight from BioGRID; less biologically relevant for patient inflammatory state classification |
| `positivelyRegulatesGO` / `negativelyRegulatesGO` | Merged into `regulatesGO` to reduce relation count |
| `occursInGO` | Minor GO relation type; excluded to reduce relation count |
| `Dataset` node | Not yet implemented — single-dataset processing means batch correction is currently handled implicitly by per-dataset log2FC |

---

## Key Message-Passing Paths

| Path | Hops | Critical |
|---|---|---|
| Patient → `expressesGeneProduct` → Protein → `annotatedWithGO` → GOTerm | 2 | Yes |
| Patient → `expressesGeneProduct` → Protein → `memberOfPathway` → Pathway | 2 | Yes |
| Patient → `expressesGeneProduct` → Protein → `hasPhysicalInteractionWith` → Protein | 2 | Yes |
| Protein → `annotatedWithGO` → GOTerm → `isAGO` → GOTerm (parent) | 2 | Indirect |
| Protein → `memberOfPathway` → Pathway → `isAPathway` → Pathway (parent) | 2 | Indirect |

---

## Configurable Parameters

All filter thresholds are exposed as optional CLI arguments in `buildontology.py` (defaults reflect current methodology choices):

| CLI argument | Default | Description |
|---|---|---|
| `--variance-percentile` | `75` | Percentile threshold for variance-based gene selection. Keeps probes with variance ≥ this percentile across all samples. 75 = top 25% most variable. No labels used. |
| `--expr-activity-percentile` | `10` | Gene-wise percentile threshold for expression edge sparsification. Removes patient-protein edges in the bottom N% of each gene's expression distribution. Creates patient-specific topologies. Set 0 to disable. |
| `--go-depth-min` | `4` | Minimum depth of a GO term in the DAG to be included. Shallower terms (root-adjacent) annotate thousands of proteins and create super-hub nodes causing over-smoothing. |
| `--pathway-max-size` | `500` | Maximum number of member genes a Reactome pathway may have. Larger pathways (e.g., "Metabolism") are too generic to provide discriminative signal. |
| `--string-threshold` | `0.7` | Minimum STRING combined score (range 0–1) for a functional interaction to be included. 0.7 = high confidence; lower values increase recall at the cost of noise. |

### Example — stricter filtering for smaller KG:
```bash
python buildontology.py \
  --datasets GSE57065 \
  --variance-percentile 90 \
  --go-depth-min 5 \
  --pathway-max-size 200 \
  --string-threshold 0.9
```

---

## Longitudinal Sample Handling

GEO datasets often contain multiple samples per patient (different timepoints). Including all timepoints of the same patient across train/val/test splits constitutes **patient-level information leakage**: the model would see different timepoints of the same individual in both training and evaluation sets, inflating performance estimates.

**Decision:** For longitudinal datasets, only the **representative timepoint** (typically admission / earliest measurement) is retained per patient before any split. One sample per patient is guaranteed. Non-patient controls (healthy volunteers) are always included regardless of timepoint structure.

Implemented in `utils/datasets.py:get_representative_sample_ids`, called in:
- `buildontology.py` — immediately after `sample_info` is built, before `--train-ids` filter.
- `prepare_data/create_splits.py:_load_geo` — before patient-level splits are computed.

The representative timepoint is not exposed as a CLI argument; it is a structural, dataset-level decision recorded in `DATASET_CONFIG` (see `utils/datasets.py`).

| Dataset | Longitudinal | Representative Timepoint | Strategy | Notes |
|---|---|---|---|---|
| GSE57065 | Yes | H00 (hour 0, admission) | Keep H00 per patient from `source_name_ch1` suffix | Controls: "Temoin" or "HV" prefix — always kept |
| GSE54514 | Yes | Day_1 (admission) | Keep Day_1 substring in `title` | Controls: title contains "healthy" — always kept |
| GSE65682 | Yes | t0 (ICU admission) | Group by `patient id` characteristic; keep t0 per patient | 802 samples → 306 patients. **VERIFY**: characteristic key `time point` assumed — check raw SOFT file if warning appears |
| GSE76293 | No | — | Exclude Part B (in vitro arm) via `study part: Part A` | Part B: 74 samples from 5 healthy donors under treatment conditions — not clinical patients |
| GSE40012 | Yes | Day_1 (admission) | Keep Day_1 substring in `title` | Controls: title contains "healthy" — always kept |

---

## Baseline Classifiers (Gene-Expression Only)

`baseline_classifier.py` trains four classical/neural models **directly on raw gene expression features** (no graph) using the exact same train/val/test splits. Used to validate that the KG adds value over a graph-free approach.

### Models

| ID | Model | Purpose in paper |
|---|---|---|
| `LR` | Logistic Regression (L2) | Simplest linear baseline |
| `RF` | Random Forest (200 trees) | Strong non-linear baseline; common in sepsis genomics literature |
| `SVM` | SVM with RBF kernel | Classic high-dimensional benchmark |
| `MLP` | Multi-Layer Perceptron (512→256→128) | **Key comparison**: same neural family as R-GCN but no graph structure |

The MLP vs R-GCN comparison is the primary ablation: both are neural networks trained on the same patients; the only difference is access to the knowledge graph.

### Feature pre-processing (matches pipeline)

1. Load raw probe expression from split TSV files.
2. Compute per-probe variance on **training samples only**.
3. Keep probes above `--variance-percentile` threshold (default 75 → top 25% most variable).
4. Apply the same probe selection to val and test — no leakage.
5. `StandardScaler` fitted on training data only.

### Usage

```bash
# All four models, 5-fold CV (must match --variance-percentile used in run_pipeline.py):
python baseline_classifier.py \
  --dataset GSE40012 \
  --splits-dir splits/ \
  --n-folds 5 \
  --pca-components 150

python baseline_classifier.py \
  --dataset GSE76293 \
  --splits-dir splits/ \
  --n-folds 5 \

python baseline_classifier.py \
  --dataset GSE54514 \
  --splits-dir splits/ \
  --n-folds 5
 # --variance-percentile 75 default in other split

# Specific models only:
python baseline_classifier.py --dataset GSE57065 --splits-dir splits/ --models LR MLP

# Single split (no CV):
python baseline_classifier.py --dataset GSE57065 --splits-dir splits/ --no-cv

# Multiple datasets (run separately):
for ds in GSE57065 GSE54514 GSE40012; do
  python baseline_classifier.py --dataset $ds --splits-dir splits/ --n-folds 5
done
```
sbatch run_final_GSE54514.sh
sbatch run_final_GSE76293.sh
sbatch run_final_GSE40012.sh
sbatch run_baselines_GSE54514.sh
sbatch run_baselines_GSE545142.sh
sbatch run_baselines_GSE545143.sh
sbatch run_baselines_GSE76293.sh
sbatch run_baselines_GSE762932.sh
sbatch run_baselines_GSE762933.sh
sbatch run_baselines_GSE40012.sh
sbatch run_baselines_GSE400122.sh
sbatch run_baselines_GSE400123.sh

python baseline_classifier.py \
  --dataset GSE49454 \
  --splits-dir splits/ \
  --n-folds 5

python run_pipeline.py \
  --datasets GSE65682 \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --augment --val-ratio 0.15 --test-ratio 0.15 \
  --node-embeddings


python run_pipeline.py \
  --datasets GSE65391 \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --augment --val-ratio 0.15 --test-ratio 0.15 \
  --node-embeddings

python run_pipeline.py \
  --datasets GSE49454 \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --augment --val-ratio 0.15 --test-ratio 0.15 \
  --node-embeddings

python run_pipeline.py \
  --datasets GSE49454 GSE66099 GSE95233  \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --augment --val-ratio 0.15 --test-ratio 0.15 \
  --node-embeddings

  python run_pipeline.py \
  --datasets  GSE66099   \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --augment --val-ratio 0.15 --test-ratio 0.15 \
  --node-embeddings


  python run_pipeline.py \
  --datasets GSE95233  \
  --tasks patient-classification \
  --cross-validation --n-folds 5 \
  --augment --val-ratio 0.15 --test-ratio 0.15 \
  --node-embeddings

### Output

```
results/baselines/{dataset}/
  LR_results.json          per-fold metrics (accuracy, F1-macro, AUC-ROC) + mean ± std
  RF_results.json
  SVM_results.json
  MLP_results.json
  comparison_summary.json  all models side-by-side
```

### Prerequisites

`train_expression.tsv` must exist in each fold directory. It is generated automatically by `create_patient_splits.py` (re-run splits if missing from older runs).

---

## Transductive vs Inductive Learning

### Definitions

**Transductive:** The model sees all nodes (including val/test) during training — their graph structure is visible even if their labels are not. Standard GNN setting. Val/test patients must be present in the training graph.

**Inductive:** Val/test nodes are completely unseen during training — they are added to the graph only at inference time with their own edges. Requires the model to generalize to new nodes based on features and local structure, not memorized node identity.

### Why inductive matters here

Patient classification is inherently inductive: in clinical deployment a new patient arrives with their expression profile and must be classified without retraining the model. Using a transductive setup inflates evaluation estimates because the model sees the graph neighbourhood of val/test patients during training.

### How it works in message-passing GNNs (R-GCN, EGAT, WSGAT)

These models represent nodes **by features, not by ID**. There is no `nn.Embedding(num_nodes, dim)` lookup — embeddings are computed by aggregating neighbour features through learned weight matrices. This means:

- A new patient node arrives with its expression edges (→ protein nodes already embedded from training).
- The model applies the same learned aggregation function `f(h_i, h_j)` to compute the new node's embedding.
- For GAT variants, attention coefficients `α_ij = softmax(LeakyReLU(aᵀ[Wh_i ∥ Wh_j]))` depend only on node feature vectors, not IDs — they generalize to unseen nodes.
- No retraining required.

### Implementation (three-graph approach)

To avoid leakage while enabling inductive evaluation, three separate graphs are built per fold:

| Graph | Edges included | Used for |
|---|---|---|
| `train_graph` | training patient edges only | forward pass during training |
| `val_graph` | train + val patient inference edges | embedding val patients at eval time |
| `test_graph` | train + test patient inference edges | embedding test patients at test time |

Val/test patient inference edges are created by `prepare_graph.py` using the `probe_to_protein` mapping saved by `buildontology.py` and the raw expression files from the splits.

### Requirements for inductive inference

1. **Node features, not IDs**: model must not use positional `nn.Embedding`. R-GCN, EGAT, and WSGAT satisfy this.
2. **Initial node embeddings**: val/test patients need a starting feature vector. Provided by `node_initial_embeddings.pt` (from `prepare_node_attributes.py`) or implicitly through expression edges if embeddings are zero-initialized.
3. **Inference edges**: val/test patients must have at least some edges into the training graph (expression → protein links). Patients with zero expression edges above the variance threshold get zero embeddings and are effectively unclassifiable.
4. **No label leakage**: `hasDiseaseStatus` is excluded from node attributes and never placed in the graph — it lives only in the labels files.

### Ontology scope is fixed at training time (by design)

A critical theoretical question: when a test patient is added inductively, should new protein nodes — and their ontological context (GO terms, pathways, PPIs) — be added to the graph?

**No. The graph backbone is fixed at training time. This is correct, not a limitation.**

The OWL is built with `--train-ids`, which means:
- Protein nodes: only proteins encoded by high-variance genes **in training patients**
- GO annotations, Reactome pathways, STRING/BioGRID interactions: only for those training proteins
- The `probe_to_protein` mapping saved by `buildontology.py` encodes exactly this selection

When a test patient is added at inference time, their expression edges can only activate connections to proteins **that already exist in the training graph**. If a gene was not selected by variance filtering on training data, it has no protein node and is simply ignored — identical to dropping a feature in tabular ML that was excluded during training feature selection.

**What would be a theoretical error:**

| Action | Why wrong |
|---|---|
| Adding new protein nodes from test expression | Test set influences the input feature space — structural leakage |
| Adding GO/Pathway/PPI context for those new proteins | Graph topology changes based on test data |
| Re-running variance filtering including test patients | Label-independent but still uses test distribution to select features |

**The correct distinction:**

| Knowledge type | Use at test time? | Reason |
|---|---|---|
| GO annotations, Reactome, STRING, BioGRID | ✅ Already in graph | Biological prior knowledge, not derived from any patient |
| Which protein nodes exist | ✅ Fixed from training | Selected by training variance filtering |
| New proteins activated only by test patients | ❌ Never added | Would be feature selection leakage |

This mirrors the standard inductive GNN contract: the graph backbone (all biological nodes and their relations) is the **fixed world representation** learned during training. New nodes (patients) arrive and connect to this fixed world — they do not extend it.

---

### Plan

Inductive patient classification will be evaluated for:
- **R-GCN** — relational message passing, one weight matrix per relation type
- **EGAT** — edge-featured graph attention, attention weighted by edge features (expression values, STRING scores)
- **WSGAT** — weighted/signed graph attention, incorporates signed edge semantics

All three models share the same three-graph pipeline and the same split files. Results will be compared against the expression-only baselines (LR, RF, SVM, MLP) to quantify the contribution of the biological knowledge graph.

---

## Open Gaps vs. Recommendations

| Gap | Impact |
|---|---|
| `isAPathway` populated from Reactome API (resolved) | — |
| No `Dataset` node / `derived_from_dataset` | Medium — no batch effect tracking in the graph |
| No batch correction (ComBat-seq / limma) | Medium — cross-dataset edge weights not comparable |
| GO evidence code filtering is approximate (significant proxy, not IEA exclusion) | Low-Medium |
| Binary DE flag not stored as separate edge feature | Low |


# Execute experiments

rm -f output/*.pth
# ── Finals: sin dependencias ────────────────────────────────────────────────
sbatch run_final_GSE65682.sh
sbatch run_final_GSE65391.sh
sbatch run_final_GSE40012.sh
sbatch run_final_GSE54514.sh

# ── GSE65682 baselines (paralelo, retry si falla) ───────────────────────────
J_54514_1=$(sbatch run_baselines_GSE54514.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_54514_1 run_baselines_GSE54514.sh

J_54514_2=$(sbatch run_baselines_GSE545142.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_54514_2 run_baselines_GSE545142.sh

J_54514_3=$(sbatch run_baselines_GSE545143.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_54514_3 run_baselines_GSE545143.sh


J_65682_1=$(sbatch run_baselines_GSE65682.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_65682_1 run_baselines_GSE65682.sh

J_65682_2=$(sbatch run_baselines_GSE656822.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_65682_2 run_baselines_GSE656822.sh

J_65682_3=$(sbatch run_baselines_GSE656823.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_65682_3 run_baselines_GSE656823.sh

# ── GSE65391 baselines (paralelo, retry si falla) ───────────────────────────
J_65391_1=$(sbatch run_baselines_GSE65391.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_65391_1 run_baselines_GSE65391.sh

J_65391_2=$(sbatch run_baselines_GSE653912.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_65391_2 run_baselines_GSE653912.sh

J_65391_3=$(sbatch run_baselines_GSE653913.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_65391_3 run_baselines_GSE653913.sh

# ── GSE40012 baselines (paralelo, retry si falla) ───────────────────────────
J_40012_1=$(sbatch run_baselines_GSE40012.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_40012_1 run_baselines_GSE40012.sh

J_40012_2=$(sbatch run_baselines_GSE400122.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_40012_2 run_baselines_GSE400122.sh

J_40012_3=$(sbatch run_baselines_GSE400123.sh | awk '{print $NF}')
sbatch --dependency=afternotok:$J_40012_3 run_baselines_GSE400123.sh

# Agregate explantions

python aggregate_explanations.py \
    --exp-dir results/gnn/final_rgcnw_pca/explanations \
    --out-dir results/gnn/final_rgcnw_pca/aggregations \
    --top-k 20



# Validation literature

Validación con LLM / literatura
Opción A — LLM como juez biológico:
Tomas los top-20 GO terms / pathways por clase y le preguntas a un LLM (Claude/GPT-4) con contexto de la enfermedad:


"These GO terms were identified as most important for classifying sepsis patients 
vs controls in a transcriptomic knowledge graph model:
[lista de GO terms con nombres]

Are these biologically plausible for sepsis? Cite known mechanisms."
Esto funciona bien para enfermedades bien estudiadas como sepsis o SLE. El LLM puede cruzar contra conocimiento general de la literatura.

Opción B — RAG con PubMed:
Más riguroso: recuperar abstracts de PubMed para cada GO term + enfermedad, y verificar co-ocurrencia. Hay APIs de PubMed (E-utilities) que permiten esto programáticamente.

Opción C — GSEA / ORA clásico como ground truth:
Tomar los genes top-ranked por importancia → correr Overrepresentation Analysis contra MSigDB o KEGG → comparar si los pathways que el modelo encuentra coinciden con los que emerge de ORA estándar. Esto no necesita LLM y tiene p-values.

Opción D — Cross-validación con papers de benchmark:
Para sepsis hay gene signatures publicadas (e.g. SRS1/SRS2 de Davenport 2016, o FAIM3/PLAC8). Verificar si los genes importantes del modelo aparecen en esas firmas.




