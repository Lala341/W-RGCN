import warnings
import gc
import argparse
from pathlib import Path

import pandas as pd
from owlready2 import *

from utils.datasets import (
    create_dataset_instance,
    extract_metadata,
    extract_sample_status,
    load_geo_data,
    create_only_sample_instances,
    get_representative_sample_ids,
)
from utils.events import create_ancestor_events_instances, create_protein_pathway_instances
from utils.genes import (
    create_expression_data,
    filter_high_variance_genes,
    link_protein_expressions_by_values,
    map_probes_to_genes,
)
from utils.goterms import get_go_annotations, load_ontologies
from utils.proteins import (
    get_functional_protein_interactionsv2,
    get_biogrid_interactions,
    create_protein_instances_with_go_links,
    create_protein_interaction_links,
)
from utils.stats import build_ontology_stats_df

warnings.filterwarnings("ignore")


def define_ontology_classes(onto):
    with onto:
        class PatientSample(Thing):
            pass

        class Protein(Thing):
            pass

        class Event(Thing):
            pass

        class isAGO(ObjectProperty):
            domain = [Thing]
            range = [Thing]

        class hasSubclassOfGO(ObjectProperty):
            domain = [Thing]
            range = [Thing]
            inverse_property = isAGO

        class partOfGO(ObjectProperty):
            domain = [Thing]
            range = [Thing]

        class hasPartGO(ObjectProperty):
            domain = [Thing]
            range = [Thing]

        class regulatesGO(ObjectProperty):
            domain = [Thing]
            range = [Thing]

        class regulatedByGO(ObjectProperty):
            domain = [Thing]
            range = [Thing]
            inverse_property = regulatesGO

        class annotatedWithGO(ObjectProperty):
            domain = [Protein]
            range = [Thing]

        class goAnnotationOf(ObjectProperty):
            domain = [Thing]
            range = [Protein]
            inverse_property = annotatedWithGO

        class hasInteractionWith(ObjectProperty):
            domain = [Thing]
            range = [Thing]

        class hasPhysicalInteractionWith(hasInteractionWith):
            domain = [Protein]
            range = [Protein]

        class hasFunctionalInteractionWith(hasInteractionWith):
            domain = [Protein]
            range = [Protein]

        class expressesGeneProduct(ObjectProperty):
            domain = [PatientSample]
            range = [Protein]

        class expressedIn(ObjectProperty):
            domain = [Protein]
            range = [PatientSample]
            inverse_property = expressesGeneProduct

        class isAPathway(ObjectProperty):
            domain = [Event]
            range = [Event]

        class hasSubpathway(ObjectProperty):
            domain = [Event]
            range = [Event]
            inverse_property = isAPathway

        class memberOfPathway(ObjectProperty):
            domain = [Protein]
            range = [Event]

        class pathwayContainsGeneProduct(ObjectProperty):
            domain = [Event]
            range = [Protein]
            inverse_property = memberOfPathway

        class hasExpressionValue(AnnotationProperty):

            pass

        class hasDiseaseStatus(AnnotationProperty):
            pass

        class hasGroupDay(AnnotationProperty):
            pass

        class hasGroupId(AnnotationProperty):
            pass

        class hasGender(AnnotationProperty):
            pass

        class hasAge(AnnotationProperty):
            pass

        class hasSeverity(AnnotationProperty):
            pass

        class hasSiteOfInfection(AnnotationProperty):
            pass

        class hasTissue(AnnotationProperty):
            pass

        class hasNeutrophilProportion(AnnotationProperty):
            pass

        class hasScoreInteraction(AnnotationProperty):
            pass


        class hasnscore(AnnotationProperty):
            pass

        class hasfscore(AnnotationProperty):
            pass

        class haspscore(AnnotationProperty):
            pass

        class hasascore(AnnotationProperty):
            pass

        class hasescore(AnnotationProperty):
            pass

        class hasdscore(AnnotationProperty):
            pass

        class hastscore(AnnotationProperty):
            pass

        class hasName(AnnotationProperty):
            pass

        class hasURI(AnnotationProperty):
            pass

        class hasUniprotID(AnnotationProperty):
            pass


def save_ontology(onto, filename):
    onto.save(file=filename)
    print(f"Ontology saved as {filename}")


def process_dataset(
    dataset,
    gpl_filepath,
    version="v2.10",
    go_depth_min=4,
    pathway_max_size=500,
    string_threshold=0.7,
    variance_percentile=75,
    expr_activity_percentile=10,
    train_ids=None,
    train_nodes=None,
):
    # -------------------------
    # Load ontologies and raw data
    # -------------------------
    onto = load_ontologies()
    gse, gpl_annotations = load_geo_data(dataset['filepath'], gpl_filepath, dataset['name'])
    probe_to_gene = map_probes_to_genes(gpl_annotations)
    sample_status = extract_sample_status(gse, dataset["name"])
    expression_data = create_expression_data(gse)
    sample_info = pd.DataFrame({"Sample": expression_data.index, "Status": sample_status})

    # -------------------------
    # Longitudinal deduplication / study-part filter
    # Must run BEFORE train_ids filter so representative sample selection is
    # dataset-level (not fold-level).
    # -------------------------
    rep_ids = get_representative_sample_ids(gse, dataset["name"])
    if rep_ids is not None:
        before_rep = len(sample_info)
        sample_info = sample_info[sample_info["Sample"].isin(rep_ids)].reset_index(drop=True)
        expression_data = expression_data[expression_data.index.isin(rep_ids)]
        print(f"  Representative sample filter: {before_rep} → {len(sample_info)} samples")

    # -------------------------
    # Snapshot all patient IDs (after rep-ids filter, before train_ids filter)
    # Used to save attributes for ALL patients — enables full inductive learning
    # where val/test patients get their feature rows in node_attributes.tsv.
    # -------------------------
    _all_sample_info = sample_info.copy()

    # -------------------------
    # Filter to training patients (patient-classification only)
    # Ensures variance is computed on training data only — no leakage.
    # -------------------------
    if train_ids is not None:
        train_ids_set = set(train_ids)
        sample_info = sample_info[sample_info["Sample"].isin(train_ids_set)].reset_index(drop=True)
        expression_data = expression_data[expression_data.index.isin(train_ids_set)]
        print(f"  Filtered to {len(sample_info)} training patients "
              f"(from {len(train_ids_set)} train IDs)")

    # -------------------------
    # Variance-based gene selection (unsupervised — no labels used)
    # Computed on training patients only when train_ids is provided.
    # -------------------------
    filtered_expression_data = filter_high_variance_genes(expression_data, variance_percentile)
    del expression_data
    gc.collect()

    # Long-format expression for expressesGeneProduct links
    groups_expresion = filtered_expression_data.reset_index().melt(
        id_vars='index', var_name='Gene', value_name='Expression'
    ).rename(columns={'index': 'Sample'})

    # -------------------------
    # Gene-wise activity threshold (percentile-based sparsification)
    # Retains only patient-gene edges where expression exceeds the gene's
    # own N-th percentile across all training samples.  This creates
    # patient-specific topologies: each patient connects only to the genes
    # that are genuinely active for that individual, making the unweighted
    # ablation (RGCN without edge weights) a meaningful structural baseline.
    #
    # A gene-wise threshold is used (not a global one) so that the filter is
    # invariant to data scale and normalization platform — the same percentile
    # rank is computed relative to each gene's own distribution.
    # Setting expr_activity_percentile=0 disables the filter entirely.
    # -------------------------
    if expr_activity_percentile > 0:
        gene_threshold = groups_expresion.groupby('Gene')['Expression'].transform(
            lambda x: x.quantile(expr_activity_percentile / 100.0)
        )
        before_filter = len(groups_expresion)
        groups_expresion = groups_expresion[
            groups_expresion['Expression'] > gene_threshold
        ].reset_index(drop=True)
        print(f"  Gene-wise activity filter (p{expr_activity_percentile}): "
              f"{before_filter} → {len(groups_expresion)} edges "
              f"({100 * len(groups_expresion) / before_filter:.1f}% kept)")

    # Map high-variance probes → Entrez gene IDs for GO/pathway annotation
    high_var_probes = set(filtered_expression_data.columns)
    selected_genes_df = probe_to_gene[probe_to_gene['ID'].isin(high_var_probes)].drop_duplicates('Entrez_Gene_ID').copy()
    selected_genes_df['Entrez_Gene_ID'] = selected_genes_df['Entrez_Gene_ID'].astype(str)
    selected_genes = selected_genes_df['Entrez_Gene_ID'].tolist()

    global probe_to_entrez
    probe_to_entrez = dict(zip(selected_genes_df['ID'], selected_genes_df['Entrez_Gene_ID']))
    del filtered_expression_data
    gc.collect()

    # -------------------------
    # Retrieve annotations
    # -------------------------
    go_results, protein_results, reactome_results = get_go_annotations(
        selected_genes, pathway_max_size=pathway_max_size
    )
    go_results = go_results.drop_duplicates('native')
    protein_results = protein_results.drop_duplicates('incoming')
    reactome_results = reactome_results.drop_duplicates('native')

    # -------------------------
    # Snapshot full biological node sets (before train_nodes filter)
    # Used to save attributes for ALL proteins and pathways — enables full
    # inductive learning where val/test biological nodes (in node-type-
    # classification) also get non-zero initial embeddings.
    # -------------------------
    _all_protein_results  = protein_results.copy()
    _all_reactome_results = reactome_results.copy()

    # -------------------------
    # Filter biological nodes to training set
    # (node-type-classification / link-prediction: some proteins/GO/pathways
    #  are held out as val/test nodes and must not appear in the training OWL)
    # -------------------------
    if train_nodes is not None:
        _ns = "http://purl.obolibrary.org/obo/go.owl#"
        # Extract training node names by type from URIs
        train_proteins  = {u.split("Protein_")[-1]
                           for u in train_nodes if "Protein_" in u}
        train_go_uris   = {u for u in train_nodes
                           if "/GO_" in u or "#GO_" in u}
        train_pathways  = {u.split("Event_")[-1]
                           for u in train_nodes if "Event_" in u}

        # ── Normalise GO/pathway IDs for gProfiler native-ID comparison ────────
        # train_go_uris come from OWL instance URIs, e.g.:
        #   "http://purl.obolibrary.org/obo/GO_0016773_instance"
        # go_results['native'] from gProfiler uses the short form:
        #   "GO:0016773"
        # The same mismatch applies to Reactome:
        #   train_pathways  → "R-HSA-12345"
        #   reactome_results['native'] → "REAC:R-HSA-12345"
        import re as _re
        def _go_uri_to_native(uri):
            m = _re.search(r'GO_(\d+)_instance$', uri)
            return f"GO:{m.group(1)}" if m else None
        train_go_native = {_go_uri_to_native(u) for u in train_go_uris} - {None}
        # Reactome: strip "REAC:" prefix from native IDs for comparison
        train_pathway_native = {f"REAC:{p}" for p in train_pathways}

        before_p = len(protein_results)
        protein_results = protein_results[
            protein_results['name'].isin(train_proteins)
        ].drop_duplicates('incoming')

        before_go = len(go_results)
        # go_results['native'] is gProfiler short ID: "GO:XXXXXXX"
        go_results = go_results[
            go_results['native'].isin(train_go_native)
        ].drop_duplicates('native')

        before_pw = len(reactome_results)
        # reactome_results['native'] is "REAC:R-HSA-XXXXX"
        reactome_results = reactome_results[
            reactome_results['native'].isin(train_pathway_native)
        ].drop_duplicates('native')

        print(f"  Filtered biological nodes to training set:")
        print(f"    Proteins: {before_p} → {len(protein_results)}")
        print(f"    GO terms: {before_go} → {len(go_results)}")
        print(f"    Pathways: {before_pw} → {len(reactome_results)}")

    proteins = protein_results['name'].tolist()
    biogrid_interactions = get_biogrid_interactions(proteins)
    stringdb_interactions = get_functional_protein_interactionsv2(proteins, threshold=string_threshold)

    # -------------------------
    # Ontology setup
    # -------------------------
    define_ontology_classes(onto)
    goterms_instances = {}
    protein_instances = {}
    pathways_instances = {}

    dataset_instance = create_dataset_instance(onto, dataset['name'])
    metadata = extract_metadata(gse)

    # -------------------------
    # Sample creation
    # -------------------------
    sample_instances = create_only_sample_instances(
        onto, dataset_instance, sample_info, metadata, dataset['name']
    )

    # -------------------------
    # Model building
    # Order matters: pathways_instances must be filled by
    # create_protein_pathway_instances BEFORE create_ancestor_events_instances
    # can traverse the Reactome hierarchy.
    # -------------------------
    create_protein_instances_with_go_links(
        onto, protein_results, go_results,
        protein_instances, goterms_instances,
        go_depth_min=go_depth_min
    )
    del go_results
    gc.collect()
    print("  [done] create_protein_instances_with_go_links")

    create_protein_interaction_links(
        onto, biogrid_interactions, stringdb_interactions, protein_instances, goterms_instances
    )
    del biogrid_interactions, stringdb_interactions
    gc.collect()
    print("  [done] create_protein_interaction_links")

    gene_to_protein = {
        row['incoming']: row['name']
        for _, row in protein_results.iterrows()
        if row['name'] != "None" and row['incoming'] is not None
    }

    create_protein_pathway_instances(
        onto, reactome_results, protein_instances, pathways_instances, gene_to_protein
    )
    del reactome_results
    gc.collect()
    print("  [done] create_protein_pathway_instances")

    # Must follow create_protein_pathway_instances so pathways_instances is populated
    if pathways_instances:
        create_ancestor_events_instances(onto, pathways_instances)
        print("  [done] create_ancestor_events_instances")

    link_protein_expressions_by_values(
        onto, sample_instances, groups_expresion,
        probe_to_entrez, gene_to_protein, protein_instances
    )
    print("  [done] link_protein_expressions_by_values")

    # -------------------------
    # Build probe → protein URI mapping for inference edge creation
    # (used by prepare_graph.py to add val/test patient edges)
    # -------------------------
    _ns = "http://purl.obolibrary.org/obo/go.owl#"
    probe_protein_rows = []
    for probe, entrez_id in probe_to_entrez.items():
        entrez_str = str(entrez_id)
        if entrez_str in gene_to_protein:
            prot_name = gene_to_protein[entrez_str]
            if prot_name in protein_instances:
                probe_protein_rows.append({
                    "probe_id":     probe,
                    "protein_name": prot_name,
                    "protein_uri":  f"{_ns}Protein_{prot_name}",
                })
    probe_protein_df = pd.DataFrame(probe_protein_rows)

    # -------------------------
    # Build all-node attribute table (for full inductive learning)
    # Covers all node types so that val/test nodes — in any task — get
    # non-zero initial embeddings via node_attributes.tsv.
    #
    # Patients  : demographic attrs (age, gender, …) — hasDiseaseStatus excluded
    # Proteins  : hasUniprotID (used by ProtBERT embedding step)
    # Pathways  : hasName (used by BioBERT embedding step)
    # GO terms  : hasName is never set in the OWL; zero-vector regardless
    #
    # Attribute URIs match those parse_owl() reads from the OWL so
    # prepare_graph.py can merge them transparently.
    # -------------------------
    all_node_attr_rows = []

    # ── Patients ─────────────────────────────────────────────────────────────
    _pat_attr_map = [
        ("gender",                f"{_ns}hasGender"),
        ("age (years)",           f"{_ns}hasAge"),
        ("age",                   f"{_ns}hasAge"),
        ("group_id",              f"{_ns}hasGroupId"),
        ("study part",            f"{_ns}hasGroupId"),
        ("severity (apacheii)",   f"{_ns}hasSeverity"),
        ("site of infection",     f"{_ns}hasSiteOfInfection"),
        ("tissue",                f"{_ns}hasTissue"),
        ("cell type",             f"{_ns}hasTissue"),
        ("group_day",             f"{_ns}hasGroupDay"),
        ("neutrophil proportion", f"{_ns}hasNeutrophilProportion"),
    ]
    for _, row in _all_sample_info.iterrows():
        gsm_name = row["Sample"]
        pat_uri  = f"{_ns}Sample_{gsm_name}"
        if gsm_name not in metadata:
            continue
        pat_meta = metadata[gsm_name]
        seen_uris: set = set()
        for raw_key, attr_uri in _pat_attr_map:
            if raw_key in pat_meta and attr_uri not in seen_uris:
                all_node_attr_rows.append({
                    "node_uri":  pat_uri,
                    "attribute": attr_uri,
                    "value":     pat_meta[raw_key],
                })
                seen_uris.add(attr_uri)

    # ── Proteins ──────────────────────────────────────────────────────────────
    for _, row in _all_protein_results.iterrows():
        prot_name = row.get("name", "")
        uniprot   = row.get("converted", "")
        if not prot_name or prot_name == "None" or not uniprot:
            continue
        all_node_attr_rows.append({
            "node_uri":  f"{_ns}Protein_{prot_name}",
            "attribute": f"{_ns}hasUniprotID",
            "value":     uniprot,
        })

    # ── Pathways (direct from gProfiler results — ancestor pathways via
    #    create_ancestor_events_instances are not captured here since they
    #    require the Reactome API call that happens during OWL construction) ──
    for _, row in _all_reactome_results.iterrows():
        native      = str(row.get("native", ""))
        pway_name   = str(row.get("name", ""))
        if not native or not pway_name:
            continue
        reactome_id = native.replace("REAC:", "")
        safe_id     = reactome_id.replace("-", "_")
        all_node_attr_rows.append({
            "node_uri":  f"{_ns}Event_{safe_id}",
            "attribute": f"{_ns}hasName",
            "value":     pway_name,
        })

    all_node_attrs_df = pd.DataFrame(
        all_node_attr_rows, columns=["node_uri", "attribute", "value"]
    )
    n_patients  = all_node_attrs_df[all_node_attrs_df["node_uri"].str.contains("Sample_")]["node_uri"].nunique() if not all_node_attrs_df.empty else 0
    n_proteins  = all_node_attrs_df[all_node_attrs_df["node_uri"].str.contains("Protein_")]["node_uri"].nunique() if not all_node_attrs_df.empty else 0
    n_pathways  = all_node_attrs_df[all_node_attrs_df["node_uri"].str.contains("Event_")]["node_uri"].nunique() if not all_node_attrs_df.empty else 0
    print(f"  All-node attribute rows: {len(all_node_attrs_df)} "
          f"(patients={n_patients}, proteins={n_proteins}, pathways={n_pathways})")

    return onto, probe_protein_df, all_node_attrs_df


def main():
    parser = argparse.ArgumentParser(description="Process dataset and generate ontology.")
    parser.add_argument('--datasets', nargs='+', required=True,
                        help="List of dataset names to process")
    parser.add_argument('--task',
                        choices=["patient-classification",
                                 "link-prediction",
                                 "node-type-classification"],
                        default="patient-classification",
                        help="Classification task. For patient-classification, "
                             "use --train-ids to build OWL with training patients only. "
                             "Default: patient-classification")
    parser.add_argument('--train-ids', default=None,
                        help="Path to train_patient_ids.txt from create_splits.py. "
                             "Filters OWL construction to training patients only; "
                             "variance filtering is also computed on training data only.")
    parser.add_argument('--train-nodes', default=None,
                        help="Path to train_nodes.txt from create_splits.py. "
                             "Used for node-type-classification and link-prediction: "
                             "filters proteins, GO terms, and pathways to only those "
                             "in the training node set. Use together with --train-ids.")
    parser.add_argument('--fold-id', default=None,
                        help="Fold identifier (e.g. 0, 1, 2…) appended to output filenames. "
                             "Use when building per-fold OWLs for cross-validation.")
    parser.add_argument('--version', type=str, default="v2.11",
                        help="Version string for output naming. Default: 'v2.11'")
    parser.add_argument('--go-depth-min', type=int, default=4,
                        help="Minimum GO term depth to include. Default: 4")
    parser.add_argument('--pathway-max-size', type=int, default=500,
                        help="Maximum Reactome pathway size. Default: 500")
    parser.add_argument('--string-threshold', type=float, default=0.7,
                        help="Minimum STRING combined score. Default: 0.7")
    parser.add_argument('--variance-percentile', type=int, default=75,
                        help="Percentile threshold for variance-based gene selection. "
                             "Default: 75 (top 25%% most variable probes)")
    parser.add_argument('--expr-activity-percentile', type=int, default=10,
                        help="Gene-wise percentile threshold for expression edge sparsification. "
                             "A patient-protein edge is kept only if the patient's expression "
                             "for that gene exceeds this percentile of the gene's training "
                             "distribution. Creates patient-specific topologies without assuming "
                             "a fixed data scale or normalization. "
                             "Default: 10 (remove bottom decile). Set 0 to disable.")
    parser.add_argument('--output-dir', default='output',
                        help="Directory for OWL, stats, and probe-to-protein files "
                             "(default: output). Created automatically if absent.")

    args = parser.parse_args()

    if args.task == "patient-classification" and args.train_ids is None:
        print("Warning: --task patient-classification without --train-ids builds the OWL "
              "with all patients. Variance filtering will use all samples. "
              "Run create_splits.py first and pass --train-ids to avoid leakage.")

    possible_datasets = [
        {"name": "GSE57065", "filepath": "data/GSE57065_family.soft.gz", "gpl": "data/GPL570.txt"},
        {"name": "GSE54514", "filepath": "data/GSE54514_family.soft.gz", "gpl": "data/GPL6947-13512.txt"},
        {"name": "GSE65682", "filepath": "data/GSE65682_family.soft.gz", "gpl": "data/GPL13667-15572.txt"},
        {"name": "GSE76293", "filepath": "data/GSE76293_family.soft.gz", "gpl": "data/GPL570-55999.txt"},
        {"name": "GSE40012", "filepath": "data/GSE40012_family.soft.gz", "gpl": "data/GPL6947-13512.txt"},
        # New datasets
        {"name": "GSE66099", "filepath": "data/GSE66099_family.soft.gz", "gpl": "data/GPL570.txt"},
        {"name": "GSE95233", "filepath": "data/GSE95233_family.soft.gz", "gpl": "data/GPL570.txt"},
        {"name": "GSE49454", "filepath": "data/GSE49454_family.soft.gz", "gpl": "data/GPL10558.txt"},
        {"name": "GSE65391", "filepath": "data/GSE65391_family.soft.gz", "gpl": "data/GPL10558-50081.txt"},
    ]

    datasets_name = args.datasets
    datasets = [i for i in possible_datasets if i["name"] in datasets_name]
    if not datasets:
        print(f"No matching datasets found for names: {datasets_name}")
        return

    # Load train IDs (patient-level) if provided
    train_ids = None
    if args.train_ids:
        with open(args.train_ids) as f:
            train_ids = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(train_ids)} training patient IDs from {args.train_ids}")

    # Load train nodes (all node types) if provided
    train_nodes = None
    if args.train_nodes:
        with open(args.train_nodes) as f:
            train_nodes = [line.strip() for line in f if line.strip()]
        print(f"Loaded {len(train_nodes)} training node URIs from {args.train_nodes}")

    onto = None
    probe_protein_df = None
    all_node_attrs_df = None
    for dataset in datasets:
        onto, probe_protein_df, all_node_attrs_df = process_dataset(
            dataset,
            dataset["gpl"],
            version=args.version,
            go_depth_min=args.go_depth_min,
            pathway_max_size=args.pathway_max_size,
            string_threshold=args.string_threshold,
            variance_percentile=args.variance_percentile,
            expr_activity_percentile=args.expr_activity_percentile,
            train_ids=train_ids,
            train_nodes=train_nodes,
        )

    # Build output filename.
    # Hyperparameters that affect KG structure are encoded in the name so that
    # runs with different values never overwrite each other.
    #   vp  = variance_percentile  (gene selection threshold)
    #   gd  = go_depth_min         (GO term depth filter)
    #   pm  = pathway_max_size     (Reactome pathway size cap)
    #   st  = string_threshold     (STRING score, dot removed: 0.7 → 07)
    fold_suffix = f"_fold_{args.fold_id}" if args.fold_id is not None else ""
    st_str = str(args.string_threshold).replace(".", "")
    _task_abbr = {"patient-classification": "pc", "link-prediction": "lp",
                  "node-type-classification": "ntc"}
    task_tag = _task_abbr.get(args.task, args.task)
    name_file = (
        f"{'_'.join(datasets_name)}"
        f"_{task_tag}"
        f"_vp{args.variance_percentile}"
        f"_ep{args.expr_activity_percentile}"
        f"_gd{args.go_depth_min}"
        f"_pm{args.pathway_max_size}"
        f"_st{st_str}"
        f"_{args.version}"
        f"{fold_suffix}"
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stats_df = build_ontology_stats_df(onto)
    print("\n--- Ontology Statistics ---")
    print(stats_df)
    stats_df.to_csv(out_dir / f"{name_file}_stats.csv", index=False, sep=';')

    print("\n--- Save ontology ---")
    save_ontology(onto, str(out_dir / f"{name_file}.owl"))

    # Save probe → protein URI mapping (needed by prepare_graph.py for inference edges)
    if probe_protein_df is not None and not probe_protein_df.empty:
        ptp_path = out_dir / f"{name_file}_probe_to_protein.tsv"
        probe_protein_df.to_csv(ptp_path, sep="\t", index=False)
        print(f"Probe→protein mapping saved → {ptp_path}  "
              f"({len(probe_protein_df)} entries)")

    # Save all-node attributes (needed by prepare_graph.py for full inductive learning)
    if all_node_attrs_df is not None and not all_node_attrs_df.empty:
        ana_path = out_dir / f"{name_file}_all_node_attrs.tsv"
        all_node_attrs_df.to_csv(ana_path, sep="\t", index=False)
        print(f"All-node attrs saved      → {ana_path}  "
              f"({len(all_node_attrs_df)} rows, "
              f"{all_node_attrs_df['node_uri'].nunique()} unique nodes)")


if __name__ == "__main__":
    main()
