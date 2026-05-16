#!/usr/bin/env python3
"""
prepare_node_attributes.py — Generate initial node embeddings for all folds.

Reads `graph/entities.tsv` and `attributes/node_attributes.tsv` from one or
more fold directories (produced by prepare_graph.py) and writes
`embeddings/node_initial_embeddings.pt`  — a float32 tensor of shape
[num_nodes, TARGET_DIM].

Embedding strategy (by node type, detected from URI)
------------------------------------------------------
  Protein  → ProtBERT (1024-dim) via local FASTA or UniProt API (batch fetch)
  GO / Pathway → BioBERT (768-dim) over `hasName` attribute, zero-padded to TARGET_DIM
  Sample (patient) → zeros (patient representation comes from gene expression
                     features loaded separately in models.py, not from the KG)

Local source files (place in sources/ to avoid API calls)
----------------------------------------------------------
  sources/uniprot_sprot.fasta.gz   — Swiss-Prot sequences; fallback to UniProt API
                                     Download: https://ftp.uniprot.org/pub/databases/uniprot/
                                               current_release/knowledgebase/complete/
                                               uniprot_sprot.fasta.gz

Shared URI-keyed cache
----------------------
  Protein and GO/Pathway embeddings are identical across all folds and
  enrichment versions.  A shared pickle cache (one file per model) is stored in
  `--cache-dir` so each URI is embedded once no matter how many folds exist.
  The cache is flushed to disk after every new batch so a crash does not lose
  previous work.

Usage
-----
  # Auto-discover all fold dirs under graphs_dir
  python prepare_data/prepare_node_attributes.py --graphs-dir graphs/

  # Single fold dir
  python prepare_data/prepare_node_attributes.py --fold-dir graphs/patient-classification/enriched/fold_0

  # Custom cache location and target dimension
  python prepare_data/prepare_node_attributes.py --graphs-dir graphs/ --cache-dir cache/ --target-dim 1024
"""

import argparse
import gzip
import os
import pickle
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import torch

# ── Namespace & attribute URIs ────────────────────────────────────────────────

_NS = "http://purl.obolibrary.org/obo/go.owl#"

TEXT_ATTR    = f"{_NS}hasName"
UNIPROT_ATTR = f"{_NS}hasUniprotID"


TARGET_DIM = 1024  # ProtBERT output dim; smaller vecs zero-padded to this

# ── Local source files ────────────────────────────────────────────────────────

_UNIPROT_FASTA = Path("sources/uniprot_sprot.fasta.gz")

# ── Device detection (CUDA > MPS > CPU) ──────────────────────────────────────

def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ── Lazy model loading ────────────────────────────────────────────────────────

_biobert_tokenizer = None
_biobert_model     = None
_protbert_tokenizer = None
_protbert_model     = None


def _get_biobert():
    global _biobert_tokenizer, _biobert_model
    if _biobert_model is None:
        from transformers import AutoModel, AutoTokenizer
        name = "dmis-lab/biobert-base-cased-v1.1"
        print(f"  Loading BioBERT: {name} ...")
        _biobert_tokenizer = AutoTokenizer.from_pretrained(name)
        _biobert_model = AutoModel.from_pretrained(name)
        _biobert_model.eval()
    return _biobert_tokenizer, _biobert_model


def _get_protbert():
    global _protbert_tokenizer, _protbert_model
    if _protbert_model is None:
        from transformers import AutoModel, AutoTokenizer
        name = "Rostlab/prot_bert"
        print(f"  Loading ProtBERT: {name} ...")
        _protbert_tokenizer = AutoTokenizer.from_pretrained(name, do_lower_case=False)
        _protbert_model = AutoModel.from_pretrained(name)
        _protbert_model.eval()
    return _protbert_tokenizer, _protbert_model


# ── Local UniProt FASTA ────────────────────────────────────────────────────────

_uniprot_seqs: Optional[dict] = None


def _load_uniprot_fasta() -> dict:
    """Parse sources/uniprot_sprot.fasta.gz → {accession: sequence} (loaded once)."""
    global _uniprot_seqs
    if _uniprot_seqs is not None:
        return _uniprot_seqs
    print("  Loading UniProt Swiss-Prot FASTA from sources/ ...")
    seqs: dict = {}
    acc   = None
    parts: list = []
    open_fn = gzip.open if str(_UNIPROT_FASTA).endswith(".gz") else open
    with open_fn(_UNIPROT_FASTA, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if acc and parts:
                    seq = "".join(parts).replace("U", "X").replace("B", "X").replace("Z", "X")
                    seqs[acc] = seq
                # Header format: >sp|ACCESSION|ENTRY_NAME ...
                fields = line[1:].split("|")
                acc   = fields[1] if len(fields) >= 2 else fields[0].split()[0]
                parts = []
            else:
                parts.append(line)
    if acc and parts:
        seq = "".join(parts).replace("U", "X").replace("B", "X").replace("Z", "X")
        seqs[acc] = seq
    print(f"  Loaded {len(seqs):,} sequences from local FASTA.")
    _uniprot_seqs = seqs
    return seqs


def _fetch_uniprot_sequence(uniprot_id: str) -> Optional[str]:
    """Return AA sequence for a UniProt accession.

    Checks local FASTA first; falls back to the UniProt REST API.
    """
    if _UNIPROT_FASTA.exists():
        seqs = _load_uniprot_fasta()
        seq  = seqs.get(uniprot_id)
        if seq:
            return seq
        # Not in Swiss-Prot (TrEMBL-only entry) — try API silently

    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code == 200:
            lines = resp.text.strip().split("\n")
            seq   = "".join(lines[1:]).replace("U", "X").replace("B", "X").replace("Z", "X")
            return seq
    except Exception as e:
        print(f"    ⚠ UniProt fetch error for {uniprot_id}: {e}")
    return None


# ── Batch embedding ───────────────────────────────────────────────────────────

def _embed_proteins_batch(sequences: list, batch_size: int = 8) -> list:
    """Embed a list of AA sequences with ProtBERT.

    Sequences are sorted by length before batching to minimise padding waste.
    Returns a list of float32 tensors of shape [1024], in the same order as input.
    """
    if not sequences:
        return []
    tok, mdl = _get_protbert()
    device   = _get_device()
    mdl      = mdl.to(device)
    print(f"    ProtBERT device: {device}")

    # Sort by length, remember original indices
    indexed = sorted(enumerate(sequences), key=lambda x: len(x[1]))
    results: list = [None] * len(sequences)

    for i in range(0, len(indexed), batch_size):
        chunk     = indexed[i : i + batch_size]
        orig_idxs = [x[0] for x in chunk]
        spaced    = [" ".join(x[1]) for x in chunk]

        enc = tok(spaced, return_tensors="pt", truncation=True,
                  padding=True, max_length=512)
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            out = mdl(**enc)

        vecs = out.last_hidden_state.mean(dim=1).float().cpu()
        for j, orig_idx in enumerate(orig_idxs):
            results[orig_idx] = vecs[j]

        if (i // batch_size + 1) % 10 == 0:
            print(f"      ... {i + len(chunk)}/{len(indexed)} proteins embedded")

    return results


def _embed_texts_batch(texts: list, batch_size: int = 32) -> list:
    """Embed a list of text strings with BioBERT.

    Returns a list of float32 tensors of shape [768], in the same order.
    """
    if not texts:
        return []
    tok, mdl = _get_biobert()
    device   = _get_device()
    mdl      = mdl.to(device)
    print(f"    BioBERT device: {device}")

    results = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc   = tok(batch, return_tensors="pt", truncation=True,
                    padding=True, max_length=512)
        enc   = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = mdl(**enc)
        vecs = out.last_hidden_state.mean(dim=1).float().cpu()
        results.extend(vecs[j] for j in range(len(batch)))
    return results


# ── GO term name lookup from OBO file ────────────────────────────────────────

_GO_NAMES: Optional[dict] = None
_GO_OBO_PATH = Path(__file__).parent.parent / "sources" / "go-basic.obo"


def _load_go_names() -> dict:
    """Parse sources/go-basic.obo → {GO_0000001: "mitochondrion inheritance"}."""
    global _GO_NAMES
    if _GO_NAMES is not None:
        return _GO_NAMES
    _GO_NAMES = {}
    if not _GO_OBO_PATH.exists():
        print(f"  [warn] {_GO_OBO_PATH} not found — GO terms will have no BioBERT name")
        return _GO_NAMES
    go_id, go_name = None, None
    with open(_GO_OBO_PATH) as f:
        for line in f:
            line = line.strip()
            if line.startswith("id: GO:"):
                go_id = "GO_" + line[len("id: GO:"):].strip()
            elif line.startswith("name: ") and go_id:
                go_name = line[len("name: "):].strip()
                _GO_NAMES[go_id] = go_name
                go_id, go_name = None, None
    print(f"  Loaded {len(_GO_NAMES)} GO term names from {_GO_OBO_PATH}")
    return _GO_NAMES


# ── Node type detection from URI ──────────────────────────────────────────────

def _node_type(uri: str) -> str:
    if "#" in uri:
        # Custom namespace: http://purl.obolibrary.org/obo/go.owl#Protein_CHMP2B
        fragment = uri.split("#")[-1]
        return fragment.split("_", 1)[0]
    else:
        # OBO-style URI: http://purl.obolibrary.org/obo/GO_0036211_instance
        last = uri.rstrip("/").split("/")[-1]
        return last.split("_", 1)[0]


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _load_cache(path: Path) -> dict:
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return {}


def _save_cache(cache: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(cache, f)


# ── Main per-fold embedding builder ───────────────────────────────────────────

def build_embeddings_for_fold(
    fold_dir: Path,
    protein_cache: dict,
    text_cache: dict,
    protein_cache_path: Path,
    text_cache_path: Path,
    target_dim: int,
) -> None:
    """
    Reads graph/entities.tsv + attributes/node_attributes.tsv from `fold_dir`
    and writes embeddings/node_initial_embeddings.pt.

    Caches are updated in-place and flushed to disk after each batch.
    """
    entities_file = fold_dir / "graph"      / "entities.tsv"
    attrs_file    = fold_dir / "attributes" / "node_attributes.tsv"
    out_file      = fold_dir / "embeddings" / "node_initial_embeddings.pt"

    if not entities_file.exists():
        print(f"  Skipping {fold_dir}: no graph/entities.tsv")
        return
    if not attrs_file.exists():
        print(f"  Skipping {fold_dir}: no attributes/node_attributes.tsv")
        return
    if out_file.exists():
        print(f"  Already done: {out_file} — skipping")
        return

    print(f"\n── {fold_dir}")

    # ── Load entities ─────────────────────────────────────────────────────────
    ent_df = pd.read_csv(entities_file, sep="\t")
    if "uri" not in ent_df.columns:
        ent_df.columns = ["id", "uri"]
    num_nodes = int(ent_df["id"].max()) + 1
    id_to_uri = dict(zip(ent_df["id"].astype(int), ent_df["uri"].astype(str)))

    # ── Load attributes ───────────────────────────────────────────────────────
    attr_df = pd.read_csv(attrs_file, sep="\t", dtype=str)

    node_to_name: dict     = {}
    node_to_uniprot: dict  = {}

    for _, row in attr_df.iterrows():
        try:
            nid = int(row["node_id"])
        except (ValueError, KeyError):
            continue
        attr = str(row["attribute"])
        val  = str(row["value"])
        if val in ("NA", "nan", ""):
            continue

        if attr == TEXT_ATTR:
            node_to_name[nid] = val
        elif attr == UNIPROT_ATTR:
            node_to_uniprot[nid] = val

    # ── Allocate output tensor ────────────────────────────────────────────────
    emb = torch.zeros(num_nodes, target_dim, dtype=torch.float32)

    # ── 1. Protein nodes: ProtBERT (batched) ──────────────────────────────────
    protein_nids = sorted(node_to_uniprot.keys())

    # Collect proteins not yet in cache
    to_embed_nids: list = []
    to_embed_seqs: list = []
    for nid in protein_nids:
        uri = id_to_uri.get(nid, "")
        if uri not in protein_cache:
            uniprot_id = node_to_uniprot[nid]
            seq = _fetch_uniprot_sequence(uniprot_id)
            if seq is None:
                print(f"    ⚠ Skipping protein {nid} ({uniprot_id}): no sequence")
                continue
            to_embed_nids.append(nid)
            to_embed_seqs.append(seq)

    if to_embed_seqs:
        print(f"    ProtBERT: embedding {len(to_embed_seqs)} new proteins in batches...")
        vecs = _embed_proteins_batch(to_embed_seqs)
        for nid, vec in zip(to_embed_nids, vecs):
            uri = id_to_uri.get(nid, "")
            protein_cache[uri] = vec
        _save_cache(protein_cache, protein_cache_path)
        print(f"    ProtBERT: done, cache flushed.")

    # Fill from cache
    for nid in protein_nids:
        uri = id_to_uri.get(nid, "")
        vec = protein_cache.get(uri)
        if vec is not None:
            dim = vec.shape[0]
            emb[nid, :min(dim, target_dim)] = vec[:target_dim]

    # ── 2. GO / Pathway nodes: BioBERT (batched) ──────────────────────────────
    # GO terms: names come from sources/go-basic.obo (not in node_attributes.tsv)
    # Event (pathway) nodes: names come from hasName attribute
    bio_types = {"GO", "Pathway", "Event"}
    go_names  = _load_go_names()

    to_embed_bio_nids: list = []
    to_embed_bio_texts: list = []
    to_embed_bio_uris: list  = []

    for nid in range(num_nodes):
        uri   = id_to_uri.get(nid, "")
        ntype = _node_type(uri)
        if ntype not in bio_types:
            continue
        # Try hasName attribute first; fall back to OBO for GO terms
        name = node_to_name.get(nid)
        if name is None and ntype == "GO":
            if "#" in uri:
                fragment = uri.split("#")[-1]           # GO_0000001
            else:
                last = uri.rstrip("/").split("/")[-1]   # GO_0036211_instance
                parts = last.split("_")
                fragment = f"{parts[0]}_{parts[1]}"     # GO_0036211
            name = go_names.get(fragment)
        if name is None:
            continue
        if uri in text_cache:
            continue
        to_embed_bio_nids.append(nid)
        to_embed_bio_texts.append(name)
        to_embed_bio_uris.append(uri)

    if to_embed_bio_texts:
        print(f"    BioBERT: embedding {len(to_embed_bio_texts)} new GO/Pathway nodes in batches...")
        vecs = _embed_texts_batch(to_embed_bio_texts)
        for uri, vec in zip(to_embed_bio_uris, vecs):
            text_cache[uri] = vec
        _save_cache(text_cache, text_cache_path)
        print(f"    BioBERT: done, cache flushed.")

    # Fill from cache
    for nid in range(num_nodes):
        uri   = id_to_uri.get(nid, "")
        ntype = _node_type(uri)
        if ntype not in bio_types:
            continue
        vec = text_cache.get(uri)
        if vec is not None:
            dim = vec.shape[0]
            emb[nid, :min(dim, target_dim)] = vec[:target_dim]

    # ── 3. Patient (Sample) nodes — left as zeros ────────────────────────────
    # Patient representation comes from gene expression features loaded
    # separately in models.py (_load_patient_expression). Keeping zeros here
    # makes the KG embedding role explicit: only biological entities
    # (proteins, GO terms, pathways) carry pre-trained features.

    # ── Save ──────────────────────────────────────────────────────────────────
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, out_file)
    n_nonzero = (emb.abs().sum(dim=1) > 0).sum().item()
    print(f"  Saved {out_file}  [{num_nodes} nodes, {n_nonzero} non-zero]")


# ── Discover fold directories ─────────────────────────────────────────────────

_FOLD_MARKER = re.compile(r"(fold_\d+|single)$")


def _find_fold_dirs(graphs_dir: Path) -> list:
    """Walk graphs_dir and return all leaf directories with graph/entities.tsv."""
    fold_dirs = []
    for root, dirs, files in os.walk(graphs_dir):
        p = Path(root)
        if (p / "graph" / "entities.tsv").exists():
            fold_dirs.append(p)
    return sorted(fold_dirs)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate initial node embeddings for all fold/enrichment dirs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--graphs-dir", default=None,
        help="Top-level graphs directory. Auto-discovers all fold subdirs.",
    )
    parser.add_argument(
        "--fold-dir", default=None,
        help="Single fold/enrichment directory to process.",
    )
    parser.add_argument(
        "--cache-dir", default="cache/node_embeddings",
        help="Directory for the URI-keyed embedding caches (default: cache/node_embeddings).",
    )
    parser.add_argument(
        "--target-dim", type=int, default=TARGET_DIM,
        help=f"Output embedding dimension (default: {TARGET_DIM}).",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Recompute and overwrite existing node_initial_embeddings.pt files.",
    )
    parser.add_argument(
        "--protein-batch-size", type=int, default=8,
        help="Batch size for ProtBERT inference (default: 8). Reduce if OOM.",
    )
    parser.add_argument(
        "--text-batch-size", type=int, default=32,
        help="Batch size for BioBERT inference (default: 32). Reduce if OOM.",
    )

    args = parser.parse_args()

    if args.graphs_dir is None and args.fold_dir is None:
        parser.error("Provide --graphs-dir or --fold-dir")

    device = _get_device()
    print(f"Device: {device}")
    if _UNIPROT_FASTA.exists():
        print(f"UniProt FASTA: {_UNIPROT_FASTA} (local)")
    else:
        print("UniProt FASTA: not found in sources/ — will use REST API as fallback")

    cache_dir          = Path(args.cache_dir)
    protein_cache_path = cache_dir / "protein_embeddings.pkl"
    text_cache_path    = cache_dir / "text_embeddings.pkl"

    print("Loading embedding caches ...")
    protein_cache = _load_cache(protein_cache_path)
    text_cache    = _load_cache(text_cache_path)
    print(f"  Protein cache: {len(protein_cache)} URIs")
    print(f"  Text cache:    {len(text_cache)} URIs")

    # Collect fold dirs to process
    if args.fold_dir:
        fold_dirs = [Path(args.fold_dir)]
    else:
        fold_dirs = _find_fold_dirs(Path(args.graphs_dir))
        print(f"\nFound {len(fold_dirs)} fold/enrichment dirs under {args.graphs_dir}")

    if args.force:
        for fd in fold_dirs:
            out = fd / "embeddings" / "node_initial_embeddings.pt"
            if out.exists():
                out.unlink()
                print(f"  Removed (--force): {out}")

    for fd in fold_dirs:
        build_embeddings_for_fold(
            fold_dir=fd,
            protein_cache=protein_cache,
            text_cache=text_cache,
            protein_cache_path=protein_cache_path,
            text_cache_path=text_cache_path,
            target_dim=args.target_dim,
        )

    # Final cache flush
    _save_cache(protein_cache, protein_cache_path)
    _save_cache(text_cache, text_cache_path)
    print(f"\nDone. Caches: {len(protein_cache)} proteins, {len(text_cache)} text nodes.")


if __name__ == "__main__":
    main()
