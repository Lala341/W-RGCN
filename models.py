import argparse
import csv
import json
import yaml
import numpy as np
import torch
import torch.nn as nn
from torch.amp import GradScaler, autocast
from tqdm import tqdm, trange
from datetime import datetime
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, matthews_corrcoef,
    f1_score, precision_score, recall_score, roc_auc_score,
    classification_report,
)
from models_base.rgcn import RGCN
from models_base.wrgcn import WRGCN
from models_base.egat import EGATWrapper
from models_base.wsgat import WSGATWrapper
from models_base.rgat import RGAT


from utils import (
    load_data,
    load_node_labels,
    build_all_true_set,
    generate_sampled_graph_and_labels,
    generate_sampled_graph_and_labels_directed,
    build_test_graph,
    build_test_graph_directed,
    build_test_graph_directed_neighbors,
    generate_sampled_graph_and_labels_directed_neighbors,
    calc_mrr,
)
import random
import time

from torch_geometric.utils import k_hop_subgraph
import os

# ─────────────────────────────────────────────────────────────────────────────
# Deviation-from-baseline edge weight normalization (Option A)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_deviation_weights(train_triplets, train_conf,
                                valid_triplets, valid_conf,
                                test_triplets,  test_conf,
                                patient_gene_rel_ids: set):
    """Replace raw log2 expression confidence scores with deviation-from-baseline.

    For patient-gene edges (relation in patient_gene_rel_ids):
        z        = (expr - gene_mean_train) / (gene_std_train + ε)
        weight   = tanh(|z|)   ∈ [0, 1)

    Encodes differential expression:
      - 0.0  → gene expressed at its training baseline (uninformative)
      - →1.0 → strongly over- or under-expressed (discriminative)

    Per-gene statistics come from TRAINING data only — no leakage.
    Val/test edges are transformed using the same training statistics.
    All other edges (PPI, GO, pathway) are left unchanged.
    """
    if train_conf is None or not patient_gene_rel_ids:
        return train_conf, valid_conf, test_conf

    # Mask of patient-gene edges in training (by relation ID, not conf threshold)
    pg_mask = np.isin(train_triplets[:, 1], list(patient_gene_rel_ids))
    if not pg_mask.any():
        print("[dev_weights] No patient-gene edges found — skipping deviation transform")
        return train_conf, valid_conf, test_conf

    # Gene is the TAIL of patient→gene (expressesGeneProduct) edges
    gene_ids  = train_triplets[pg_mask, 2]
    expr_vals = train_conf[pg_mask]

    # Per-gene mean and std from training patients only
    gene_mean_d: dict = {}
    gene_std_d:  dict = {}
    for gid in np.unique(gene_ids):
        vals = expr_vals[gene_ids == gid]
        gene_mean_d[int(gid)] = float(vals.mean())
        gene_std_d[int(gid)]  = float(vals.std()) if len(vals) > 1 else 1.0

    global_mean = float(expr_vals.mean())
    global_std  = float(expr_vals.std()) + 1e-6

    print(f"[dev_weights] {int(pg_mask.sum())} patient-gene train edges | "
          f"{len(gene_mean_d)} unique genes | "
          f"global expr mean={global_mean:.2f}  std={global_std:.3f}")

    def _transform(triplets, conf):
        if conf is None:
            return conf
        new_conf = conf.copy().astype(np.float32)
        mask = np.isin(triplets[:, 1], list(patient_gene_rel_ids))
        if not mask.any():
            return new_conf
        idxs = np.where(mask)[0]
        for i in idxs:
            gid = int(triplets[i, 2])
            mu  = gene_mean_d.get(gid, global_mean)
            std = gene_std_d.get(gid,  global_std) + 1e-6
            z   = abs(float(conf[i]) - mu) / std
            new_conf[i] = float(np.tanh(z))   # [0, 1)
        return new_conf

    new_train = _transform(train_triplets, train_conf)
    new_valid = _transform(valid_triplets, valid_conf)
    new_test  = _transform(test_triplets,  test_conf)

    # Log post-transform distribution on training patient-gene edges
    pg_w = new_train[np.isin(train_triplets[:, 1], list(patient_gene_rel_ids))]
    print(f"[dev_weights] train patient-gene weight distribution after transform: "
          f"min={pg_w.min():.3f}  median={float(np.median(pg_w)):.3f}  "
          f"max={pg_w.max():.3f}  mean={pg_w.mean():.3f}")

    return new_train, new_valid, new_test


# ─────────────────────────────────────────────────────────────────────────────
# Auxiliary LP batch sampler (for joint training)
# ─────────────────────────────────────────────────────────────────────────────

def _sample_lp_batch(train_triplets, num_entities, batch_size):
    """Sample positive + corrupted-negative triplets from train_triplets.

    Returns (samples LongTensor [2B, 3], lp_labels FloatTensor [2B]).
    Corruption: randomly replaces head or tail with a random entity.
    False-negative rate is negligible for large graphs and is not filtered.
    """
    n = len(train_triplets)
    idx = np.random.choice(n, min(batch_size, n), replace=False)
    pos = train_triplets[idx, :3].copy()          # [B, 3] head/rel/tail only

    neg = pos.copy()
    corrupt_head = np.random.random(len(neg)) < 0.5
    neg[corrupt_head,  0] = np.random.randint(0, num_entities, int(corrupt_head.sum()))
    neg[~corrupt_head, 2] = np.random.randint(0, num_entities, int((~corrupt_head).sum()))

    samples   = np.concatenate([pos, neg], axis=0)
    lp_labels = np.array([1.0] * len(pos) + [0.0] * len(neg), dtype=np.float32)

    # Defensive bounds check — catches corrupt triplet data or ID mapping bugs
    # before they become hard-to-trace CUDA index-out-of-bounds assertions.
    assert samples[:, 0].max() < num_entities, \
        f"LP batch head entity ID {samples[:,0].max()} >= num_entities {num_entities}"
    assert samples[:, 2].max() < num_entities, \
        f"LP batch tail entity ID {samples[:,2].max()} >= num_entities {num_entities}"

    return torch.LongTensor(samples), torch.FloatTensor(lp_labels)


# ─────────────────────────────────────────────────────────────────────────────
# Training step
# ─────────────────────────────────────────────────────────────────────────────

def train(train_triplets, train_confidence, model, use_cuda, batch_size,
          split_size, negative_sample, reg_ratio, num_entities, num_relations,
          weighted, directed=True, all_true_set=None, sampling=None,
          epoch=0, max_epochs=15000, use_amp=False):

    device = torch.device('cuda' if use_cuda else 'cpu')

    if directed:
        if sampling == "neighbors":
            train_data = generate_sampled_graph_and_labels_directed_neighbors(
                train_triplets, batch_size, split_size, num_entities,
                num_relations, negative_sample, train_confidence,
                all_true_set=all_true_set)
        else:
            train_data = generate_sampled_graph_and_labels_directed(
                train_triplets, batch_size, split_size, num_entities,
                num_relations, negative_sample, train_confidence,
                all_true_set=all_true_set)
    else:
        train_data = generate_sampled_graph_and_labels(
            train_triplets, batch_size, split_size, num_entities,
            num_relations, negative_sample, train_confidence)

    traindata_entity = train_data.entity.to(device)
    edge_index  = train_data.edge_index.to(device)
    edge_type   = train_data.edge_type.to(device)
    edge_norm   = train_data.edge_norm.to(device)
    edge_weight = getattr(train_data, 'edge_weight', None)
    if edge_weight is not None:
        edge_weight = edge_weight.to(device)

    samples    = train_data.samples.to(device)
    labels     = train_data.labels.to(device)
    sample_conf = getattr(train_data, 'sample_conf', None)
    if sample_conf is not None:
        sample_conf = sample_conf.to(device)

    with autocast('cuda', enabled=use_amp):
        if weighted:
            emb = model(traindata_entity, edge_index, edge_type, edge_weight=edge_weight)
        else:
            emb = model(traindata_entity, edge_index, edge_type, edge_norm=edge_norm)

        if hasattr(model, 'score_loss_soft_v2') and sample_conf is not None:
            rel_types = samples[:, 1] if hasattr(model, 'tau_mlp') else None
            loss = model.score_loss_soft_v2(emb, samples, labels, sample_conf,
                                            relation_types=rel_types)
            loss += reg_ratio * model.reg_loss(emb)
        elif hasattr(model, 'score_loss_conf') and sample_conf is not None:
            loss  = model.score_loss_conf(emb, samples, labels, sample_conf)
            loss += reg_ratio * model.reg_loss(emb)
        else:
            loss  = model.score_loss(emb, samples, labels)
            loss += reg_ratio * model.reg_loss(emb)

        if hasattr(model, 'confidence_nll_loss') and edge_weight is not None:
            nll = model.confidence_nll_loss(edge_weight.to(emb.device))
            loss = loss + getattr(model, 'nll_lambda', 0.01) * nll

        if hasattr(model, 'confidence_kl_loss') and edge_weight is not None:
            kl = model.confidence_kl_loss(edge_weight.to(emb.device))
            loss = loss + getattr(model, 'nll_lambda', 0.01) * kl

    return loss


# ─────────────────────────────────────────────────────────────────────────────
# Validation
# ─────────────────────────────────────────────────────────────────────────────

def valid(valid_triplets, model, test_graph, all_triplets, use_cuda, weighted=False):
    model.eval()
    device = torch.device('cuda' if use_cuda else 'cpu')
    with torch.no_grad():
        entity      = test_graph.entity.to(device)
        edge_index  = test_graph.edge_index.to(device)
        edge_type   = test_graph.edge_type.to(device)
        edge_norm   = test_graph.edge_norm.to(device)
        edge_weight = (test_graph.edge_weight
                       if hasattr(test_graph, 'edge_weight')
                       else getattr(test_graph, 'edge_norm', None))
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        valid_triplets = valid_triplets.to(device)
        all_triplets   = all_triplets.to(device)

        if weighted:
            full_embedding = model(entity, edge_index, edge_type, edge_weight=edge_weight)
        else:
            full_embedding = model(entity, edge_index, edge_type, edge_norm=edge_norm)

        # score_func: None → DistMult unchanged; lambda → ComplEx/RotatE
        if hasattr(model, '_score_for_eval') and getattr(model, 'score_function', 'dismult') in ('complex', 'rotate', 'distmult_conf'):
            score_fn = lambda h, r, t: model._score_for_eval(h, r, t)
        else:
            score_fn = None
            

        mrr, hits = calc_mrr(full_embedding, model.relation_embedding,
                             valid_triplets, all_triplets, hits=[1, 3, 5, 10],
            score_func=score_fn)
        return mrr


# ─────────────────────────────────────────────────────────────────────────────
# Confidence metrics
# ─────────────────────────────────────────────────────────────────────────────

def calc_confidence_metrics(embedding, relation_embedding, test_triplets,
                             true_conf, device, model=None):
    h = test_triplets[:, 0].to(device)
    r = test_triplets[:, 1].to(device)
    t = test_triplets[:, 2].to(device)
    
    if model is not None and hasattr(model, '_calibrated_score'):
        pred_conf = model._calibrated_score(embedding, test_triplets.to(device))
    else:
        scores    = torch.sum(embedding[h] * relation_embedding[r] * embedding[t], dim=-1)
        pred_conf = torch.sigmoid(scores)
    
    true_conf = true_conf.to(device)
    mae = torch.mean(torch.abs(pred_conf - true_conf)).item()
    mse = torch.mean((pred_conf - true_conf) ** 2).item()
    return mae, mse


# ─────────────────────────────────────────────────────────────────────────────
# calc_mrr_per_relation
# ─────────────────────────────────────────────────────────────────────────────

def calc_mrr_per_relation(entity_embedding, relation_embedding, triplets,
                          all_triplets, hits=[1, 3, 5, 10],
                          conf_weights=None,
            score_func=None):
    device      = triplets.device
    metrics_dict = {}
    relations   = triplets[:, 1].unique()

    for r in relations:
        mask  = triplets[:, 1] == r
        tlist = triplets[mask]

        # per-relation confidence weights (subset)
        rel_conf = conf_weights[mask] if conf_weights is not None else None

        mrr, hits_dict = calc_mrr(
            entity_embedding, relation_embedding,
            tlist, all_triplets,
            hits=hits,
            conf_weights=rel_conf,
            score_func=score_func)

        metrics = {"mrr": float(mrr)}
        for k in hits:
            metrics[f"hits@{k}"] = float(hits_dict[k])
        if rel_conf is not None:
            metrics["wmrr"]  = float(hits_dict.get("wmrr",  0.0))
            for k in hits:
                metrics[f"whits@{k}"] = float(hits_dict.get(f"whits@{k}", 0.0))

        metrics_dict[int(r.item())] = metrics

    return metrics_dict


# ─────────────────────────────────────────────────────────────────────────────
# Test
# ─────────────────────────────────────────────────────────────────────────────

def test(test_triplets, model, test_graph, all_triplets, use_cuda,
         weighted=False, relation_map=None, model_name="",
         output_dir="output", test_conf=None):

    model.eval()
    device = torch.device('cuda' if use_cuda else 'cpu')
    with torch.no_grad():
        entity      = test_graph.entity.to(device)
        edge_index  = test_graph.edge_index.to(device)
        edge_type   = test_graph.edge_type.to(device)
        edge_norm   = test_graph.edge_norm.to(device)
        edge_weight = (test_graph.edge_weight
                       if hasattr(test_graph, 'edge_weight')
                       else getattr(test_graph, 'edge_norm', None))
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        test_triplets = test_triplets.to(device)
        all_triplets  = all_triplets.to(device)

        if weighted:
            full_embedding = model(entity, edge_index, edge_type, edge_weight=edge_weight)
        else:
            full_embedding = model(entity, edge_index, edge_type, edge_norm=edge_norm)

        # Confidence weights for wmrr / whits
        conf_weights = None
        if test_conf is not None:
            conf_weights = test_conf.to(device)

            print(f"test_conf stats:")
            print(f"  min:    {test_conf.min():.4f}")
            print(f"  max:    {test_conf.max():.4f}")
            print(f"  mean:   {test_conf.mean():.4f}")
            print(f"  std:    {test_conf.std():.4f}")
            print(f"  median: {np.median(test_conf):.4f}")


        if hasattr(model, '_score_for_eval') and getattr(model, 'score_function', 'dismult') in ('complex', 'rotate', 'distmult_conf'):
            score_fn = lambda h, r, t: model._score_for_eval(h, r, t)
        else:
            score_fn = None

        # ── Overall metrics ───────────────────────────────────────────────
        mrr, overall_hits = calc_mrr(
            full_embedding, model.relation_embedding,
            test_triplets, all_triplets,
            hits=[1, 3, 5, 10, 15],
            conf_weights=conf_weights,
            score_func=score_fn)

        # ── Per-relation metrics ──────────────────────────────────────────
        metrics_by_relation = calc_mrr_per_relation(
            full_embedding, model.relation_embedding,
            test_triplets, all_triplets,
            hits=[1, 3, 5, 10, 15],
            conf_weights=conf_weights,
            score_func=score_fn)

        # ── Confidence prediction metrics ─────────────────────────────────
        mae, mse = None, None
        if test_conf is not None:
            mae, mse = calc_confidence_metrics(
    full_embedding, model.relation_embedding,
    test_triplets, test_conf.to(device), device, model=model)
            print(f"MAE: {mae:.6f}")
            print(f"MSE: {mse:.6f}")

        # ── Save CSV ──────────────────────────────────────────────────────
        os.makedirs(output_dir, exist_ok=True)
        now      = datetime.now().strftime("%Y%m%d_%H%M%S")
        filepath = os.path.join(output_dir, f"metrics_{model_name}_{now}.csv")

        # Determine whether weighted columns exist
        has_weighted = conf_weights is not None

        base_cols = ["relation", "mrr",
                     "hits@1", "hits@3", "hits@5", "hits@10", "hits@15",
                     "mae", "mse"]
        w_cols    = ["wmrr",
                     "whits@1", "whits@3", "whits@5", "whits@10", "whits@15"]
        fieldnames = base_cols + (w_cols if has_weighted else [])

        with open(filepath, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(fieldnames)

            # Overall row
            overall_row = [
                "overall", mrr,
                overall_hits[1], overall_hits[3],
                overall_hits[5], overall_hits[10], overall_hits[15],
                mae, mse,
            ]
            if has_weighted:
                overall_row += [
                    overall_hits.get("wmrr",     ""),
                    overall_hits.get("whits@1",  ""),
                    overall_hits.get("whits@3",  ""),
                    overall_hits.get("whits@5",  ""),
                    overall_hits.get("whits@10", ""),
                    overall_hits.get("whits@15", ""),
                ]
            writer.writerow(overall_row)

            # Per-relation rows
            for rel, metrics in metrics_by_relation.items():
                rel_name = relation_map.get(rel, str(rel)) if relation_map else str(rel)
                row = [
                    rel_name,
                    metrics.get("mrr",     ""),
                    metrics.get("hits@1",  ""),
                    metrics.get("hits@3",  ""),
                    metrics.get("hits@5",  ""),
                    metrics.get("hits@10", ""),
                    metrics.get("hits@15", ""),
                    "",  # mae — only meaningful overall
                    "",  # mse
                ]
                if has_weighted:
                    row += [
                        metrics.get("wmrr",     ""),
                        metrics.get("whits@1",  ""),
                        metrics.get("whits@3",  ""),
                        metrics.get("whits@5",  ""),
                        metrics.get("whits@10", ""),
                        metrics.get("whits@15", ""),
                    ]
                writer.writerow(row)

        print(f"\nMetrics saved to: {filepath}")

    return mrr


# ─────────────────────────────────────────────────────────────────────────────
# Classification metric helper (mirrors baseline_classifier._compute_metrics)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_clf_metrics(y_true, y_pred, probs, label_names):
    """
    Compute the same metric suite as baseline_classifier._compute_metrics.

    Returns
    -------
    dict with accuracy, balanced_accuracy, mcc, f1_macro, f1_weighted,
    precision_macro, recall_macro, auc_roc, per_class
    """
    metrics = {
        "accuracy":          round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "mcc":               round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "f1_macro":          round(float(f1_score(y_true, y_pred, average="macro",    zero_division=0)), 4),
        "f1_weighted":       round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "precision_macro":   round(float(precision_score(y_true, y_pred, average="macro",    zero_division=0)), 4),
        "recall_macro":      round(float(recall_score(y_true, y_pred,    average="macro",    zero_division=0)), 4),
        "auc_roc":           None,
    }

    if probs is not None:
        try:
            if len(label_names) == 2:
                metrics["auc_roc"] = round(float(roc_auc_score(y_true, probs[:, 1])), 4)
            else:
                metrics["auc_roc"] = round(float(roc_auc_score(
                    y_true, probs, multi_class="ovr", average="macro")), 4)
        except Exception:
            pass

    report = classification_report(y_true, y_pred, target_names=label_names,
                                   zero_division=0, output_dict=True)
    metrics["per_class"] = {
        cls: {
            "precision": round(report[cls]["precision"], 4),
            "recall":    round(report[cls]["recall"],    4),
            "f1":        round(report[cls]["f1-score"],  4),
            "support":   int(report[cls]["support"]),
        }
        for cls in label_names if cls in report
    }
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Node / patient classification helpers
# ─────────────────────────────────────────────────────────────────────────────

def train_classification(model, graph, node_ids, labels, use_cuda, weighted=False,
                         class_weights=None, reg_ratio=0.0,
                         lp_triplets=None, lp_lambda=0.0,
                         lp_batch_size=1024, num_entities=None):
    """Forward pass + cross-entropy on labeled nodes in *graph*.

    Optionally adds an auxiliary link-prediction loss (joint training):
        total_loss = CE_loss + lp_lambda * LP_loss

    lp_triplets  : numpy array of train triplets (shape [N, 3] or [N, 4])
    lp_lambda    : weight for auxiliary LP loss (0 = disabled)
    lp_batch_size: number of positive triplets sampled per epoch for LP
    num_entities : total entity count (needed for negative sampling)
    """
    device = torch.device('cuda' if use_cuda else 'cpu')

    entity     = graph.entity.to(device)
    edge_index = graph.edge_index.to(device)
    edge_type  = graph.edge_type.to(device)
    edge_norm  = graph.edge_norm.to(device)
    edge_weight = getattr(graph, 'edge_weight', None)
    if edge_weight is not None:
        edge_weight = edge_weight.to(device)

    node_ids_t = torch.LongTensor(node_ids).to(device)
    labels_t   = torch.LongTensor(labels).to(device)
    weights_t  = class_weights.to(device) if class_weights is not None else None

    if weighted and edge_weight is not None:
        emb = model(entity, edge_index, edge_type, edge_weight=edge_weight)
    else:
        emb = model(entity, edge_index, edge_type, edge_norm=edge_norm)

    loss = model.classify_loss(emb, node_ids_t, labels_t, class_weights=weights_t,
                               l2_lambda=getattr(args, 'clf_l2_lambda', 0.0),
                               focal_gamma=getattr(args, 'focal_gamma', 0.0))

    # ── Supervised Contrastive Loss (Khosla et al. 2020) ──────────────────
    # Generates N*(N-1) pair-level supervision signals from labeled patients.
    # supcon_lambda=0 disables it (default).
    _supcon_lambda = getattr(args, 'supcon_lambda', 0.0)
    if _supcon_lambda > 0.0:
        _supcon_temp = getattr(args, 'supcon_temperature', 0.07)
        loss = loss + _supcon_lambda * model.supcon_loss(
            emb, node_ids_t, labels_t, temperature=_supcon_temp)

    # ── Auxiliary link-prediction loss (joint training) ───────────────────
    if lp_triplets is not None and lp_lambda > 0.0 and num_entities is not None:
        lp_samples, lp_labels_t = _sample_lp_batch(lp_triplets, num_entities, lp_batch_size)
        lp_samples  = lp_samples.to(device)
        lp_labels_t = lp_labels_t.to(device)
        lp_loss = model.score_loss(emb, lp_samples, lp_labels_t)
        loss = loss + lp_lambda * lp_loss

    return loss


def valid_classification(model, graph, node_ids, labels, use_cuda, weighted=False):
    """Return (accuracy, auc_roc) on labeled *node_ids* using *graph*."""
    model.eval()
    device = torch.device('cuda' if use_cuda else 'cpu')
    with torch.no_grad():
        entity     = graph.entity.to(device)
        edge_index = graph.edge_index.to(device)
        edge_type  = graph.edge_type.to(device)
        edge_norm  = graph.edge_norm.to(device)
        edge_weight = getattr(graph, 'edge_weight', None)
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        node_ids_t = torch.LongTensor(node_ids).to(device)

        if weighted and edge_weight is not None:
            emb = model(entity, edge_index, edge_type, edge_weight=edge_weight)
        else:
            emb = model(entity, edge_index, edge_type, edge_norm=edge_norm)

        probs = model.classify(emb, node_ids_t).cpu().numpy()
        preds = probs.argmax(axis=-1)
        acc   = float(accuracy_score(labels, preds))

    auc = None
    try:
        n_classes = probs.shape[1]
        if n_classes == 2:
            auc = float(roc_auc_score(labels, probs[:, 1]))
        else:
            auc = float(roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    except Exception:
        pass
    return acc, auc


def test_classification(model, graph, node_ids, labels, use_cuda, weighted=False,
                        label2int=None, model_name="", output_dir="output",
                        results_dir="results", training_time_s=None):
    """Compute full metric suite and save results.

    Metrics (JSON) → results_dir/  (comparable to baseline_classifier.py output)
    Predictions (CSV) → output_dir/  (training artifact)
    """
    model.eval()
    device = torch.device('cuda' if use_cuda else 'cpu')
    with torch.no_grad():
        entity     = graph.entity.to(device)
        edge_index = graph.edge_index.to(device)
        edge_type  = graph.edge_type.to(device)
        edge_norm  = graph.edge_norm.to(device)
        edge_weight = getattr(graph, 'edge_weight', None)
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        node_ids_t = torch.LongTensor(node_ids).to(device)

        if weighted and edge_weight is not None:
            emb = model(entity, edge_index, edge_type, edge_weight=edge_weight)
        else:
            emb = model(entity, edge_index, edge_type, edge_norm=edge_norm)

        probs = model.classify(emb, node_ids_t).cpu().numpy()
        preds = probs.argmax(axis=-1)

    int2label    = {v: k for k, v in label2int.items()} if label2int else {}
    target_names = [int2label.get(i, str(i)) for i in range(probs.shape[1])]

    # ── Full metric suite (same as baseline_classifier._compute_metrics) ──────
    metrics = _compute_clf_metrics(labels, preds, probs, target_names)
    print(f"\nTest metrics:")
    for k, v in metrics.items():
        if k != "per_class":
            print(f"  {k}: {v}")
    print("  per_class:")
    for cls, m in metrics.get("per_class", {}).items():
        print(f"    {cls}: {m}")

    # ── Save metrics JSON to results/ ─────────────────────────────────────────
    os.makedirs(results_dir, exist_ok=True)
    json_path = os.path.join(results_dir, f"{model_name}_results.json")
    result_obj = {"test": metrics}
    if training_time_s is not None:
        result_obj["training_time_s"] = round(training_time_s, 1)
        result_obj["training_time_h"] = round(training_time_s / 3600, 4)
    with open(json_path, "w") as f:
        json.dump(result_obj, f, indent=2)
    print(f"Metrics saved to: {json_path}")

    # ── Save predictions CSV to output/ (training artifact) ───────────────────
    os.makedirs(output_dir, exist_ok=True)
    now      = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(output_dir, f"predictions_{model_name}_{now}.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["node_id", "true_label", "pred_label"] +
                        [f"prob_{t}" for t in target_names])
        for i, nid in enumerate(node_ids):
            true_str = int2label.get(int(labels[i]), str(labels[i]))
            pred_str = int2label.get(int(preds[i]),  str(preds[i]))
            writer.writerow([nid, true_str, pred_str] + list(probs[i]))
    print(f"Predictions saved to: {csv_path}")

    return metrics["accuracy"]


# ─────────────────────────────────────────────────────────────────────────────
# Node embedding loader
# ─────────────────────────────────────────────────────────────────────────────

def load_node_embeddings(embedding_path):
    pretrained_emb = torch.load(embedding_path)
    num_nodes, embedding_dim = pretrained_emb.shape
    print(f"Loaded node embeddings: {num_nodes} nodes, {embedding_dim} dimensions")
    missing_mask = pretrained_emb.norm(dim=1) == 0
    n_missing = missing_mask.sum().item()
    if n_missing > 0:
        print(f"Keeping {n_missing} zero embeddings as zeros (no random init).")
    return pretrained_emb


def _load_patient_expression(data_dir: str, entity2id: dict, embedding_dim: int = 150,
                             max_probes: int = 512, triplets: np.ndarray = None,
                             lambda_graph: float = 0.1):
    """Load expression profiles as two graph-regularized PCA projections.

    Returns a tuple (expr_pca, expr_graph):
      - expr_pca   : standard PCA (λ=0)  — [num_nodes, embedding_dim]
      - expr_graph : graph-reg PCA (λ>0) — [num_nodes, embedding_dim]

    The model learns a scalar alpha to interpolate between them:
        expr = sigmoid(alpha) * expr_graph + (1 - sigmoid(alpha)) * expr_pca

    Both are computed analytically (no neural network training).
    Auto-detects splits path from data_dir by replacing 'graphs' → 'splits'
    and dropping the enrichment subdirectory (e.g. enriched+aug).
    Non-patient rows are all-zero.
    """
    from pathlib import Path as _Path
    parts = list(_Path(data_dir).parts)
    _graphs_key  = next((p for p in parts if p in ('graphs', 'graphs_multilabel')), None)
    _splits_key  = 'splits_multilabel' if _graphs_key == 'graphs_multilabel' else 'splits'
    if _graphs_key is None:
        print("[expr] 'graphs' not in data_dir path — skipping expression load")
        return None

    new_parts = [_splits_key if p == _graphs_key else p for p in parts]
    if len(new_parts) >= 2:
        del new_parts[-2]          # drop enrichment subdir (e.g. enriched+aug)
    splits_dir = _Path(*new_parts)

    if not splits_dir.exists():
        print(f"[expr] Splits dir not found: {splits_dir} — skipping expression load")
        return None

    import pandas as _pd
    from pathlib import Path as _Path2
    from sklearn.preprocessing import StandardScaler as _StandardScaler
    from models_base.graph_reg_ae import (graph_reg_pca,
                                          build_coexpr_laplacian,
                                          build_kg_laplacian)

    # Load train expression (fit everything here only — no leakage)
    train_path = splits_dir / 'train_expression.tsv'
    if not train_path.exists():
        print(f"[expr] train_expression.tsv not found in {splits_dir}")
        return None
    train_df = _pd.read_csv(train_path, sep='\t', index_col=0)

    # Load val + test
    dfs = [train_df]
    for split in ('val', 'test'):
        fpath = splits_dir / f'{split}_expression.tsv'
        if fpath.exists():
            dfs.append(_pd.read_csv(fpath, sep='\t', index_col=0))

    all_df = _pd.concat(dfs)
    all_df = all_df[~all_df.index.duplicated(keep='first')]

    # Select top probes by variance (train only). -1 = all probes.
    n_probes = train_df.shape[1] if max_probes < 0 else min(max_probes, train_df.shape[1])
    top_probes = train_df.var(axis=0).sort_values(ascending=False).index[:n_probes].tolist()
    train_df = train_df[top_probes]
    all_df   = all_df[top_probes]

    # Z-score on training data, apply to all
    scaler = _StandardScaler()
    X_train = scaler.fit_transform(train_df.values).astype(np.float32)
    X_all   = scaler.transform(all_df.values).astype(np.float32)

    # Try to build Laplacian from actual KG protein-protein edges first
    # Falls back to co-expression Laplacian if probe_to_protein file not found
    laplacian = None
    if triplets is not None:
        # Find probe_to_protein.tsv for this fold in output directory
        _parts = list(_Path(data_dir).parts)
        _dataset = next((p for p in _parts if p.startswith('GSE')), None)
        _fold    = next((p for p in _parts if p.startswith('fold_')), None)
        _task_abbr = 'lp' if 'link-prediction' in data_dir else 'pc'
        if _dataset and _fold:
            _output_dir = _Path(data_dir)
            # Walk up to find the output dir (sibling of graphs/)
            for _parent in _Path(data_dir).parents:
                _candidate = _parent / 'output'
                if _candidate.exists():
                    _output_dir = _candidate
                    break
            _pattern = f'{_dataset}_{_task_abbr}_*{_fold}_probe_to_protein.tsv'
            _matches = list(_output_dir.glob(_pattern))
            if _matches:
                _p2p_df = _pd.read_csv(_matches[0], sep='\t')
                probe_to_protein = dict(zip(_p2p_df['probe_id'], _p2p_df['protein_uri']))
                laplacian = build_kg_laplacian(top_probes, probe_to_protein,
                                               entity2id, triplets)
                print(f"[expr] Using KG-based Laplacian from {_matches[0].name}")

    if laplacian is None:
        print("[expr] Falling back to co-expression Laplacian")
        laplacian = build_coexpr_laplacian(X_train, corr_threshold=0.75,
                                           max_edges_per_probe=10)

    # ── Standard PCA (λ=0) ───────────────────────────────────────────────────
    from sklearn.decomposition import PCA as _PCA
    n_comp = min(embedding_dim, X_train.shape[0] - 1, n_probes)
    pca = _PCA(n_components=n_comp)
    pca.fit(X_train)
    Z_pca = pca.transform(X_all).astype(np.float32)
    if n_comp < embedding_dim:
        pad = np.zeros((Z_pca.shape[0], embedding_dim - n_comp), dtype=np.float32)
        Z_pca = np.concatenate([Z_pca, pad], axis=1)
    print(f"[expr] PCA({n_comp}) computed")

    # ── Graph-regularized PCA (λ>0) ──────────────────────────────────────────
    L_np = laplacian.numpy() if laplacian is not None else None
    if L_np is not None:
        W_graph = graph_reg_pca(X_train, L_np, n_components=embedding_dim,
                                lambda_graph=lambda_graph)
        Z_graph = (X_all @ W_graph).astype(np.float32)
        if Z_graph.shape[1] < embedding_dim:
            pad = np.zeros((Z_graph.shape[0], embedding_dim - Z_graph.shape[1]), dtype=np.float32)
            Z_graph = np.concatenate([Z_graph, pad], axis=1)
    else:
        print("[expr] No Laplacian available — graph stream = PCA stream")
        Z_graph = Z_pca.copy()

    # ── Build [num_nodes, embedding_dim] tensors aligned with entity2id ──────
    sample_index = {sid: i for i, sid in enumerate(all_df.index)}
    num_nodes    = len(entity2id)

    expr_pca    = torch.zeros(num_nodes, embedding_dim, dtype=torch.float32)
    expr_graph  = torch.zeros(num_nodes, embedding_dim, dtype=torch.float32)
    n_filled    = 0
    for uri, nid in entity2id.items():
        if 'Sample_' in uri:
            sample_id = uri.split('Sample_')[-1]
            if sample_id in sample_index:
                idx = sample_index[sample_id]
                expr_pca[nid]   = torch.from_numpy(Z_pca[idx])
                expr_graph[nid] = torch.from_numpy(Z_graph[idx])
                n_filled += 1

    print(f"[expr] {n_filled} patients × {n_probes} probes → "
          f"PCA + GraphRegPCA(λ={lambda_graph}) — loaded from {splits_dir}")
    return expr_pca, expr_graph


def _build_knn_patient_triplets(expr_matrix, src_ids, ref_ids, k, relation_id):
    """Build patient-patient KNN triplets from cosine similarity of expression vectors.

    For each patient in ``src_ids``, finds the K most similar patients in
    ``ref_ids`` (cosine similarity in PCA expression space) and adds
    bidirectional edges with similarity as edge confidence.

    Called three times to stay leakage-free:
      - train graph : src=train,  ref=train  (patients see each other)
      - val  graph  : src=val,    ref=train  (val connects to train only)
      - test graph  : src=test,   ref=train+val

    Parameters
    ----------
    expr_matrix : torch.Tensor [num_nodes, emb_dim]
    src_ids     : array-like[int] — patient node IDs to find neighbors for
    ref_ids     : array-like[int] — patient node IDs to search among
    k           : int
    relation_id : int — new relation ID assigned to these edges

    Returns
    -------
    triplets : np.ndarray [M, 3]
    conf     : np.ndarray [M]  (cosine similarity ∈ (0, 1])
    """
    src_ids = np.asarray(src_ids, dtype=np.int64)
    ref_ids = np.asarray(ref_ids, dtype=np.int64)

    if len(src_ids) == 0 or len(ref_ids) == 0:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    src_vecs = expr_matrix[src_ids].float().numpy()   # [S, D]
    ref_vecs = expr_matrix[ref_ids].float().numpy()   # [R, D]

    # Exclude patients with no expression data (zero vectors)
    src_norms = np.linalg.norm(src_vecs, axis=1)
    ref_norms = np.linalg.norm(ref_vecs, axis=1)
    valid_src = src_norms > 1e-6
    valid_ref = ref_norms > 1e-6

    if not valid_src.any() or not valid_ref.any():
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    src_vecs = src_vecs[valid_src] / src_norms[valid_src, None]
    ref_vecs = ref_vecs[valid_ref] / ref_norms[valid_ref, None]
    valid_src_ids = src_ids[valid_src]
    valid_ref_ids = ref_ids[valid_ref]

    sim = src_vecs @ ref_vecs.T   # [S', R']  — cosine similarity
    k_actual = min(k, len(valid_ref_ids))
    ref_id_set = {int(r): i for i, r in enumerate(valid_ref_ids)}

    seen   = set()
    trips  = []
    confs  = []

    for i, s_id in enumerate(valid_src_ids):
        sims_i = sim[i].copy()
        # Exclude self-similarity when this patient is also in ref set
        if int(s_id) in ref_id_set:
            sims_i[ref_id_set[int(s_id)]] = -2.0

        top_idx = np.argpartition(sims_i, -k_actual)[-k_actual:]
        top_idx = top_idx[np.argsort(sims_i[top_idx])[::-1]]

        for j in top_idx:
            w = float(sims_i[j])
            if w <= 0:
                continue
            d_id = int(valid_ref_ids[j])
            s_id_int = int(s_id)
            for a, b in ((s_id_int, d_id), (d_id, s_id_int)):
                key = (a, relation_id, b)
                if key not in seen:
                    seen.add(key)
                    trips.append([a, relation_id, b])
                    confs.append(w)

    if not trips:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    return np.array(trips, dtype=np.int64), np.array(confs, dtype=np.float32)


def _build_coexpr_triplets(data_dir, entity2id, relation_id,
                           threshold=0.7, top_k=10, max_probes=-1):
    """Build gene-gene co-expression edges from TRAINING data only.

    Computes Pearson correlation between genes using train_expression.tsv.
    Adds bidirectional edges for pairs with |r| >= threshold, keeping at
    most top_k neighbors per gene ranked by |r|.

    Leakage-free: only train split is used to compute correlations.
    Val/test expression is never seen here.

    Returns
    -------
    triplets : np.ndarray [M, 3]  (gene_i, relation_id, gene_j)
    conf     : np.ndarray [M]     (|Pearson r| ∈ [threshold, 1])
    """
    from pathlib import Path as _Path
    import pandas as _pd

    parts = list(_Path(data_dir).parts)
    if 'graphs' not in parts:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)
    new_parts = ['splits' if p == 'graphs' else p for p in parts]
    if len(new_parts) >= 2:
        del new_parts[-2]
    splits_dir = _Path(*new_parts)

    train_path = splits_dir / 'train_expression.tsv'
    if not train_path.exists():
        print(f"[coexpr] train_expression.tsv not found — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    train_df = _pd.read_csv(train_path, sep='\t', index_col=0)

    # Select top probes by variance (same as _load_patient_expression)
    n_probes = train_df.shape[1] if max_probes < 0 else min(max_probes, train_df.shape[1])
    top_probes = train_df.var(axis=0).sort_values(ascending=False).index[:n_probes].tolist()
    train_df = train_df[top_probes]

    # Map probe names to entity IDs via Protein_ URI pattern
    probe_to_eid = {}
    for probe in train_df.columns:
        uri = f"http://purl.obolibrary.org/obo/go.owl#Protein_{probe}"
        if uri in entity2id:
            probe_to_eid[probe] = entity2id[uri]

    if len(probe_to_eid) < 2:
        print(f"[coexpr] fewer than 2 probes matched entity IDs — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    valid_probes = [p for p in train_df.columns if p in probe_to_eid]
    X = train_df[valid_probes].values.T.astype(np.float32)   # [genes, patients]

    # Pearson correlation: normalize each gene to zero mean unit variance
    X = X - X.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    X = X / norms
    corr = X @ X.T   # [genes, genes]

    n_genes = len(valid_probes)
    k_actual = min(top_k, n_genes - 1)

    seen   = set()
    trips  = []
    confs  = []

    for i in range(n_genes):
        row = corr[i].copy()
        row[i] = 0.0   # exclude self
        abs_row = np.abs(row)

        # Top-k by |r|, filtered by threshold
        top_idx = np.argpartition(abs_row, -k_actual)[-k_actual:]
        for j in top_idx:
            r = float(abs_row[j])
            if r < threshold:
                continue
            ei = probe_to_eid[valid_probes[i]]
            ej = probe_to_eid[valid_probes[j]]
            for a, b in ((ei, ej), (ej, ei)):
                key = (a, relation_id, b)
                if key not in seen:
                    seen.add(key)
                    trips.append([a, relation_id, b])
                    confs.append(r)

    if not trips:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    arr = np.array(trips, dtype=np.int64)
    conf = np.array(confs, dtype=np.float32)
    print(f"[coexpr] {len(valid_probes)} probes → {len(arr)} edges  "
          f"(threshold={threshold}, top_k={top_k})")
    return arr, conf


def _build_patient_pathway_triplets(data_dir, entity2id, train_triplets,
                                    pathway_relation_id, go_relation_id,
                                    max_probes=-1):
    """Build patient→Event (pathway) and patient→GO-term edges from expression.

    KG relations used (confirmed from relations.tsv):
      - memberOfPathway  (ID 4): gene → Event (Reactome pathway)
      - annotatedWithGO  (ID 0): gene → GO term instance

    For each patient p and each target node t (Event or GO term):
        score[p, t] = |Σ_{g: g→t in KG} z_expr[p, g] × conf[g→t]|

    Scores are normalized per target node using training patient statistics
    (leakage-free). Two separate new relation types are added to the KG:
      - pathway_relation_id : patient → Event
      - go_relation_id      : patient → GO term

    Using two relation IDs lets the model learn independent weights for
    pathway-level vs GO-term-level message passing.

    Returns
    -------
    trips        : np.ndarray [M, 3]   patient_eid, relation_id, target_eid
    conf         : np.ndarray [M]      activation score ∈ (0, 1]
    patient_eids : set                 entity IDs of patients with ≥1 edge
    """
    from pathlib import Path as _Path
    import pandas as _pd
    from sklearn.preprocessing import StandardScaler as _StandardScaler

    parts = list(_Path(data_dir).parts)
    if 'graphs' not in parts:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32), set()
    new_parts = ['splits' if p == 'graphs' else p for p in parts]
    if len(new_parts) >= 2:
        del new_parts[-2]
    splits_dir = _Path(*new_parts)

    train_path = splits_dir / 'train_expression.tsv'
    if not train_path.exists():
        print("[pat_pathway] train_expression.tsv not found — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32), set()

    train_df = _pd.read_csv(train_path, sep='\t', index_col=0)
    dfs = [train_df]
    for split in ('val', 'test'):
        fpath = splits_dir / f'{split}_expression.tsv'
        if fpath.exists():
            dfs.append(_pd.read_csv(fpath, sep='\t', index_col=0))
    all_df = _pd.concat(dfs)
    all_df = all_df[~all_df.index.duplicated(keep='first')]

    n_probes = train_df.shape[1] if max_probes < 0 else min(max_probes, train_df.shape[1])
    top_probes = train_df.var(axis=0).sort_values(ascending=False).index[:n_probes].tolist()
    train_df = train_df[top_probes]
    all_df   = all_df[top_probes]

    scaler = _StandardScaler()
    scaler.fit(train_df.values)
    X_all = scaler.transform(all_df.values).astype(np.float32)

    # Map probe name → entity_id
    probe_to_eid = {}
    for probe in top_probes:
        uri = f"http://purl.obolibrary.org/obo/go.owl#Protein_{probe}"
        if uri in entity2id:
            probe_to_eid[probe] = entity2id[uri]

    # Map sample_id → entity_id
    sample_to_eid = {}
    for uri, eid in entity2id.items():
        if 'Sample_' in uri:
            sample_to_eid[uri.split('Sample_')[-1]] = eid

    eid_to_probe_idx = {probe_to_eid[p]: idx
                        for idx, p in enumerate(top_probes) if p in probe_to_eid}

    # ── Build target→gene lookup for both relation types ─────────────────────
    # memberOfPathway (4): gene → Event;  annotatedWithGO (0): gene → GO term
    PATHWAY_REL = 4
    GO_REL      = 0
    target_genes: dict = {}   # target_eid → [(gene_eid, conf), ...]
    target_rel:   dict = {}   # target_eid → new_relation_id (pathway or go)

    for kg_rel, new_rel in ((PATHWAY_REL, pathway_relation_id),
                             (GO_REL,      go_relation_id)):
        mask  = train_triplets[:, 1] == kg_rel
        edges = train_triplets[mask]
        for row in edges:
            gene_eid = int(row[0])
            tgt_eid  = int(row[2])
            conf_val = float(row[3]) if row.shape[0] > 3 else 1.0
            target_genes.setdefault(tgt_eid, []).append((gene_eid, conf_val))
            target_rel[tgt_eid] = new_rel

    if not target_genes:
        print("[pat_pathway] No memberOfPathway or annotatedWithGO edges — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32), set()

    target_ids = sorted(target_genes.keys())
    n_targets  = len(target_ids)
    n_all      = len(all_df)

    # Activation matrix [n_patients, n_targets]
    A_all = np.zeros((n_all, n_targets), dtype=np.float32)
    for t_idx, t_eid in enumerate(target_ids):
        for gene_eid, conf_val in target_genes[t_eid]:
            if gene_eid in eid_to_probe_idx:
                A_all[:, t_idx] += X_all[:, eid_to_probe_idx[gene_eid]] * conf_val

    # Normalize per target using training patient max (leakage-free)
    A_abs   = np.abs(A_all)
    n_train = len(train_df)
    t_max   = A_abs[:n_train].max(axis=0)
    t_max   = np.where(t_max < 1e-8, 1.0, t_max)
    A_norm  = np.clip(A_abs / t_max, 0.0, 1.0)

    MIN_SCORE    = 0.05
    trips: list  = []
    confs: list  = []
    patient_eids: set = set()

    for pat_idx, sample_id in enumerate(all_df.index):
        sid = str(sample_id)
        if sid not in sample_to_eid:
            continue
        pat_eid = sample_to_eid[sid]
        for t_idx, t_eid in enumerate(target_ids):
            score = float(A_norm[pat_idx, t_idx])
            if score >= MIN_SCORE:
                trips.append([pat_eid, target_rel[t_eid], t_eid])
                confs.append(score)
                patient_eids.add(pat_eid)

    if not trips:
        print("[pat_pathway] No patient→(Event|GO) edges above threshold — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32), set()

    arr  = np.array(trips, dtype=np.int64)
    conf = np.array(confs, dtype=np.float32)
    n_pw = int((arr[:, 1] == pathway_relation_id).sum())
    n_go = int((arr[:, 1] == go_relation_id).sum())
    print(f"[pat_pathway] {len(patient_eids)} patients × {n_targets} targets "
          f"→ {n_pw} patient→Event  +  {n_go} patient→GO  (threshold={MIN_SCORE})")
    return arr, conf, patient_eids


def _build_diffcoexpr_triplets(data_dir, entity2id, relation_id_sepsis,
                               relation_id_control, train_triplets,
                               label_map, train_node_ids, train_int_labels,
                               threshold=0.5, top_k=10, max_probes=-1):
    """Build class-differential co-expression edges from TRAINING data only.

    Computes separate Pearson correlation matrices for sepsis and control
    training patients. Adds two new relation types:
      - relation_id_sepsis  : gene pairs with diff = r_sepsis - r_control > +threshold
      - relation_id_control : gene pairs with diff = r_sepsis - r_control < -threshold

    These edges encode coordinated regulation that is CLASS-SPECIFIC — not
    present in the global co-expression and not visible to LR.

    Leakage-free: only training patients used, split by class label.

    Returns
    -------
    trips : np.ndarray [M, 3]   (gene_i, relation_id, gene_j)
    conf  : np.ndarray [M]      |diff| ∈ [threshold, 2]  (clipped to [0,1])
    """
    from pathlib import Path as _Path
    import pandas as _pd

    parts = list(_Path(data_dir).parts)
    if 'graphs' not in parts:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)
    new_parts = ['splits' if p == 'graphs' else p for p in parts]
    if len(new_parts) >= 2:
        del new_parts[-2]
    splits_dir = _Path(*new_parts)

    train_path = splits_dir / 'train_expression.tsv'
    if not train_path.exists():
        print("[diffcoexpr] train_expression.tsv not found — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    train_df = _pd.read_csv(train_path, sep='\t', index_col=0)

    n_probes = train_df.shape[1] if max_probes < 0 else min(max_probes, train_df.shape[1])
    top_probes = train_df.var(axis=0).sort_values(ascending=False).index[:n_probes].tolist()
    train_df = train_df[top_probes]

    # Map probe → entity_id
    probe_to_eid = {}
    for probe in train_df.columns:
        uri = f"http://purl.obolibrary.org/obo/go.owl#Protein_{probe}"
        if uri in entity2id:
            probe_to_eid[probe] = entity2id[uri]

    if len(probe_to_eid) < 2:
        print("[diffcoexpr] fewer than 2 probes matched — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    valid_probes = [p for p in train_df.columns if p in probe_to_eid]

    # Map entity_id → sample_id for training patients
    id2entity_local = {v: k for k, v in entity2id.items()}
    train_sample_ids = []
    for nid in train_node_ids:
        uri = id2entity_local.get(int(nid), '')
        if 'Sample_' in uri:
            train_sample_ids.append(uri.split('Sample_')[-1])
        else:
            train_sample_ids.append(None)

    # Determine integer IDs for disease and control from label_map
    # label_map is label2int: {"control": 0, "disease": 1} or similar
    _ctrl_int = label_map.get("control", 0) if label_map else 0
    _dis_int  = next((v for k, v in label_map.items()
                      if k != "control"), 1) if label_map else 1

    # Split training patients by class
    sepsis_idx  = [i for i, lbl in enumerate(train_int_labels) if int(lbl) == _dis_int
                   and train_sample_ids[i] is not None
                   and train_sample_ids[i] in train_df.index]
    control_idx = [i for i, lbl in enumerate(train_int_labels) if int(lbl) == _ctrl_int
                   and train_sample_ids[i] is not None
                   and train_sample_ids[i] in train_df.index]

    if len(sepsis_idx) < 3 or len(control_idx) < 3:
        print(f"[diffcoexpr] Too few patients per class "
              f"(disease={len(sepsis_idx)}, control={len(control_idx)}) — skipping")
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    sep_samples = [train_sample_ids[i] for i in sepsis_idx]
    ctrl_samples = [train_sample_ids[i] for i in control_idx]

    X_sep  = train_df.loc[sep_samples,  valid_probes].values.T.astype(np.float32)
    X_ctrl = train_df.loc[ctrl_samples, valid_probes].values.T.astype(np.float32)

    def _pearson(X):
        X = X - X.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms = np.where(norms < 1e-8, 1.0, norms)
        X = X / norms
        return X @ X.T

    corr_sep  = _pearson(X_sep)
    corr_ctrl = _pearson(X_ctrl)
    diff = corr_sep - corr_ctrl   # positive = more correlated in sepsis

    n_genes  = len(valid_probes)
    k_actual = min(top_k, n_genes - 1)
    seen     = set()
    trips    = []
    confs    = []

    for i in range(n_genes):
        row = diff[i].copy()
        row[i] = 0.0

        for rel_id, sign in ((relation_id_sepsis, 1), (relation_id_control, -1)):
            signed = row * sign   # positive values are the ones we want
            top_idx = np.argpartition(signed, -k_actual)[-k_actual:]
            for j in top_idx:
                d = float(signed[j])
                if d < threshold:
                    continue
                ei = probe_to_eid[valid_probes[i]]
                ej = probe_to_eid[valid_probes[j]]
                score = float(np.clip(abs(diff[i, j]), 0.0, 1.0))
                for a, b in ((ei, ej), (ej, ei)):
                    key = (a, rel_id, b)
                    if key not in seen:
                        seen.add(key)
                        trips.append([a, rel_id, b])
                        confs.append(score)

    if not trips:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.float32)

    arr  = np.array(trips, dtype=np.int64)
    conf = np.array(confs, dtype=np.float32)
    n_sep  = int((arr[:, 1] == relation_id_sepsis).sum())
    n_ctrl = int((arr[:, 1] == relation_id_control).sum())
    print(f"[diffcoexpr] {len(valid_probes)} probes → "
          f"{n_sep} sepsis-specific  +  {n_ctrl} control-specific edges  "
          f"(threshold={threshold}, top_k={top_k})")
    return arr, conf


def _build_pathway_activation_features(data_dir, entity2id, train_triplets,
                                        embedding_dim, max_probes=-1):
    """Compute pathway-activation patient features from expression + KG structure.

    For each patient p and each pathway pw:
        score[p, pw] = Σ_{g ∈ genes(pw)} expr[p, g] × conf[g→pw]

    Where:
      - expr[p, g]  : z-scored expression of probe g in patient p
                      (fit on training patients only — no leakage)
      - conf[g→pw] : edge confidence from train_triplets for gene→pathway edges
                      (relation memberOfPathway, id=4)
      - genes(pw)   : set of genes connected to pathway pw in the KG

    The resulting matrix [num_patients, num_pathways] is projected to
    embedding_dim via PCA to match the expression stream dimension.

    Returns
    -------
    (expr_pathway_pca, expr_pathway_graph) matching the shape of
    _load_patient_expression output: [num_nodes, embedding_dim] tensors,
    zeros for non-patient nodes.
    Returns (None, None) if data cannot be loaded.
    """
    from pathlib import Path as _Path
    import pandas as _pd
    from sklearn.preprocessing import StandardScaler as _StandardScaler
    from sklearn.decomposition import PCA as _PCA

    parts = list(_Path(data_dir).parts)
    if 'graphs' not in parts:
        return None, None
    new_parts = ['splits' if p == 'graphs' else p for p in parts]
    if len(new_parts) >= 2:
        del new_parts[-2]
    splits_dir = _Path(*new_parts)

    train_path = splits_dir / 'train_expression.tsv'
    if not train_path.exists():
        return None, None

    train_df = _pd.read_csv(train_path, sep='\t', index_col=0)
    dfs = [train_df]
    for split in ('val', 'test'):
        fpath = splits_dir / f'{split}_expression.tsv'
        if fpath.exists():
            dfs.append(_pd.read_csv(fpath, sep='\t', index_col=0))
    all_df = _pd.concat(dfs)
    all_df = all_df[~all_df.index.duplicated(keep='first')]

    n_probes = train_df.shape[1] if max_probes < 0 else min(max_probes, train_df.shape[1])
    top_probes = train_df.var(axis=0).sort_values(ascending=False).index[:n_probes].tolist()
    train_df = train_df[top_probes]
    all_df   = all_df[top_probes]

    scaler = _StandardScaler()
    X_train = scaler.fit_transform(train_df.values).astype(np.float32)
    X_all   = scaler.transform(all_df.values).astype(np.float32)
    sample_ids_all = list(all_df.index)

    # Build probe → entity_id mapping
    probe_to_eid = {}
    for probe in top_probes:
        uri = f"http://purl.obolibrary.org/obo/go.owl#Protein_{probe}"
        if uri in entity2id:
            probe_to_eid[probe] = entity2id[uri]

    # Extract gene→pathway edges (relation id=4: memberOfPathway) from train_triplets
    PATHWAY_REL = 4
    pg_mask = train_triplets[:, 1] == PATHWAY_REL
    pg_edges = train_triplets[pg_mask]   # [E, 3+], col0=gene, col2=pathway

    if len(pg_edges) == 0:
        print("[pathway_activation] No memberOfPathway edges found — skipping")
        return None, None

    # Build {pathway_id: [(gene_eid, conf), ...]}
    pathway_genes: dict = {}
    for row in pg_edges:
        gene_eid = int(row[0])
        pw_eid   = int(row[2])
        conf_val = float(row[3]) if row.shape[0] > 3 else 1.0
        if pw_eid not in pathway_genes:
            pathway_genes[pw_eid] = []
        pathway_genes[pw_eid].append((gene_eid, conf_val))

    # Reverse: entity_id → probe index in X
    eid_to_probe_idx = {}
    for idx, probe in enumerate(top_probes):
        if probe in probe_to_eid:
            eid_to_probe_idx[probe_to_eid[probe]] = idx

    pathway_ids = sorted(pathway_genes.keys())
    n_pathways  = len(pathway_ids)

    if n_pathways < 2:
        print(f"[pathway_activation] Only {n_pathways} pathways — skipping")
        return None, None

    # Compute activation matrix for all patients [n_patients, n_pathways]
    n_all = len(sample_ids_all)
    A_all = np.zeros((n_all, n_pathways), dtype=np.float32)

    for pw_idx, pw_eid in enumerate(pathway_ids):
        for gene_eid, conf_val in pathway_genes[pw_eid]:
            if gene_eid in eid_to_probe_idx:
                probe_idx = eid_to_probe_idx[gene_eid]
                A_all[:, pw_idx] += X_all[:, probe_idx] * conf_val

    # PCA on training patients only, apply to all
    n_train = len(train_df)
    A_train = A_all[:n_train]
    n_comp  = min(embedding_dim, A_train.shape[0] - 1, A_train.shape[1])
    if n_comp < 1:
        print(f"[pathway_activation] Cannot compute PCA (n_comp={n_comp}) — skipping")
        return None, None

    pca = _PCA(n_components=n_comp)
    Z   = pca.fit_transform(A_train)
    Z_all = pca.transform(A_all)
    if n_comp < embedding_dim:
        pad = np.zeros((Z_all.shape[0], embedding_dim - n_comp), dtype=np.float32)
        Z_all = np.concatenate([Z_all, pad], axis=1)

    # Fill output tensors [num_nodes, embedding_dim]
    num_nodes = len(entity2id)
    out = torch.zeros(num_nodes, embedding_dim)
    for i, sample_id in enumerate(sample_ids_all):
        uri = f"http://purl.obolibrary.org/obo/go.owl#Sample_{sample_id}"
        if uri in entity2id:
            out[entity2id[uri]] = torch.from_numpy(Z_all[i])

    n_filled = sum(
        1 for sid in sample_ids_all
        if f"http://purl.obolibrary.org/obo/go.owl#Sample_{sid}" in entity2id
    )
    print(f"[pathway_activation] {n_pathways} pathways × {n_all} patients → "
          f"PCA({n_comp}) — {n_filled} patients filled")

    # Return same shape as _load_patient_expression (pca, graph) — use same for both
    return out, out


def main(args):

    use_cuda = args.gpu >= 0 and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(args.gpu)

    task = args.task
    is_classification = task in ("patient-classification", "node-type-classification")

    # Accept either a bare name (looked up under data/) or a full/relative path
    data_dir = (args.dataset
                if (os.sep in args.dataset or args.dataset.startswith('.'))
                else f'data/{args.dataset}')

    best_mrr = 0
    best_acc = 0.0

    entity2id, relation2id, (train_triplets, train_conf), (valid_triplets, valid_conf), (test_triplets, test_conf) = load_data(data_dir)

    # ── Structural inverse edges (OntOOmicsKG format only) ───────────────────
    # TSVs contain only canonical relation directions to keep LP splits leakage-free.
    # Here we add (t, r + N, h) for every (h, r, t) in each relevant split so that
    # the GNN graph has bidirectional message passing.
    #
    # LP task  : add inverses to train only — val/test are evaluation queries.
    # Clf task : add inverses to all splits — val/test are patient inference edges,
    #            not LP evaluation targets.
    _is_ontoomicskg = os.path.exists(os.path.join(data_dir, 'graph', 'entities.tsv'))
    if _is_ontoomicskg:
        import pandas as _pd
        num_original_relations = len(relation2id)

        # Read symmetric flag from relations.tsv (written by prepare_graph.py).
        # Symmetric PPI relations (hasPhysicalInteractionWith, hasFunctionalInteractionWith)
        # already have both directions in training via symmetry augmentation — their
        # inverse is semantically identical to the forward relation, so no _inv needed.
        # Asymmetric relations get a dedicated r_inv ID = r + num_original_relations.
        _rel_df = _pd.read_csv(os.path.join(data_dir, 'graph', 'relations.tsv'), sep='\t')
        _sym_col = _rel_df.get('symmetric', _pd.Series(0, index=_rel_df.index))
        _symmetric_rel_ids = set(_rel_df.loc[_sym_col.astype(bool), 'id'].tolist())

        # Count only asymmetric relations that get an _inv counterpart
        _asymmetric_rel_ids = [rid for rid in range(num_original_relations)
                               if rid not in _symmetric_rel_ids]
        num_inv_relations = len(_asymmetric_rel_ids)

        # Extend relation2id for asymmetric relations only.
        # IDs are assigned CONSECUTIVELY starting from num_original_relations so that
        # every inverse ID is in range [N, N + num_inv_relations - 1].
        # Using _rid + N (non-consecutive) caused IDs to exceed len(relation2id)-1
        # whenever an asymmetric relation's canonical ID was not 0,1,...,num_inv-1,
        # triggering a CUDA IndexKernel out-of-bounds assertion in distmult.
        _id_to_name = {v: k for k, v in relation2id.items()}
        _asym_to_inv = {_rid: num_original_relations + i
                        for i, _rid in enumerate(_asymmetric_rel_ids)}
        for _rid, _inv_id in _asym_to_inv.items():
            relation2id[_id_to_name[_rid] + "_inv"] = _inv_id

        # Build a mask: for each edge, should we add its inverse?
        # Only edges whose relation is asymmetric get mirrored.
        def _add_inverse_edges(triplets, conf):
            if triplets is None or len(triplets) == 0:
                return triplets, conf
            asym_mask = np.isin(triplets[:, 1], list(_asym_to_inv.keys()))
            asym_trips = triplets[asym_mask]
            inv_rel_ids = np.array([_asym_to_inv[r] for r in asym_trips[:, 1]])
            inv = np.column_stack([
                asym_trips[:, 2],
                inv_rel_ids,
                asym_trips[:, 0],
            ])
            t_out = np.concatenate([triplets, inv], axis=0)
            c_out = (np.concatenate([conf, conf[asym_mask]])
                     if conf is not None else None)
            return t_out, c_out

        # ── Deviation-from-baseline normalization (Option A) ─────────────────
        # Transform patient-gene edge weights from raw log2 expression to
        # tanh(|expr - gene_mean| / gene_std), done BEFORE adding inverse edges
        # so that inverses (gene→patient) inherit the same deviation weights.
        # Only applied when using deviation mode and this is a weighted run.
        if getattr(args, 'edge_weight_mode', '') == 'deviation' and args.weighted:
            _pg_rel_uri = "http://purl.obolibrary.org/obo/go.owl#expressesGeneProduct"
            _pg_rel_ids = {rid for uri, rid in relation2id.items()
                           if 'expressesGeneProduct' in uri}
            train_conf, valid_conf, test_conf = _compute_deviation_weights(
                train_triplets, train_conf,
                valid_triplets, valid_conf,
                test_triplets,  test_conf,
                patient_gene_rel_ids=_pg_rel_ids,
            )

        train_triplets, train_conf = _add_inverse_edges(train_triplets, train_conf)

        if is_classification:
            # Patient inference edges — add inverses for protein→patient message passing
            valid_triplets, valid_conf = _add_inverse_edges(valid_triplets, valid_conf)
            test_triplets,  test_conf  = _add_inverse_edges(test_triplets,  test_conf)
        # LP: val/test are evaluation queries — inverses must NOT be added

        print(f"[structural inverses] {num_original_relations} canonical "
              f"({len(_symmetric_rel_ids)} symmetric kept as-is, "
              f"{num_inv_relations} asymmetric mirrored) → "
              f"{len(relation2id)} total relations")
    else:
        num_original_relations = len(relation2id)

    # Option 2: expression profile as patient initial features (classification + LP)
    # For LP: all patients are in the training graph (transductive) — no leakage.
    # For classification: only train-fold patients have expression in train_expression.tsv.
    expr_pca_matrix = expr_graph_matrix = None
    if _is_ontoomicskg and not args.no_expr:
        expr_pca_matrix, expr_graph_matrix = _load_patient_expression(
            data_dir, entity2id,
            embedding_dim=args.embedding_dim,
            triplets=train_triplets,
            lambda_graph=args.expr_lambda_graph,
        )

    # ── Labels (classification tasks only) ───────────────────────────────────
    label2int = None
    train_node_ids = train_int_labels = None
    val_node_ids   = val_int_labels   = None
    test_node_ids  = test_int_labels  = None
    class_weights  = None
    num_classes = 0

    if is_classification:
        labels_dir = (args.labels_dir
                      if args.labels_dir
                      else os.path.join(data_dir, 'labels'))
        train_node_ids, train_int_labels, label2int = load_node_labels(
            labels_dir, 'train', label2int)
        val_node_ids,   val_int_labels,   label2int = load_node_labels(
            labels_dir, 'val',   label2int)
        test_node_ids,  test_int_labels,  label2int = load_node_labels(
            labels_dir, 'test',  label2int)
        if label2int is None or len(label2int) == 0:
            raise ValueError(f"No labels found in {labels_dir}. "
                             f"Check --labels-dir or ensure labels/ is present.")
        num_classes = len(label2int)
        print(f"Classification: {num_classes} classes — {label2int}")
        print(f"  train labels: {len(train_int_labels) if train_int_labels is not None else 0}")
        print(f"  val   labels: {len(val_int_labels)   if val_int_labels   is not None else 0}")
        print(f"  test  labels: {len(test_int_labels)  if test_int_labels  is not None else 0}")

        # Class weights to handle imbalance (inversely proportional to frequency)
        counts = np.bincount(train_int_labels, minlength=num_classes).astype(float)
        class_weights = torch.tensor(
            len(train_int_labels) / (num_classes * np.maximum(counts, 1)),
            dtype=torch.float)
        print(f"  class weights: {class_weights.tolist()}")

    # ── Node embeddings ───────────────────────────────────────────────────────
    embedding_path = os.path.join(data_dir, 'embeddings', 'node_initial_embeddings.pt')
    if not os.path.exists(embedding_path):  # fallback: old layout without embeddings/ subdir
        embedding_path = os.path.join(data_dir, 'node_initial_embeddings.pt')
    if os.path.exists(embedding_path):
        node_features = load_node_embeddings(embedding_path)
    else:
        num_entities=len(set(entity2id.values()))
        print(f"No pretrained embeddings found at {embedding_path}.")
        print(f"Initializing random embeddings: [{num_entities}, {args.embedding_dim}]")
        torch.manual_seed(args.seed)
        node_features = torch.randn(num_entities, args.embedding_dim) * 0.1

    # Align node_features rows with entity count — LP graphs may have more entities
    # than the embedding file (which was built per fold for patient-classification).
    _num_entities_graph = len(set(entity2id.values()))
    if node_features.shape[0] < _num_entities_graph:
        _n_extra = _num_entities_graph - node_features.shape[0]
        _std = float(node_features.std()) if node_features.numel() > 0 else 0.1
        _extra = torch.randn(_n_extra, node_features.shape[1]) * _std
        node_features = torch.cat([node_features, _extra], dim=0)
        print(f"[warn] node_features padded by {_n_extra} rows "
              f"(embedding file had {node_features.shape[0] - _n_extra}, "
              f"graph has {_num_entities_graph} entities)")
    elif node_features.shape[0] > _num_entities_graph:
        node_features = node_features[:_num_entities_graph]
        print(f"[warn] node_features truncated to {_num_entities_graph} rows "
              f"(embedding file had {node_features.shape[0] + (_num_entities_graph - node_features.shape[0])}, "
              f"graph has {_num_entities_graph} entities)")

    node_features_shape = node_features.shape

    weighted = args.weighted

    use_cuda = args.gpu >= 0 and torch.cuda.is_available()


    # Directed mode (default for OntOOmicsKG): structural inverses already added above.
    # --no-directed (legacy, non-OntOOmicsKG datasets): doubles relation count via graph sampling.
    directed = not args.no_directed
    if _is_ontoomicskg:
        # relation2id already contains canonical + asymmetric inverses.
        # Symmetric relations have no _inv counterpart (forward = inverse semantically).
        # --no-directed must not double again.
        num_relations_model = len(relation2id)
        directed = True  # always directed for OntOOmicsKG; inverses are explicit edges
    else:
        num_relations_model = len(relation2id) if directed else len(relation2id) * 2
    print(f"[{'directed' if directed else 'bidirectional'}] num_relations_model={num_relations_model}")

    # ── KNN patient-patient edges ─────────────────────────────────────────────
    # Adds a new "patient_similarity" relation: each patient connects to its K
    # most similar patients (cosine similarity in PCA expression space).
    # Leakage-free: val/test patients only connect to train (or train+val) patients.
    # Disabled by default (--knn-patients 0).
    _knn_k = getattr(args, 'knn_patients', 0)
    if _knn_k > 0 and is_classification and expr_pca_matrix is not None:
        _knn_rel_id = num_relations_model          # new relation appended at the end
        num_relations_model += 1

        # Train graph: each train patient connects to its K nearest train neighbors
        _kt, _kc = _build_knn_patient_triplets(
            expr_pca_matrix, train_node_ids, train_node_ids, _knn_k, _knn_rel_id)
        if len(_kt):
            train_triplets = np.concatenate([train_triplets, _kt])
            train_conf = (np.concatenate([train_conf, _kc])
                          if train_conf is not None else _kc)

        # Val graph delta: val patients → K nearest train patients only
        if val_node_ids is not None and len(val_node_ids):
            _kt, _kc = _build_knn_patient_triplets(
                expr_pca_matrix, val_node_ids, train_node_ids, _knn_k, _knn_rel_id)
            if len(_kt):
                valid_triplets = np.concatenate([valid_triplets, _kt])
                valid_conf = (np.concatenate([valid_conf, _kc])
                              if valid_conf is not None else _kc)

        # Test graph delta: test patients → K nearest train+val patients
        if test_node_ids is not None and len(test_node_ids):
            _ref_test = np.concatenate([
                train_node_ids,
                val_node_ids if val_node_ids is not None else np.array([], dtype=np.int64),
            ]).astype(np.int64)
            _kt, _kc = _build_knn_patient_triplets(
                expr_pca_matrix, test_node_ids, _ref_test, _knn_k, _knn_rel_id)
            if len(_kt):
                test_triplets = np.concatenate([test_triplets, _kt])
                test_conf = (np.concatenate([test_conf, _kc])
                             if test_conf is not None else _kc)

        print(f"[knn_patients] k={_knn_k}  relation_id={_knn_rel_id}  "
              f"num_relations_model={num_relations_model}  "
              f"train_edges={len(train_triplets)}  val_edges={len(valid_triplets)}")

    # ── Gene co-expression edges ──────────────────────────────────────────────
    # Adds a new "gene_coexpression" relation: genes with |Pearson r| >= threshold
    # across training patients are connected, with |r| as edge confidence.
    # Leakage-free: correlation computed from train_expression.tsv only.
    # Added to train, val, and test graphs (structural KG edges, not patient-specific).
    # Disabled by default (--coexpr-threshold 0.0).
    _coexpr_threshold = getattr(args, 'coexpr_threshold', 0.0)
    _coexpr_top_k     = getattr(args, 'coexpr_top_k', 10)
    if _coexpr_threshold > 0.0 and is_classification and _is_ontoomicskg:
        _coexpr_rel_id = num_relations_model
        num_relations_model += 1
        _ce_trips, _ce_conf = _build_coexpr_triplets(
            data_dir, entity2id, _coexpr_rel_id,
            threshold=_coexpr_threshold, top_k=_coexpr_top_k,
            max_probes=getattr(args, 'max_probes', -1))
        if len(_ce_trips):
            # Add to all graphs — co-expression is a structural property of the KG
            # (computed from training only, so no leakage when applied to all splits)
            train_triplets = np.concatenate([train_triplets, _ce_trips])
            train_conf = (np.concatenate([train_conf, _ce_conf])
                          if train_conf is not None else _ce_conf)
            valid_triplets = np.concatenate([valid_triplets, _ce_trips])
            valid_conf = (np.concatenate([valid_conf, _ce_conf])
                          if valid_conf is not None else _ce_conf)
            test_triplets = np.concatenate([test_triplets, _ce_trips])
            test_conf = (np.concatenate([test_conf, _ce_conf])
                         if test_conf is not None else _ce_conf)

    # ── Differential co-expression edges ─────────────────────────────────────
    # Adds class-specific co-expression edges: protein pairs that are strongly
    # correlated in sepsis patients but not in control (and vice versa).
    # Two new relation types: diffcoexpr_sepsis, diffcoexpr_control.
    # Captures class-specific coordinated regulation — information that
    # global co-expression and LR both miss.
    # Leakage-free: computed from training patients only, split by class.
    # Disabled by default (--diffcoexpr-threshold 0.0).
    _diffcoexpr_threshold = getattr(args, 'diffcoexpr_threshold', 0.0)
    _diffcoexpr_top_k     = getattr(args, 'diffcoexpr_top_k', 10)
    if _diffcoexpr_threshold > 0.0 and is_classification and _is_ontoomicskg:
        _dc_sep_rel_id  = num_relations_model
        _dc_ctrl_rel_id = num_relations_model + 1
        num_relations_model += 2
        _dc_trips, _dc_conf = _build_diffcoexpr_triplets(
            data_dir, entity2id,
            relation_id_sepsis=_dc_sep_rel_id,
            relation_id_control=_dc_ctrl_rel_id,
            train_triplets=train_triplets,
            label_map=label2int,
            train_node_ids=train_node_ids,
            train_int_labels=train_int_labels,
            threshold=_diffcoexpr_threshold,
            top_k=_diffcoexpr_top_k,
            max_probes=getattr(args, 'max_probes', -1))
        if len(_dc_trips):
            train_triplets = np.concatenate([train_triplets, _dc_trips])
            train_conf = (np.concatenate([train_conf, _dc_conf])
                          if train_conf is not None else _dc_conf)
            valid_triplets = np.concatenate([valid_triplets, _dc_trips])
            valid_conf = (np.concatenate([valid_conf, _dc_conf])
                          if valid_conf is not None else _dc_conf)
            test_triplets = np.concatenate([test_triplets, _dc_trips])
            test_conf = (np.concatenate([test_conf, _dc_conf])
                         if test_conf is not None else _dc_conf)

    # ── Pathway activation features ───────────────────────────────────────────
    # Replaces expression stream (expr_pca/expr_graph) with pathway-level
    # activation scores: score[patient, pathway] = Σ expr[g] × conf[g→pathway]
    # for all genes g connected to that pathway in the KG.
    # Captures coordinated pathway dysregulation — information LR cannot see
    # from individual gene expression alone.
    # Leakage-free: z-score + PCA fit on training patients only.
    # Disabled by default (--pathway-activation flag).
    if getattr(args, 'pathway_activation', False) and is_classification and _is_ontoomicskg:
        _pw_pca, _pw_graph = _build_pathway_activation_features(
            data_dir, entity2id, train_triplets,
            embedding_dim=args.embedding_dim,
            max_probes=getattr(args, 'max_probes', -1))
        if _pw_pca is not None:
            # Replace expression stream with pathway activations
            expr_pca_matrix   = _pw_pca
            expr_graph_matrix = _pw_graph
            print("[pathway_activation] Replaced expression stream with pathway activations")
        else:
            print("[pathway_activation] Failed to compute — keeping original expression stream")

    # ── Pathway augmentation (concatenate, not replace) ───────────────────────
    # Computes pathway activation scores and CONCATENATES them to the existing
    # PCA expression features instead of replacing them.
    # Final features: [PCA_expr(embedding_dim) | pathway_scores(embedding_dim)]
    # The model receives the original expression signal PLUS the KG-derived
    # pathway signal — neither destroys the other.
    # Disabled by default (--pathway-augment flag).
    if getattr(args, 'pathway_augment', False) and is_classification and _is_ontoomicskg:
        if expr_pca_matrix is not None:
            _pw_pca, _pw_graph = _build_pathway_activation_features(
                data_dir, entity2id, train_triplets,
                embedding_dim=args.embedding_dim,
                max_probes=getattr(args, 'max_probes', -1))
            if _pw_pca is not None:
                if expr_graph_matrix is None:
                    expr_graph_matrix = expr_pca_matrix
                # Concatenate PCA + pathway scores along feature dim
                _aug_pca   = torch.cat([expr_pca_matrix,   _pw_pca],   dim=1)
                _aug_graph = torch.cat([expr_graph_matrix, _pw_graph], dim=1)
                # Project back to embedding_dim so WRGCN forward() x + expr_vecs
                # doesn't crash (x has shape [N, embedding_dim]).
                # Linear projection is non-trainable (fixed PCA-style reduction).
                _aug_dim = _aug_pca.shape[1]
                import numpy as _np
                from sklearn.decomposition import PCA as _PCA2
                _n_train_pat = int((expr_pca_matrix.abs().sum(1) > 0).sum().item())
                _n_comp = min(args.embedding_dim, _n_train_pat - 1, _aug_dim)
                if _n_comp >= 1:
                    _pca2 = _PCA2(n_components=_n_comp)
                    _nonzero = _aug_pca.abs().sum(1) > 0
                    _train_rows = _aug_pca[_nonzero].numpy()
                    _pca2.fit(_train_rows)
                    _proj = torch.from_numpy(
                        _pca2.transform(_aug_pca.numpy()).astype(_np.float32))
                    if _n_comp < args.embedding_dim:
                        _pad = torch.zeros(_proj.shape[0], args.embedding_dim - _n_comp)
                        _proj = torch.cat([_proj, _pad], dim=1)
                    # Apply same projection to graph stream
                    _proj_graph = torch.from_numpy(
                        _pca2.transform(_aug_graph.numpy()).astype(_np.float32))
                    if _n_comp < args.embedding_dim:
                        _pad = torch.zeros(_proj_graph.shape[0], args.embedding_dim - _n_comp)
                        _proj_graph = torch.cat([_proj_graph, _pad], dim=1)
                    expr_pca_matrix   = _proj
                    expr_graph_matrix = _proj_graph
                    print(f"[pathway_augment] Concatenated ({_aug_dim}d) → PCA({_n_comp}) "
                          f"→ {expr_pca_matrix.shape[1]}d  (embedding_dim={args.embedding_dim})")
                else:
                    print("[pathway_augment] Not enough samples for PCA — skipping augment")
            else:
                print("[pathway_augment] Failed to compute — keeping original expression stream")
        else:
            print("[pathway_augment] No expression matrix available — skipping")

    # ── Patient→Pathway edges ─────────────────────────────────────────────────
    # Adds direct patient↔pathway edges to the KG weighted by expression
    # activation: score[patient, pathway] = |Σ expr[gene] × conf[gene→pathway]|
    # normalized per pathway using training patient statistics (leakage-free).
    #
    # Two benefits over current design:
    #   1. Interpretability: GNN explanations can now surface pathway-level
    #      chains (patient → pathway → ...) rather than only gene neighbors.
    #   2. Signal: message-passing directly from patients to pathway nodes
    #      captures coordinated dysregulation as graph structure.
    #
    # Disabled by default (--patient-pathway-edges flag).
    if getattr(args, 'patient_pathway_edges', False) and is_classification and _is_ontoomicskg:
        _pp_pathway_rel_id = num_relations_model       # patient → Event (Reactome)
        _pp_go_rel_id      = num_relations_model + 1   # patient → GO term
        num_relations_model += 2
        _pp_trips, _pp_conf, _pp_eids = _build_patient_pathway_triplets(
            data_dir, entity2id, train_triplets,
            pathway_relation_id=_pp_pathway_rel_id,
            go_relation_id=_pp_go_rel_id,
            max_probes=getattr(args, 'max_probes', -1))
        if len(_pp_trips):
            _train_set = set(train_node_ids.tolist())
            _val_set   = set(val_node_ids.tolist()) if val_node_ids is not None else set()
            _test_set  = set(test_node_ids.tolist())
            _tr_mask = np.isin(_pp_trips[:, 0], list(_train_set))
            _vl_mask = np.isin(_pp_trips[:, 0], list(_val_set))
            _te_mask = np.isin(_pp_trips[:, 0], list(_test_set))
            if _tr_mask.any():
                train_triplets = np.concatenate([train_triplets, _pp_trips[_tr_mask]])
                train_conf = (np.concatenate([train_conf, _pp_conf[_tr_mask]])
                              if train_conf is not None else _pp_conf[_tr_mask])
            if _vl_mask.any():
                valid_triplets = np.concatenate([valid_triplets, _pp_trips[_vl_mask]])
                valid_conf = (np.concatenate([valid_conf, _pp_conf[_vl_mask]])
                              if valid_conf is not None else _pp_conf[_vl_mask])
            if _te_mask.any():
                test_triplets = np.concatenate([test_triplets, _pp_trips[_te_mask]])
                test_conf = (np.concatenate([test_conf, _pp_conf[_te_mask]])
                             if test_conf is not None else _pp_conf[_te_mask])
            print(f"[pat_pathway] event_rel={_pp_pathway_rel_id}  go_rel={_pp_go_rel_id}  "
                  f"train_edges_added={_tr_mask.sum()}  "
                  f"val_edges_added={_vl_mask.sum()}  "
                  f"test_edges_added={_te_mask.sum()}")

    # ── Class virtual nodes ───────────────────────────────────────────────────
    # One virtual node per class (e.g. IDs N and N+1 for binary classification).
    # Bidirectional edges connect each TRAINING patient to its class virtual node
    # with confidence 1.0.  The virtual node acts as a persistent class-level
    # memory: it aggregates within-class topology across every message-passing
    # layer, giving the model an explicit class representation even with only
    # 35 labeled patients.
    # Val/test patients are NOT connected (no label leakage).
    # Disabled by default (--class-virtual-nodes flag).
    _cvn_node_ids = []   # virtual node IDs — excluded from classify() call later
    _use_cvn = getattr(args, 'class_virtual_nodes', False)
    if _use_cvn and is_classification and num_classes > 0:
        _cvn_rel_id    = num_relations_model
        num_relations_model += 1
        _cvn_node_base = node_features.shape[0]   # first virtual node ID

        # Extend node_features with zero rows (WRGCN's PCA init will leave them
        # at zero, which is fine — they learn from aggregated patient messages)
        _vn_feats  = torch.zeros(num_classes, node_features.shape[1])
        node_features      = torch.cat([node_features, _vn_feats], dim=0)
        node_features_shape = node_features.shape

        # Extend expression matrices with zero rows so that indexing by virtual
        # node IDs does not go out of bounds in WRGCN.forward()
        if expr_pca_matrix is not None:
            _vn_expr = torch.zeros(num_classes, expr_pca_matrix.shape[1])
            expr_pca_matrix = torch.cat([expr_pca_matrix, _vn_expr], dim=0)
        if expr_graph_matrix is not None:
            _vn_expr = torch.zeros(num_classes, expr_graph_matrix.shape[1])
            expr_graph_matrix = torch.cat([expr_graph_matrix, _vn_expr], dim=0)

        # Build bidirectional class edges for training patients only
        _cvn_trips = []
        _cvn_confs = []
        for _pid, _lbl in zip(train_node_ids, train_int_labels):
            _vn_id = _cvn_node_base + int(_lbl)
            _cvn_trips.extend([
                [int(_pid), _cvn_rel_id, _vn_id],   # patient → class node
                [_vn_id, _cvn_rel_id, int(_pid)],   # class node → patient
            ])
            _cvn_confs.extend([1.0, 1.0])

        _cvn_arr   = np.array(_cvn_trips, dtype=np.int64)
        _cvn_conf_arr = np.array(_cvn_confs, dtype=np.float32)
        train_triplets = np.concatenate([train_triplets, _cvn_arr])
        train_conf = (np.concatenate([train_conf, _cvn_conf_arr])
                      if train_conf is not None else _cvn_conf_arr)

        _cvn_node_ids = list(range(_cvn_node_base, _cvn_node_base + num_classes))
        print(f"[class_virtual_nodes] {num_classes} virtual nodes  "
              f"(IDs {_cvn_node_base}–{_cvn_node_base+num_classes-1})  "
              f"relation_id={_cvn_rel_id}  num_relations_model={num_relations_model}")

    # Initialize your RGCN
    model_name = args.modelname
    _dataset_basename = os.path.basename(args.dataset.rstrip("/\\"))
    _emb_init = getattr(args, 'embedding_init', 'random')
    _clf_type = "mlp" if getattr(args, 'classifier_hidden_dim', 0) > 0 else "linear"
    file_tag = args.model_tag if args.model_tag else f"{model_name}_{args.score}_{_dataset_basename}_{_emb_init}_{_clf_type}"

    # ── PCA pre-processing for EGAT/WSGAT ─────────────────────────────────────
    # WRGCN applies PCA internally; EGAT/WSGAT receive node_features directly.
    # To ensure the same initialization across all models, pre-apply PCA here
    # when embedding_init=pca so all models start from the same representation.
    if _emb_init == "pca" and model_name in ("EGAT", "WSGAT") and node_features.shape[1] == 1024:
        import numpy as _np
        from sklearn.decomposition import PCA as _PCA
        _nf = node_features.float()
        _emb_d = args.embedding_dim
        _protein_mask = _nf[:, 768:].abs().sum(1) > 0
        _text_mask = (_nf[:, :768].abs().sum(1) > 0) & (_nf[:, 768:].abs().sum(1) == 0)
        with torch.no_grad():
            _proj_rand = torch.nn.Linear(1024, _emb_d, bias=False)
            torch.nn.init.xavier_uniform_(_proj_rand.weight)
            _projected = _proj_rand(_nf)
        if _protein_mask.any():
            _pf = _nf[_protein_mask].numpy()
            _nc = min(_emb_d, _pf.shape[0] - 1, _pf.shape[1])
            _rp = _PCA(n_components=_nc).fit_transform(_pf).astype(_np.float32)
            if _nc < _emb_d:
                _rp = _np.concatenate([_rp, _np.zeros((_rp.shape[0], _emb_d - _nc), dtype=_np.float32)], axis=1)
            _projected[_protein_mask] = torch.from_numpy(_rp)
        if _text_mask.any():
            _tf = _nf[_text_mask, :768].numpy()
            _nc = min(_emb_d, _tf.shape[0] - 1, _tf.shape[1])
            _rt = _PCA(n_components=_nc).fit_transform(_tf).astype(_np.float32)
            if _nc < _emb_d:
                _rt = _np.concatenate([_rt, _np.zeros((_rt.shape[0], _emb_d - _nc), dtype=_np.float32)], axis=1)
            _projected[_text_mask] = torch.from_numpy(_rt)
        node_features = _projected
        node_features_shape = node_features.shape
        print(f"[{model_name}] PCA init applied → node_features shape: {node_features.shape}")

    model = None
    if(model_name=="RGCN"):
        model = RGCN(
            num_entities=node_features_shape[0],
            num_relations=num_relations_model,
            num_bases=args.n_bases,
            dropout=args.dropout,
            node_features=node_features,
            embedding_dim=args.embedding_dim,
            num_layers=args.numhops,
            num_classes=num_classes,
        )
    if(model_name=="WRGCN"):
        model = WRGCN(
            num_entities=node_features_shape[0],
            num_relations=num_relations_model,
            num_bases=args.n_bases,
            dropout=args.dropout,
            node_features=node_features,
            embedding_dim=args.embedding_dim,
            num_layers=args.numhops,
            edge_weight_mode=args.edge_weight_mode,
            num_classes=num_classes,
            expr_features_pca=expr_pca_matrix,
            expr_features_graph=expr_graph_matrix,
            expr_alpha=args.expr_alpha,
            classifier_hidden_dim=args.classifier_hidden_dim,
            embedding_init=getattr(args, 'embedding_init', 'random'),
        )
    if(model_name=="EGAT"):
        model = EGATWrapper(
            node_features=node_features,
            num_relations=num_relations_model,
            embedding_dim=args.embedding_dim,
            dropout=args.dropout,
            num_layers=args.numhops,
            num_classes=num_classes,
            expr_features_pca=expr_pca_matrix,
            expr_features_graph=expr_graph_matrix,
            expr_alpha=args.expr_alpha,
            classifier_hidden_dim=args.classifier_hidden_dim,
            embedding_init=getattr(args, 'embedding_init', 'random'),
        )
    if(model_name=="WSGAT"):
        model = WSGATWrapper(
            node_features=node_features,
            embedding_dim=args.embedding_dim,
            num_relations=num_relations_model,
            dropout=args.dropout,
            num_layers=args.numhops,
            num_classes=num_classes,
            expr_features_pca=expr_pca_matrix,
            expr_features_graph=expr_graph_matrix,
            expr_alpha=args.expr_alpha,
            classifier_hidden_dim=args.classifier_hidden_dim,
            embedding_init=getattr(args, 'embedding_init', 'random'),
        )
    if(model_name=="RGAT"):
        model = RGAT(
            num_entities=node_features_shape[0],
            num_relations=num_relations_model,
            num_bases=args.n_bases,
            dropout=args.dropout,
            node_features=node_features,
            embedding_dim=args.embedding_dim,
            num_layers=args.numhops,
            num_classes=num_classes,
            expr_features_pca=expr_pca_matrix,
            expr_features_graph=expr_graph_matrix,
            expr_alpha=args.expr_alpha,
            classifier_hidden_dim=args.classifier_hidden_dim,
            embedding_init=getattr(args, 'embedding_init', 'random'),
        )
    if model is None:
        raise ValueError(f"Unknown modelname '{model_name}'. "
                         f"Choices: RGCN, WRGCN, EGAT, WSGAT, RGAT")

    # RGCN has no edge-weight pathway — always force unweighted
    if model_name == "RGCN" and weighted:
        print("[RGCN] --weighted flag ignored: RGCN uses edge_norm only, not edge_weight.")
        weighted = False

    # Use node_features_shape[0] so virtual class nodes (if added) are included
    num_nodes = node_features_shape[0]
    sampling  = args.sampling

    # ── Build graphs ──────────────────────────────────────────────────────────
    # For link prediction: one graph from train triplets (used for all splits).
    # For classification: three graphs — train-only, train+val, train+test —
    # so that val/test patients can propagate their inference edges.
    def _build_directed(triplets, conf):
        if sampling == "neighbors":
            return build_test_graph_directed_neighbors(
                num_nodes, num_relations_model, triplets, conf,
                max_edges=args.test_graph_size)
        return build_test_graph_directed(
            num_nodes, num_relations_model, triplets, conf,
            max_edges=args.test_graph_size)

    if directed:
        all_true_set = build_all_true_set(train_triplets, valid_triplets, test_triplets)
        print(f"[directed] all_true_set size: {len(all_true_set)}")
        train_graph = _build_directed(train_triplets, train_conf)
        if is_classification:
            val_graph  = _build_directed(
                np.concatenate([train_triplets, valid_triplets]),
                np.concatenate([train_conf, valid_conf])
                if train_conf is not None and valid_conf is not None else None)
            test_graph_clf = _build_directed(
                np.concatenate([train_triplets, test_triplets]),
                np.concatenate([train_conf, test_conf])
                if train_conf is not None and test_conf is not None else None)
        else:
            test_graph = train_graph   # link-prediction reuses train graph
    else:
        all_true_set = None
        train_graph = build_test_graph(
            num_nodes, len(relation2id), train_triplets, train_conf,
            max_edges=args.test_graph_size, relation2id=relation2id)
        if is_classification:
            val_graph = build_test_graph(
                num_nodes, len(relation2id),
                np.concatenate([train_triplets, valid_triplets]),
                np.concatenate([train_conf, valid_conf])
                if train_conf is not None and valid_conf is not None else None,
                max_edges=args.test_graph_size, relation2id=relation2id)
            test_graph_clf = build_test_graph(
                num_nodes, len(relation2id),
                np.concatenate([train_triplets, test_triplets]),
                np.concatenate([train_conf, test_conf])
                if train_conf is not None and test_conf is not None else None,
                max_edges=args.test_graph_size, relation2id=relation2id)
        test_graph = train_graph

    # ── For link prediction: wrap triplets as tensors ─────────────────────────
    if not is_classification:
        all_triplets = torch.LongTensor(
            np.concatenate((train_triplets, valid_triplets, test_triplets)))
        valid_triplets_t = torch.LongTensor(valid_triplets)
        test_triplets_t  = torch.LongTensor(test_triplets)
        test_conf_tensor = torch.FloatTensor(test_conf) if test_conf is not None else None

    if is_classification and hasattr(model, 'entity_embedding'):
        # entity_embedding is now 150-dim (projected from ProtBERT/BioBERT at init).
        # Trainable but with:
        #   - weight_decay=0: val/test nodes receive no gradient — decay would shrink them
        #   - lr×0.1: slower updates — LP signal guides gene/GO embeddings, not 35 patients alone
        emb_params   = list(model.entity_embedding.parameters())
        other_params = [p for n, p in model.named_parameters()
                        if 'entity_embedding' not in n]
        optimizer = torch.optim.Adam([
            {'params': emb_params,   'lr': args.lr * 0.1, 'weight_decay': 0.0},
            {'params': other_params, 'lr': args.lr,       'weight_decay': args.regularization},
        ])
    else:
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.regularization
        )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=args.lr_decay_factor,
        patience=args.lr_patience, min_lr=args.min_lr, verbose=True)

    print(model)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {n_params:,}")

    if use_cuda:
        model.cuda()

    # Checkpoint tag always includes all variable hyperparameters so parallel runs never collide.
    # file_tag may come from --model-tag (set by run_cv.py) and not contain these fields.
    _clf_suffix = f"_clf{args.classifier_hidden_dim}" if is_classification else ""
    _supcon_lam  = getattr(args, 'supcon_lambda', 0.0)
    _supcon_temp = getattr(args, 'supcon_temperature', 0.07)
    _supcon_suffix = f"_sc{_supcon_lam}_t{_supcon_temp}" if _supcon_lam > 0 else ""
    _nc_suffix = f"_c{num_classes}" if is_classification and num_classes > 0 else ""
    _ckpt_tag = f"{file_tag}_{_emb_init}{_nc_suffix}{_clf_suffix}{_supcon_suffix}"

    # Remove stale checkpoint before training so test always uses the freshly trained model
    _stale_ckpt = f"./output/{_ckpt_tag}t_best_model.pth"
    if os.path.exists(_stale_ckpt):
        os.remove(_stale_ckpt)
        print(f"[checkpoint] Removed stale checkpoint: {_stale_ckpt}")

    training_log = []
    train_start_total = time.time()
    es_counter = 0   # early-stopping counter

    use_amp = use_cuda
    scaler  = GradScaler('cuda', enabled=use_amp)

    val_metric_key = "val_acc" if is_classification else "val_mrr"

    for epoch in trange(1, (args.n_epochs + 1), desc='Epochs', position=0):
        t0 = time.time()
        model.train()
        optimizer.zero_grad()

        if is_classification:
            with autocast('cuda', enabled=use_amp):
                loss = train_classification(
                    model, train_graph, train_node_ids, train_int_labels,
                    use_cuda, weighted=weighted, class_weights=class_weights,
                    reg_ratio=args.regularization,
                    lp_triplets=train_triplets if args.lp_lambda > 0.0 else None,
                    lp_lambda=args.lp_lambda,
                    lp_batch_size=args.lp_batch_size,
                    num_entities=num_nodes)
        else:
            # train() manages its own autocast internally
            loss = train(train_triplets, train_conf, model, use_cuda,
                         batch_size=args.graph_batch_size,
                         split_size=args.graph_split_size,
                         negative_sample=args.negative_sample,
                         reg_ratio=args.regularization,
                         num_entities=num_nodes,
                         num_relations=num_relations_model,
                         weighted=weighted,
                         directed=directed,
                         all_true_set=all_true_set, sampling=sampling,
                         epoch=epoch, max_epochs=args.n_epochs,
                         use_amp=use_amp)

        if torch.isnan(loss) or torch.isinf(loss):
            print("Loss exploded:", loss.item())
            exit()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
        scaler.step(optimizer)
        scaler.update()
        epoch_train_time = time.time() - t0

        current_lr = optimizer.param_groups[0]['lr']
        val_metric_log = ''
        val_auc_log    = ''

        if epoch % args.evaluate_every == 0:
            tqdm.write(f"Train Loss {loss.item():.6f}  LR {current_lr:.2e}  Epoch {epoch}")
            if use_cuda:
                torch.cuda.empty_cache()

            if is_classification:
                val_acc, val_auc = valid_classification(
                    model, val_graph, val_node_ids, val_int_labels,
                    use_cuda, weighted=weighted)
                # Use AUC for early stopping when available (more robust than acc)
                val_metric = val_auc if val_auc is not None else val_acc
                _auc_str = f"{val_auc:.4f}" if val_auc is not None else "N/A"
                tqdm.write(f"  Val acc: {val_acc:.4f}  auc: {_auc_str}")
                scheduler.step(1.0 - val_metric)
                improved = val_metric > best_acc + args.early_stop_delta
                if improved:
                    best_acc = val_metric
                val_metric_log = val_acc
                val_auc_log    = val_auc if val_auc is not None else ''
            else:
                val_metric = valid(valid_triplets_t, model, test_graph, all_triplets,
                                   use_cuda, weighted=weighted)
                scheduler.step(1.0 - val_metric)
                improved = val_metric > best_mrr + args.early_stop_delta
                if improved:
                    best_mrr = val_metric
                val_metric_log = val_metric

            if improved:
                es_counter = 0
                os.makedirs("./output", exist_ok=True)
                _ckpt_path = f"./output/{_ckpt_tag}t_best_model.pth"
                torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, _ckpt_path)
                assert os.path.exists(_ckpt_path), f"Checkpoint save failed: {_ckpt_path}"
            else:
                es_counter += 1
                tqdm.write(f"  No improvement ({es_counter}/{args.early_stop_patience}) "
                           f"best={best_acc if is_classification else best_mrr:.4f}")
                if es_counter >= args.early_stop_patience:
                    tqdm.write(f"Early stopping at epoch {epoch}")
                    log_entry = {
                        'epoch':              epoch,
                        'train_loss':         round(loss.item(), 6),
                        val_metric_key:       val_metric_log,
                        'epoch_train_time_s': round(epoch_train_time, 3),
                    }
                    if is_classification:
                        log_entry['val_auc'] = val_auc_log
                    training_log.append(log_entry)
                    break
        else:
            scheduler.step(loss.item())

        log_entry = {
            'epoch':              epoch,
            'train_loss':         round(loss.item(), 6),
            val_metric_key:       val_metric_log,
            'epoch_train_time_s': round(epoch_train_time, 3),
        }
        if is_classification:
            log_entry['val_auc'] = val_auc_log
        training_log.append(log_entry)

    total_train_time = time.time() - train_start_total
    print(f"Total training time: {total_train_time:.1f}s ({total_train_time/3600:.2f}h)")

    os.makedirs("./output", exist_ok=True)
    curves_path = f"./output/training_curves_{file_tag}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    curve_fields = ['epoch', 'train_loss', val_metric_key, 'epoch_train_time_s']
    if is_classification:
        curve_fields.insert(3, 'val_auc')   # epoch, loss, val_acc, val_auc, time
    with open(curves_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=curve_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(training_log)
    print(f"Training curves saved to: {curves_path}")

    checkpoint_path = f"./output/{_ckpt_tag}t_best_model.pth"
    if not os.path.exists(checkpoint_path):
        print("Warning: no checkpoint saved (model never improved on validation). "
              "Evaluating with final model weights.")
    else:
        checkpoint = torch.load(checkpoint_path)
        try:
            model.load_state_dict(checkpoint['state_dict'])
        except RuntimeError as _e:
            print(f"Warning: checkpoint architecture mismatch — loading with strict=False.\n  {_e}")
            model.load_state_dict(checkpoint['state_dict'], strict=False)
    model.eval()

    if use_cuda:
        model.cuda()

    if is_classification:
        # results/ for metrics JSON, output/ for predictions CSV
        results_dir = (args.results_dir if args.results_dir
                       else os.path.join(".", "results", "gnn", _dataset_basename))
        test_classification(
            model, test_graph_clf, test_node_ids, test_int_labels,
            use_cuda, weighted=weighted,
            label2int=label2int, model_name=file_tag,
            output_dir="./output", results_dir=results_dir,
            training_time_s=total_train_time)

        # ── Correct & Smooth post-processing (Huang et al., ICLR 2021) ─────────
        # Applies two LP passes on top of the GNN predictions without retraining:
        #   1. Correct: spread residual train errors through the graph
        #   2. Smooth:  smooth final predictions via neighbourhood correlation
        # Disabled by default (--cs-correction flag).
        if getattr(args, 'cs_correction', False):
            try:
                from torch_geometric.nn import CorrectAndSmooth as _CAS
                _cs_device = torch.device('cuda' if use_cuda else 'cpu')
                model.eval()

                # All patient nodes used for C&S (train + val + test, but exclude
                # virtual class nodes if they were added)
                _cs_all_ids  = np.concatenate([train_node_ids, test_node_ids])
                if val_node_ids is not None:
                    _cs_all_ids = np.concatenate([train_node_ids, val_node_ids, test_node_ids])

                with torch.no_grad():
                    _cs_entity = test_graph_clf.entity.to(_cs_device)
                    _cs_ei     = test_graph_clf.edge_index.to(_cs_device)
                    _cs_et     = test_graph_clf.edge_type.to(_cs_device)
                    _cs_ew     = getattr(test_graph_clf, 'edge_weight', None)
                    if _cs_ew is not None:
                        _cs_ew = _cs_ew.to(_cs_device)
                    _cs_en = test_graph_clf.edge_norm.to(_cs_device)

                    if weighted and _cs_ew is not None:
                        _cs_emb = model(_cs_entity, _cs_ei, _cs_et, edge_weight=_cs_ew)
                    else:
                        _cs_emb = model(_cs_entity, _cs_ei, _cs_et, edge_norm=_cs_en)

                    # Soft probs for all patient nodes (excludes virtual nodes)
                    _cs_patient_t = torch.LongTensor(_cs_all_ids).to(_cs_device)
                    _cs_probs_all = model.classify(_cs_emb, _cs_patient_t).cpu()  # [N_all, C]

                # y_soft over all graph nodes: uniform for non-patients
                _cs_N      = _cs_entity.shape[0]
                _cs_ysoft  = torch.full((_cs_N, num_classes), 1.0 / num_classes)
                _cs_ysoft[_cs_all_ids] = _cs_probs_all

                # One-hot train labels
                _cs_ytrain = torch.zeros(len(train_node_ids), num_classes)
                for _ci, _cl in enumerate(train_int_labels):
                    _cs_ytrain[_ci, int(_cl)] = 1.0

                _cs = _CAS(
                    num_correction_layers=getattr(args, 'cs_correction_layers', 50),
                    alpha=getattr(args, 'cs_alpha', 0.5),
                    num_smoothing_layers=getattr(args, 'cs_smoothing_layers', 50),
                    autoscale=True,
                )
                _cs_ei_cpu = test_graph_clf.edge_index.cpu()
                _cs_train_t = torch.LongTensor(train_node_ids)
                _cs_ysoft = _cs.correct(_cs_ysoft, _cs_ytrain, _cs_train_t, _cs_ei_cpu)
                _cs_ysoft = _cs.smooth(_cs_ysoft, _cs_ytrain, _cs_train_t, _cs_ei_cpu)

                # Extract test predictions
                _cs_test_probs = _cs_ysoft[test_node_ids].numpy()
                _cs_test_preds = _cs_test_probs.argmax(axis=1)
                int2label = {v: k for k, v in label2int.items()} if label2int else {}
                target_names = [int2label.get(i, str(i)) for i in range(num_classes)]
                _cs_metrics = _compute_clf_metrics(
                    test_int_labels, _cs_test_preds, _cs_test_probs, target_names)
                print("\n[C&S] Post-processing results:")
                for _k, _v in _cs_metrics.items():
                    if _k != "per_class":
                        print(f"  {_k}: {_v}")
                _cs_json = os.path.join(results_dir, f"{file_tag}_cs_results.json")
                with open(_cs_json, "w") as _f:
                    json.dump({"test_cs": _cs_metrics}, _f, indent=2)
                print(f"[C&S] Results saved → {_cs_json}")
            except ImportError:
                print("[C&S] torch_geometric.nn.CorrectAndSmooth not available — skipping.")
            except Exception as _cs_exc:
                print(f"[C&S] Failed: {_cs_exc}")

        # ── Post-hoc interpretability ─────────────────────────────────
        id2entity   = {v: k for k, v in entity2id.items()}
        # Start from original relation2id, then add names for any augmented
        # relation IDs added during training (coexpr, diffcoexpr, knn, cvn,
        # patient-pathway). These IDs are not in the original dict.
        id2relation = {v: k for k, v in relation2id.items()}
        _aug_rel_names = {}
        if '_coexpr_rel_id'      in dir(): _aug_rel_names[_coexpr_rel_id]      = "coexpression"
        if '_dc_sep_rel_id'      in dir(): _aug_rel_names[_dc_sep_rel_id]      = "diffcoexpr_disease"
        if '_dc_ctrl_rel_id'     in dir(): _aug_rel_names[_dc_ctrl_rel_id]     = "diffcoexpr_control"
        if '_knn_rel_id'         in dir(): _aug_rel_names[_knn_rel_id]         = "patient_similarity"
        if '_cvn_rel_id'         in dir(): _aug_rel_names[_cvn_rel_id]         = "classVirtualNode"
        if '_pp_pathway_rel_id'  in dir(): _aug_rel_names[_pp_pathway_rel_id]  = "patient_to_event"
        if '_pp_go_rel_id'       in dir(): _aug_rel_names[_pp_go_rel_id]       = "patient_to_go"
        id2relation.update(_aug_rel_names)
        try:
            raw_exp = model.explain(
                test_graph_clf, test_node_ids, use_cuda, weighted=weighted)

            # Get predictions for label annotation in the explanation JSON
            _int2label = {v: k for k, v in label2int.items()} if label2int else {}
            with torch.no_grad():
                _dev = torch.device('cuda' if use_cuda else 'cpu')
                _ew  = getattr(test_graph_clf, 'edge_weight', None)
                if _ew is not None:
                    _ew = _ew.to(_dev)
                _emb_exp = model(
                    test_graph_clf.entity.to(_dev),
                    test_graph_clf.edge_index.to(_dev),
                    test_graph_clf.edge_type.to(_dev),
                    edge_weight=_ew)
                _nids_t  = torch.LongTensor(test_node_ids).to(_dev)
                _preds   = model.classifier(_emb_exp[_nids_t]).argmax(dim=-1).cpu().numpy()
            _nid_to_true = {nid: _int2label.get(int(test_int_labels[i]), str(test_int_labels[i]))
                            for i, nid in enumerate(test_node_ids)}
            _nid_to_pred = {nid: _int2label.get(int(_preds[i]), str(_preds[i]))
                            for i, nid in enumerate(test_node_ids)}

            # Each edge carries a per-patient gradient-based importance score.
            # Select top-K per relation type so 2-hop edges (GO/pathway) are not
            # crowded out by higher-gradient 1-hop patient-gene edges.
            _TOP_K_PER_REL = 20
            uri_exp = {}
            for nid, edges in raw_exp.items():
                node_uri = id2entity.get(nid, str(nid))

                from collections import defaultdict as _dd
                by_rel = _dd(list)
                for e in edges:
                    by_rel[e["edge_type"]].append(e)
                selected = []
                for rel_edges in by_rel.values():
                    rel_edges.sort(key=lambda e: e["importance"], reverse=True)
                    selected.extend(rel_edges[:_TOP_K_PER_REL])
                selected.sort(key=lambda e: e["importance"], reverse=True)

                enriched = [
                    {
                        "src_uri":    id2entity.get(e["src"],        str(e["src"])),
                        "dst_uri":    id2entity.get(e["dst"],        str(e["dst"])),
                        "relation":   id2relation.get(e["edge_type"], str(e["edge_type"])),
                        "importance": e["importance"],
                    }
                    for e in selected
                ]
                uri_exp[node_uri] = {
                    "true_label": _nid_to_true.get(nid, "unknown"),
                    "pred_label": _nid_to_pred.get(nid, "unknown"),
                    "edges": enriched,
                }

            explain_dir = os.path.join(results_dir, "explanations")
            os.makedirs(explain_dir, exist_ok=True)
            exp_path = os.path.join(explain_dir, f"{file_tag}_explanations.json")
            with open(exp_path, "w") as f:
                json.dump(uri_exp, f, indent=2)
            print(f"Explanations saved to: {exp_path}")
        except Exception as exc:
            print(f"[WARN] Interpretability failed: {exc}")
    else:
        id2relation    = {v: k for k, v in relation2id.items()}
        lp_results_dir = (args.results_dir if args.results_dir
                          else os.path.join(".", "results", "gnn", _dataset_basename))
        test(test_triplets_t, model, test_graph, all_triplets, use_cuda,
             weighted=weighted, relation_map=id2relation, model_name=file_tag,
             output_dir=lp_results_dir, test_conf=test_conf_tensor)
    



if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Execution Models')

    parser.add_argument("--config", type=str, default=None,
                        help="Path to a YAML config file. Values are used as defaults "
                             "and can be overridden by any CLI argument.")

    parser.add_argument("--graph-batch-size", type=int, default=30000)
    parser.add_argument("--graph-split-size", type=float, default=0.5)
    parser.add_argument("--negative-sample", type=int, default=1)
    parser.add_argument("--n-epochs", type=int, default=3000)
    parser.add_argument("--evaluate-every", type=int, default=500)

    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lr-decay-factor", type=float, default=0.5,
                        help="Factor to reduce LR on plateau (ReduceLROnPlateau).")
    parser.add_argument("--lr-patience", type=int, default=500,
                        help="Epochs with no loss improvement before reducing LR.")
    parser.add_argument("--min-lr", type=float, default=1e-5,
                        help="Minimum LR for ReduceLROnPlateau.")
    parser.add_argument("--early-stop-patience", type=int, default=20,
                        help="Eval intervals (each = evaluate-every epochs) with no MRR "
                             "improvement before stopping. Default 20 × 500 = 10k epochs.")
    parser.add_argument("--early-stop-delta", type=float, default=0.001,
                        help="Minimum MRR improvement to count as progress.")
    parser.add_argument("--n-bases", type=int, default=4)

    parser.add_argument("--regularization", type=float, default=1e-2)
    parser.add_argument("--nll-lambda", type=float, default=0.1)
    parser.add_argument("--lp-lambda", type=float, default=0.0,
                        help="Weight for auxiliary link-prediction loss during classification "
                             "training (joint training). 0 = disabled (default). Recommended: 0.05-0.5.")
    parser.add_argument("--lp-batch-size", type=int, default=1024,
                        help="Positive triplets sampled per epoch for auxiliary LP loss.")
    parser.add_argument("--no-expr", action="store_true",
                        help="Disable expression profile features for patient nodes (ablation).")
    parser.add_argument("--max-probes", type=int, default=512,
                        help="Number of top-variance probes to use for expression stream. Default 512.")
    parser.add_argument("--expr-lambda-graph", type=float, default=0.1,
                        help="Graph regularization weight λ for graph-regularized PCA. "
                             "0=pure PCA, higher=more KG structure influence. Default 0.1.")
    parser.add_argument("--expr-alpha", type=float, default=1.0,
                        help="Expression stream interpolation: 0.0=only PCA, 1.0=only graph-reg PCA, "
                             "0.5=equal mix. Default 1.0 (graph-reg PCA, more stable across folds).")
    parser.add_argument("--classifier-hidden-dim", type=int, default=32,
                        help="Hidden dim for classifier head MLP. 0 = linear classifier.")
    parser.add_argument("--clf-l2-lambda", type=float, default=0.0,
                        help="L2 regularization weight on classifier weights. "
                             "Equivalent to sklearn LR with C=1/lambda. Default 0 (disabled).")
    parser.add_argument("--supcon-lambda", type=float, default=0.0,  # kept for script compatibility, always 0.0
                        help="Weight for Supervised Contrastive Loss (Khosla et al. 2020). "
                             "0=disabled. Recommended range: 0.1-1.0.")
    parser.add_argument("--supcon-temperature", type=float, default=0.07,
                        help="Temperature τ for Supervised Contrastive Loss. Default 0.07.")
    parser.add_argument("--embedding-init", type=str, default="random",
                        choices=["random", "pca", "learnable"],
                        help="Node embedding initialization: random=xavier projection, "
                             "pca=PCA per node type, learnable=trainable projection per type.")
    parser.add_argument("--grad-norm", type=float, default=1.0)
    parser.add_argument("--test-graph-size", type=int, default=-1,
                        help="Maximum number of training triplets to use for test graph (to avoid OOM). Set to -1 to use all triplets (default for CN15k).")

    parser.add_argument("--edge-weight-mode", type=str, default="bayesian",
                        choices=["bayesian", "deviation"],
                        help="Edge weight mode: 'bayesian' (default) learns μ/σ² from confidence scores; "
                             "'deviation' uses pre-computed tanh deviation weights.")

    parser.add_argument("--modelname", type=str, default="RGCN",
                        choices=["RGCN", "WRGCN", "EGAT", "WSGAT", "RGAT"])

    parser.add_argument("--sampling", type=str, default="uniform",
                        choices=["uniform", "neighbors"])

    parser.add_argument("--score", type=str, default="dismult",
                        choices=["dismult", "complex","rotate", "transe", "hybrid"])

    parser.add_argument("--weighted", action="store_true")
    parser.add_argument("--no-directed", action="store_true", default=False,
                        help="Revert to bidirectional graph with unfiltered negatives (original mode). "
                             "By default directed graph + filtered negatives are used.")
    parser.add_argument("--embedding_dim", type=int, default=100)
    parser.add_argument("--numhops", type=int, default=2)
    parser.add_argument("--dataset", type=str, default="ontoomics",
                        help="Dataset folder name under data/ OR full/relative path to "
                             "a prepare_graph.py output directory (containing graph/ and labels/).")
    parser.add_argument("--task", type=str, default="link-prediction",
                        choices=["link-prediction", "patient-classification",
                                 "node-type-classification"],
                        help="Optimisation task. "
                             "'link-prediction': DistMult + BCE (default). "
                             "'patient-classification' / 'node-type-classification': "
                             "node classifier head (cross-entropy). "
                             "The model must have been built with prepare_graph.py using "
                             "the matching --task flag so that labels/ is present.")
    parser.add_argument("--labels-dir", type=str, default=None,
                        help="Path to directory with train_labels.tsv / val_labels.tsv / "
                             "test_labels.tsv. Defaults to <dataset>/labels/ when not set.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--model-tag", type=str, default=None,
                        help="Override the auto-generated file tag used for naming output files "
                             "(curves, checkpoints, results). Used by run_cv.py to inject "
                             "fold-specific names. Default: {modelname}_{score}_{dataset}.")
    parser.add_argument("--results-dir", type=str, default=None,
                        help="Override the results/ directory for test metrics JSON. "
                             "Used by run_cv.py to direct fold results to separate dirs. "
                             "Default: results/gnn/{dataset_basename}.")


    
    

    
    # Pre-parse to get --config, then inject YAML values as defaults before full parse.
    # CLI arguments always win over YAML values.
    _pre, _ = parser.parse_known_args()
    if _pre.config is not None:
        with open(_pre.config) as _f:
            _cfg = yaml.safe_load(_f)
        if _cfg:
            # Drop keys that are comments-only (None) or not defined in the parser
            _valid_dests = {a.dest for a in parser._actions}
            _cfg = {k: v for k, v in _cfg.items() if v is not None and k in _valid_dests}
            parser.set_defaults(**_cfg)

    args = parser.parse_args()


    # Set random seed for reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.test_graph_size == -1:
        args.test_graph_size = None

    main(args)

