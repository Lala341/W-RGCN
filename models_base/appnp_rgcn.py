"""
Shared node-embedding initialisation used by EGAT, RGAT, and WSGAT.
Extracted from the WRGCN __init__ so all models use identical logic.
"""

import torch
import torch.nn as nn
import numpy as np
from sklearn.decomposition import PCA as _PCA


def _init_entity_embedding(node_features, embedding_dim, embedding_init):
    """Project raw node features to embedding_dim.

    Parameters
    ----------
    node_features  : [N, feat_dim] float tensor — stacked ProtBERT/BioBERT features
    embedding_dim  : target dimension
    embedding_init : "random" | "pca" | "learnable"

    Returns
    -------
    projected    : [N, embedding_dim] tensor — initial embedding weights
    protein_proj : nn.Linear(1024, embedding_dim) or None
    text_proj    : nn.Linear(768,  embedding_dim) or None
    protein_mask : [N] bool tensor or None
    text_mask    : [N] bool tensor or None

    Node type detection (requires feat_dim == 1024):
      protein_mask: dims 768-1023 non-zero  (ProtBERT 1024-dim)
      text_mask:    dims 0-767 non-zero, 768-1023 zero  (BioBERT 768-dim padded to 1024)
    """
    nf       = node_features.float()
    feat_dim = nf.shape[1]

    protein_proj = None
    text_proj    = None
    protein_mask = None
    text_mask    = None

    if embedding_init == "learnable" and feat_dim == 1024:
        protein_mask = nf[:, 768:].abs().sum(1) > 0
        text_mask    = (nf[:, :768].abs().sum(1) > 0) & (nf[:, 768:].abs().sum(1) == 0)
        protein_proj = nn.Linear(1024, embedding_dim, bias=False)
        text_proj    = nn.Linear(768,  embedding_dim, bias=False)
        nn.init.xavier_uniform_(protein_proj.weight)
        nn.init.xavier_uniform_(text_proj.weight)

        projected    = torch.zeros(nf.shape[0], embedding_dim)
        has_features = protein_mask | text_mask
        with torch.no_grad():
            proj_rand = nn.Linear(feat_dim, embedding_dim, bias=False)
            nn.init.xavier_uniform_(proj_rand.weight)
            if (~has_features).any():
                projected[~has_features] = proj_rand(nf[~has_features])
        print(f"[embedding_init] learnable — protein: {protein_mask.sum().item()}  "
              f"text: {text_mask.sum().item()}  other (random): {(~has_features).sum().item()}")

    elif embedding_init == "pca" and feat_dim == 1024:
        protein_mask = nf[:, 768:].abs().sum(1) > 0
        text_mask    = (nf[:, :768].abs().sum(1) > 0) & (nf[:, 768:].abs().sum(1) == 0)
        with torch.no_grad():
            proj_rand = nn.Linear(feat_dim, embedding_dim, bias=False)
            nn.init.xavier_uniform_(proj_rand.weight)
            projected = proj_rand(nf)
            if protein_mask.any():
                pf     = nf[protein_mask].numpy()
                n_comp = min(embedding_dim, pf.shape[0] - 1, pf.shape[1])
                rp     = _PCA(n_components=n_comp).fit_transform(pf).astype(np.float32)
                if n_comp < embedding_dim:
                    rp = np.concatenate(
                        [rp, np.zeros((rp.shape[0], embedding_dim - n_comp), dtype=np.float32)],
                        axis=1)
                projected[protein_mask] = torch.from_numpy(rp)
            if text_mask.any():
                tf     = nf[text_mask, :768].numpy()
                n_comp = min(embedding_dim, tf.shape[0] - 1, tf.shape[1])
                rt     = _PCA(n_components=n_comp).fit_transform(tf).astype(np.float32)
                if n_comp < embedding_dim:
                    rt = np.concatenate(
                        [rt, np.zeros((rt.shape[0], embedding_dim - n_comp), dtype=np.float32)],
                        axis=1)
                projected[text_mask] = torch.from_numpy(rt)
        print(f"[embedding_init] pca — protein: {protein_mask.sum().item()}  "
              f"text: {text_mask.sum().item()}")

    else:  # "random" or fallback
        with torch.no_grad():
            proj = nn.Linear(feat_dim, embedding_dim, bias=False)
            nn.init.xavier_uniform_(proj.weight)
            projected = proj(nf)
        print(f"[embedding_init] random xavier init")

    return projected, protein_proj, text_proj, protein_mask, text_mask
