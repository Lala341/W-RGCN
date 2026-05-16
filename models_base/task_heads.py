"""
task_heads.py — Task-specific output heads for R-GCN / GAT models.

NodeClassificationMixin
-----------------------
Implements the standard node classification head from the original R-GCN paper
(Schlichtkrull et al. 2018, "Modeling Relational Data with Graph Convolutional
Networks"):

    ŷ_i = softmax(W · h_i^(L))

where h_i^(L) is the final layer node embedding and W ∈ R^{C×d} is learned.
Loss: cross-entropy (F.cross_entropy internally applies log-softmax).

Usage
-----
    class MyModel(NodeClassificationMixin, nn.Module):
        def __init__(self, ..., num_classes=0):
            super().__init__()
            ...                                    # existing init
            if num_classes > 0:
                self.init_classifier(embedding_dim, num_classes)

    # Training:
    emb = model(...)
    loss_lp  = model.score_loss(emb, triplets, targets)   # existing
    loss_clf = model.classify_loss(emb, node_idx, labels) # new (task=node-clf)
    loss     = loss_lp   (link-prediction task)
             | loss_clf  (patient-classification / node-type-classification task)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class NodeClassificationMixin:
    """
    Linear softmax classifier head following Schlichtkrull et al. (2018).

    Call init_classifier(embedding_dim, num_classes) in the model __init__
    when num_classes > 0.
    """

    def init_classifier(self, embedding_dim: int, num_classes: int,
                        hidden_dim: int = 32, dropout: float = 0.5) -> None:
        """Initialise the classifier head.

        hidden_dim > 0 : MLP  (embedding_dim → hidden_dim → num_classes)
        hidden_dim = 0 : Linear (embedding_dim → num_classes)
        """
        if hidden_dim > 0:
            self.classifier = nn.Sequential(
                nn.Linear(embedding_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.classifier = nn.Linear(embedding_dim, num_classes)
        for layer in (self.classifier if isinstance(self.classifier, nn.Sequential)
                      else [self.classifier]):
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def supcon_loss(
        self,
        embedding: torch.Tensor,
        node_indices: torch.Tensor,
        labels: torch.Tensor,
        temperature: float = 0.07,
    ) -> torch.Tensor:
        """Supervised Contrastive Loss (Khosla et al. 2020, NeurIPS).

        Pulls embeddings of same-class patients together and pushes
        different-class patients apart in embedding space.

        With N labeled patients, generates N*(N-1) supervision pairs —
        much richer signal than cross-entropy alone, critical for small datasets.

        L = -1/N Σ_i (1/|P(i)|) Σ_{p∈P(i)} log( exp(z_i·z_p/τ) / Σ_{a≠i} exp(z_i·z_a/τ) )

        Parameters
        ----------
        embedding    : [num_nodes, embedding_dim] — output of forward()
        node_indices : [N] long tensor — labeled patient node indices
        labels       : [N] long tensor — integer class labels
        temperature  : τ controls sharpness of the distribution (default 0.07)
        """
        h = embedding[node_indices]                        # [N, embedding_dim]
        z = F.normalize(h, dim=1)                          # [N, embedding_dim] — L2 normalized
        N = z.size(0)

        if N < 2:
            return torch.tensor(0.0, device=z.device)

        # Pairwise cosine similarities scaled by temperature
        sim = torch.matmul(z, z.T) / temperature  # [N, N]

        # Numerical stability: subtract row-wise max before exp
        sim = sim - sim.max(dim=1, keepdim=True).values.detach()

        # Positive mask: same class, excluding self
        pos_mask = (labels.unsqueeze(1) == labels.unsqueeze(0)).float()  # [N, N]
        pos_mask.fill_diagonal_(0.0)

        # Exclude self from denominator
        self_mask = torch.ones(N, N, device=z.device)
        self_mask.fill_diagonal_(0.0)

        exp_sim = torch.exp(sim) * self_mask                              # [N, N]
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)  # [N, N]

        # Average over positive pairs per anchor
        n_pos = pos_mask.sum(dim=1).clamp(min=1)
        loss = -(pos_mask * log_prob).sum(dim=1) / n_pos                  # [N]

        return loss.mean()

    def classify_loss(
        self,
        embedding: torch.Tensor,
        node_indices: torch.Tensor,
        labels: torch.Tensor,
        class_weights: torch.Tensor = None,
        l2_lambda: float = 0.0,
        focal_gamma: float = 0.0,
    ) -> torch.Tensor:
        """
        Cross-entropy (or Focal) loss over labeled nodes.

        focal_gamma = 0  →  standard cross-entropy (default, no change to existing runs)
        focal_gamma > 0  →  Focal Loss (Lin et al., RetinaNet 2017):
                               L = -(1-p_t)^γ · log(p_t)
                            Down-weights easy examples (high p_t) so the model
                            focuses gradient on hard/minority examples (controls).
                            Recommended γ=2.0.

        Parameters
        ----------
        embedding     : [num_nodes, embedding_dim] — output of forward()
        node_indices  : [N] long tensor — which rows of embedding to classify
        labels        : [N] long tensor — integer class labels (0 … num_classes-1)
        class_weights : [num_classes] float tensor — per-class loss weights (optional)
        l2_lambda     : L2 penalty weight on classifier weights (0 = disabled)
        focal_gamma   : focusing parameter γ ≥ 0 (0 = standard CE)
        """
        logits = self.classifier(embedding[node_indices])

        if focal_gamma > 0.0:
            # Focal Loss: L = -(1-p_t)^γ · log(p_t)
            # p_t = softmax probability of the true class
            log_probs = F.log_softmax(logits, dim=-1)          # [N, C]
            probs     = log_probs.exp()                         # [N, C]
            # Gather p_t for each sample's true label
            log_pt = log_probs.gather(1, labels.unsqueeze(1)).squeeze(1)  # [N]
            pt     = probs.gather(1, labels.unsqueeze(1)).squeeze(1)      # [N]
            focal_factor = (1.0 - pt) ** focal_gamma
            loss = -(focal_factor * log_pt)                     # [N]
            if class_weights is not None:
                w = class_weights[labels]                       # [N]
                loss = loss * w
            loss = loss.mean()
        else:
            loss = F.cross_entropy(logits, labels, weight=class_weights)

        if l2_lambda > 0.0:
            l2 = sum(p.pow(2).sum()
                     for p in self.classifier.parameters() if p.requires_grad)
            loss = loss + l2_lambda * l2
        return loss

    def classify(
        self,
        embedding: torch.Tensor,
        node_indices: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return class probabilities (softmax) for the given node indices.

        Parameters
        ----------
        embedding   : [num_nodes, embedding_dim]
        node_indices: [N] long tensor
        Returns     : [N, num_classes] float tensor
        """
        return F.softmax(self.classifier(embedding[node_indices]), dim=-1)

    # ------------------------------------------------------------------ #
    # Post-hoc interpretability                                           #
    # ------------------------------------------------------------------ #

    _GRADIENT_MODELS  = {"RGCN", "WRGCN"}
    _ATTENTION_MODELS = {"EGATWrapper", "WSGATWrapper", "GATv2Rel", "RGAT"}

    def explain_gradient(self, graph, node_ids, use_cuda, weighted=False):
        """Gradient-based edge importance for RGCN / W-RGCN models.

        Unified mask strategy: a multiplicative scalar mask m_e (init=1) is
        applied on top of the existing edge weight w_e for every edge, giving
        effective weight w_e_tilde = w_e * m_e.  The importance of edge e is:

            I(e) = |d(max_c y_v^c) / d(m_e)|_{m_e=1}
                 = |d(max_c y_v^c) / d(w_e_tilde) * w_e|   (chain rule)

        For W-RGCN (weighted=True): w_e are the detached Bayesian confidence
        weights; the mask scales them, so both the Bayesian weight magnitude
        and structural relevance are jointly captured.
        For unweighted edges (GO, pathway, ...) w_e=1 and the mask is the
        only differentiable handle, giving a genuine gradient-based score.
        For RGCN (weighted=False): w_e=1 everywhere — reduces to pure mask
        gradient.

        The procedure is entirely post-hoc: trained parameters are frozen,
        only the mask requires grad.  A single forward+backward pass covers
        all test patients simultaneously.

        Returns
        -------
        dict[int, list[dict]]
            Maps each node_id to a list of edge dicts
            ``{"src", "dst", "edge_type", "importance"}``
            for ALL edges in the graph (not just patient-incident ones),
            sorted descending by importance, so 2-hop edges (gene->pathway,
            gene->GO) are included with their own gradient-based scores.
        """
        self.eval()
        device = torch.device('cuda' if use_cuda else 'cpu')

        entity          = graph.entity.to(device)
        edge_index      = graph.edge_index.to(device)
        edge_type       = graph.edge_type.to(device)
        edge_weight_raw = getattr(graph, 'edge_weight', None)

        # Build base weights: Bayesian confidences where available, else 1.0.
        # Detached so model parameters do not accumulate gradients.
        if weighted and edge_weight_raw is not None:
            w_base = edge_weight_raw.to(device).detach().float()
        else:
            w_base = torch.ones(edge_index.shape[1], device=device)

        # Freeze model params once — grad flows only through per-patient masks.
        for p in self.parameters():
            p.requires_grad_(False)

        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()
        et  = edge_type.cpu().numpy()

        # Build a neighbour index once: node -> list of edge indices incident to it
        from collections import defaultdict
        node_to_edges = defaultdict(list)
        for i in range(len(src)):
            node_to_edges[int(src[i])].append(i)
            node_to_edges[int(dst[i])].append(i)

        result = {}
        for nid in node_ids:
            nid_i = int(nid)
            nid_t = torch.LongTensor([nid_i]).to(device)

            # Fresh mask per patient — importance is patient-specific.
            edge_mask = torch.ones(edge_index.shape[1], device=device,
                                   requires_grad=True)
            ew_gated = w_base * edge_mask   # [E], grad flows through mask only

            emb  = self(entity, edge_index, edge_type, edge_weight=ew_gated)
            prob = F.softmax(self.classifier(emb[nid_t]), dim=-1)
            prob.max(dim=-1).values.backward()

            imp = edge_mask.grad.abs().detach().cpu().numpy()

            # 1-hop: edges directly incident to this patient
            hop1_idx = set(node_to_edges[nid_i])
            hop1_neighbours = set()
            for i in hop1_idx:
                si, di = int(src[i]), int(dst[i])
                hop1_neighbours.add(si if di == nid_i else di)

            # 2-hop: edges incident to 1-hop neighbours (excluding patient)
            hop2_idx = set()
            for nb in hop1_neighbours:
                for i in node_to_edges[nb]:
                    if i not in hop1_idx and int(src[i]) != nid_i and int(dst[i]) != nid_i:
                        hop2_idx.add(i)

            all_idx = hop1_idx | hop2_idx
            edges = [
                {"src": int(src[i]), "dst": int(dst[i]),
                 "edge_type": int(et[i]), "importance": float(imp[i])}
                for i in all_idx
            ]
            edges.sort(key=lambda e: e["importance"], reverse=True)
            result[nid_i] = edges

        # Restore param gradients for any subsequent training
        for p in self.parameters():
            p.requires_grad_(True)

        return result

    def explain_attention(self, graph, node_ids, use_cuda, weighted=False):
        """Attention-coefficient edge importance for GAT-based models.

        Sets ``self._capture_attn = True`` before a single forward pass so
        that the concrete model stores its attention weights in
        ``self._last_attn`` (shape ``[E, heads]`` or ``[E]``).
        Models that add self-loops internally (GATv2Rel, WSGATWrapper) also
        store ``self._last_attn_n_orig`` so that self-loop entries can be
        trimmed before building the per-node explanation.

        Both the flag and the stored tensors are reset / used only here;
        there is no effect on training or validation.

        Parameters / Returns: same as explain_gradient().
        """
        self.eval()
        device = torch.device('cuda' if use_cuda else 'cpu')

        entity     = graph.entity.to(device)
        edge_index = graph.edge_index.to(device)
        edge_type  = graph.edge_type.to(device)
        edge_weight = getattr(graph, 'edge_weight', None)
        if edge_weight is not None:
            edge_weight = edge_weight.to(device)

        self._capture_attn = True
        with torch.no_grad():
            if weighted and edge_weight is not None:
                self(entity, edge_index, edge_type, edge_weight=edge_weight)
            else:
                self(entity, edge_index, edge_type)
        self._capture_attn = False

        attn = getattr(self, '_last_attn', None)
        if attn is None:
            raise RuntimeError(
                f"{type(self).__name__} does not implement explain_attention() "
                "— _last_attn was not populated during forward().")

        # Average over heads if needed, then take absolute value
        if attn.dim() > 1:
            attn = attn.abs().mean(dim=-1)   # [E, H] → [E]
        else:
            attn = attn.abs()

        # Trim self-loop entries appended by conv layers (GATv2Rel, WSGAT)
        n_orig = getattr(self, '_last_attn_n_orig', None)
        if n_orig is not None:
            attn = attn[:n_orig]

        importance = attn.cpu()

        src = edge_index[0].cpu().numpy()
        dst = edge_index[1].cpu().numpy()
        et  = edge_type.cpu().numpy()
        imp = importance.numpy()

        # Build neighbour index for 1-hop + 2-hop collection (same as gradient method)
        from collections import defaultdict
        node_to_edges = defaultdict(list)
        for i in range(len(src)):
            node_to_edges[int(src[i])].append(i)
            node_to_edges[int(dst[i])].append(i)

        result = {}
        for nid in node_ids:
            nid_i = int(nid)
            hop1_idx = set(node_to_edges[nid_i])
            hop1_neighbours = set()
            for i in hop1_idx:
                si, di = int(src[i]), int(dst[i])
                hop1_neighbours.add(si if di == nid_i else di)

            hop2_idx = set()
            for nb in hop1_neighbours:
                for i in node_to_edges[nb]:
                    if i not in hop1_idx and int(src[i]) != nid_i and int(dst[i]) != nid_i:
                        hop2_idx.add(i)

            all_idx = hop1_idx | hop2_idx
            edges = [
                {"src": int(src[i]), "dst": int(dst[i]),
                 "edge_type": int(et[i]), "importance": float(imp[i])}
                for i in all_idx
            ]
            edges.sort(key=lambda e: e["importance"], reverse=True)
            result[nid_i] = edges
        return result

    def explain(self, graph, node_ids, use_cuda, weighted=False):
        """Unified post-hoc explanation: dispatches to gradient or attention.

        RGCN / W-RGCN   → explain_gradient()
        GAT-based models → explain_attention()

        Parameters / Returns: same as the individual methods.
        """
        name = type(self).__name__
        if name in self._ATTENTION_MODELS:
            return self.explain_attention(graph, node_ids, use_cuda, weighted=weighted)
        return self.explain_gradient(graph, node_ids, use_cuda, weighted=weighted)
