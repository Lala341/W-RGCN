import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn.conv import MessagePassing
from torch_scatter import scatter_add

from utils import uniform
from models_base.task_heads import NodeClassificationMixin



class WRGCN(NodeClassificationMixin, torch.nn.Module):
    def __init__(self, num_entities, num_relations, num_bases, dropout, node_features, embedding_dim,
                 num_layers=2, edge_weight_mode="normalize", num_classes=0,
                 expr_features_pca=None, expr_features_graph=None,
                 expr_alpha=1.0, classifier_hidden_dim=32, embedding_init="random",
                 ):
        super(WRGCN, self).__init__()

        self.embedding_dim = embedding_dim
        self.num_layers = num_layers

        feat_dim = node_features.shape[1]
        nf = node_features.float()

        # ── Node embedding initialization ──────────────────────────────────────
        # embedding_init controls how pretrained features (ProtBERT/BioBERT) are
        # projected to embedding_dim:
        #
        #   "random"    — random xavier projection (one-time, non-trainable)
        #   "pca"       — PCA per node type (proteins: 1024-dim, text: 768-dim)
        #   "learnable" — trainable projection per node type (protein_proj / text_proj)
        #
        # In all cases entity_embedding is the trainable per-node parameter.
        # Node type masks (protein / text) derived from feature content:
        #   protein_mask: dims 768-1023 non-zero  (ProtBERT 1024-dim)
        #   text_mask:    dims 0-767 non-zero, 768-1023 zero  (BioBERT 768-dim padded)

        self.protein_proj = None
        self.text_proj    = None

        if embedding_init == "learnable" and feat_dim == 1024:
            protein_mask = nf[:, 768:].abs().sum(1) > 0
            text_mask    = (nf[:, :768].abs().sum(1) > 0) & (nf[:, 768:].abs().sum(1) == 0)
            self.protein_proj = nn.Linear(1024, embedding_dim, bias=False)
            self.text_proj    = nn.Linear(768,  embedding_dim, bias=False)
            nn.init.xavier_uniform_(self.protein_proj.weight)
            nn.init.xavier_uniform_(self.text_proj.weight)
            self.register_buffer('protein_mask',     protein_mask)
            self.register_buffer('text_mask',        text_mask)
            self.register_buffer('node_features_raw', nf)
            # entity_embedding = per-node correction, zero for nodes with features
            projected = torch.zeros(num_entities, embedding_dim)
            has_features = protein_mask | text_mask
            with torch.no_grad():
                proj_rand = nn.Linear(feat_dim, embedding_dim, bias=False)
                nn.init.xavier_uniform_(proj_rand.weight)
                projected[~has_features] = proj_rand(nf[~has_features])
            print(f"[WRGCN] learnable — protein: {protein_mask.sum().item()}  "
                  f"text: {text_mask.sum().item()}  other (random): {(~has_features).sum().item()}")

        elif embedding_init == "pca" and feat_dim == 1024:
            import numpy as np
            from sklearn.decomposition import PCA as _PCA
            protein_mask = nf[:, 768:].abs().sum(1) > 0
            text_mask    = (nf[:, :768].abs().sum(1) > 0) & (nf[:, 768:].abs().sum(1) == 0)
            with torch.no_grad():
                proj_rand = nn.Linear(feat_dim, embedding_dim, bias=False)
                nn.init.xavier_uniform_(proj_rand.weight)
                projected = proj_rand(nf)
                if protein_mask.any():
                    pf = nf[protein_mask].numpy()
                    n_comp = min(embedding_dim, pf.shape[0] - 1, pf.shape[1])
                    rp = _PCA(n_components=n_comp).fit_transform(pf).astype(np.float32)
                    if n_comp < embedding_dim:
                        rp = np.concatenate([rp, np.zeros((rp.shape[0], embedding_dim - n_comp), dtype=np.float32)], axis=1)
                    projected[protein_mask] = torch.from_numpy(rp)
                if text_mask.any():
                    tf = nf[text_mask, :768].numpy()
                    n_comp = min(embedding_dim, tf.shape[0] - 1, tf.shape[1])
                    rt = _PCA(n_components=n_comp).fit_transform(tf).astype(np.float32)
                    if n_comp < embedding_dim:
                        rt = np.concatenate([rt, np.zeros((rt.shape[0], embedding_dim - n_comp), dtype=np.float32)], axis=1)
                    projected[text_mask] = torch.from_numpy(rt)
            print(f"[WRGCN] pca — protein: {protein_mask.sum().item()}  text: {text_mask.sum().item()}")

        else:  # "random" or fallback
            with torch.no_grad():
                proj = nn.Linear(feat_dim, embedding_dim, bias=False)
                nn.init.xavier_uniform_(proj.weight)
                projected = proj(nf)
            print(f"[WRGCN] random xavier init")

        self.entity_embedding = nn.Embedding(num_entities, embedding_dim)
        self.entity_embedding.weight = nn.Parameter(projected)

        self.relation_embedding = nn.Parameter(torch.Tensor(num_relations, embedding_dim))

        nn.init.xavier_uniform_(self.relation_embedding, gain=nn.init.calculate_gain('relu'))

        self.convs = nn.ModuleList()
        for i in range(num_layers):
            self.convs.append(RGCNConv(embedding_dim, embedding_dim, num_relations, num_bases=num_bases, edge_weight_mode=edge_weight_mode))

        self.dropout_ratio = dropout

        if num_classes > 0:
            self.init_classifier(embedding_dim, num_classes, hidden_dim=classifier_hidden_dim)

        # Option C: confidence-modulated relation embedding for LP scoring
        self.conf_proj = nn.Linear(1, embedding_dim, bias=True)
        nn.init.zeros_(self.conf_proj.weight)
        nn.init.zeros_(self.conf_proj.bias)
        self.score_function = 'distmult_conf'

        # Expression stream: two static projections + one learnable scalar alpha.
        # alpha=0 → equal mix; alpha>>0 → graph-reg PCA; alpha<<0 → plain PCA.
        # sigmoid(alpha) interpolates between the two analytical projections.
        self.register_buffer('expr_features_pca',   expr_features_pca)
        self.register_buffer('expr_features_graph', expr_features_graph)
        has_expr = expr_features_pca is not None and expr_features_graph is not None
        # Fixed interpolation: 0.0=only PCA, 1.0=only graph-reg PCA, 0.5=equal mix.
        # Default 1.0 — graph-reg PCA was more stable across folds.
        self.expr_alpha = float(expr_alpha) if has_expr else None

    def forward(self, entity, edge_index, edge_type,  edge_weight=None):
        x = self.entity_embedding(entity)  # [N, embedding_dim]

        # Learnable projections (only active when embedding_init="learnable")
        if self.protein_proj is not None:
            nf = self.node_features_raw[entity]
            pm = self.protein_mask[entity].float().unsqueeze(1)
            tm = self.text_mask[entity].float().unsqueeze(1)
            x = x + self.protein_proj(nf * pm) + self.text_proj(nf[:, :768] * tm)

        # Expression stream: interpolation between PCA and graph-reg PCA.
        if self.expr_alpha is not None:
            alpha = self.expr_alpha  # fixed float 0.5
            expr_vecs = (alpha       * self.expr_features_graph[entity] +
                         (1 - alpha) * self.expr_features_pca[entity])  # [N, embedding_dim]
            patient_mask = expr_vecs.abs().sum(dim=1) > 0
            if patient_mask.any():
                x = x + expr_vecs.to(x.dtype)

        for i, conv in enumerate(self.convs):
            if(i!=len(self.convs)-1):
                x=F.relu(conv(x, edge_index, edge_type, edge_weight=edge_weight))
                x=F.dropout(x,p=self.dropout_ratio, training = self.training)
            else:
                x=conv(x, edge_index, edge_type, edge_weight=edge_weight)
        return x

    def distmult(self, embedding, triplets):
        s = embedding[triplets[:,0]]
        r = self.relation_embedding[triplets[:,1]]
        o = embedding[triplets[:,2]]
        score = torch.sum(s * r * o, dim=1)
        return score

    def distmult_conf(self, embedding, triplets, conf):
        """DistMult with confidence-modulated relation embedding.

        r_ij = r_base * (1 + tanh(conf_proj(conf)))
        conf in [0, ∞): high confidence → stronger relation signal.
        Negatives (conf=0) → scale factor = 1 + tanh(bias) ≈ 1 at init.
        """
        s = embedding[triplets[:, 0]]
        r = self.relation_embedding[triplets[:, 1]]
        o = embedding[triplets[:, 2]]
        scale = 1.0 + torch.tanh(self.conf_proj(conf.float().view(-1, 1)))  # [N, emb_dim]
        score = torch.sum(s * (r * scale) * o, dim=1)
        return score

    def score_loss(self, embedding, triplets, target):
        score = self.distmult(embedding, triplets)
        return F.binary_cross_entropy_with_logits(score, target)

    def score_loss_conf(self, embedding, triplets, target, conf):
        """LP loss with confidence-modulated relation embedding (Option C)."""
        score = self.distmult_conf(embedding, triplets, conf)
        return F.binary_cross_entropy_with_logits(score, target)

    def _score_for_eval(self, h_emb, r_idx, t_embs):
        """DistMult-conf with conf=1.0 for evaluation.

        Uses the same scoring function as training but with a neutral
        confidence value (1.0 = unknown edge), ensuring train/eval consistency.
        Without this, relation embeddings learned with conf-modulation are
        evaluated with plain DistMult, causing a train/eval mismatch.
        """
        r = self.relation_embedding[r_idx]          # [dim]
        n_cand = t_embs.size(0)
        conf = torch.ones(n_cand, device=h_emb.device)
        scale = 1.0 + torch.tanh(self.conf_proj(conf.view(-1, 1)))  # [n_cand, dim]
        scores = torch.sum(h_emb.unsqueeze(0) * (r * scale) * t_embs, dim=1)  # [n_cand]
        return scores

    def reg_loss(self, embedding):
        return torch.mean(embedding.pow(2)) + torch.mean(self.relation_embedding.pow(2))


class RGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels, num_relations, num_bases,
                 root_weight=True, bias=True, edge_weight_mode="none", **kwargs):
        super().__init__(aggr='add', **kwargs)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.num_bases = num_bases
        self.edge_weight_mode = edge_weight_mode

        self.basis = nn.Parameter(torch.Tensor(num_bases, in_channels, out_channels))
        self.att = nn.Parameter(torch.Tensor(num_relations, num_bases))

        if root_weight:
            self.root = nn.Parameter(torch.Tensor(in_channels, out_channels))
        else:
            self.register_parameter('root', None)

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Bayesian edge weights: model weight as w ~ N(μ, σ²)
        # Learn mean and variance from input confidence scores
        # Mean network: refines input confidence
        self.edge_weight_mean_mlp = nn.Sequential(
            nn.Linear(1, 16),  # Input: confidence score
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()  # Mean in [0, 1]
        )
        # Variance network: learns uncertainty from confidence
        # Lower confidence -> higher variance (more uncertainty)
        self.edge_weight_var_mlp = nn.Sequential(
            nn.Linear(1, 16),  # Input: confidence score
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()  # Variance in [0, 1], will be scaled
        )
        # Scale factor for variance (learnable, one per relation)
        self.var_scale = nn.Parameter(torch.ones(num_relations))
        self.mean_scale = nn.Parameter(torch.ones(num_relations))  # scale for mean per relation
        # Set edge_weight_mlp to None since we use separate mean/var networks
        self.edge_weight_mlp = None

        # Learnable root scale: controls balance between self-embedding and neighbor aggregation.
        # Init > 1 so the node's own embedding dominates over many-neighbor dilution.
        self.root_scale = nn.Parameter(torch.tensor(2.0))

        self.reset_parameters()

    def reset_parameters(self):
        size = self.num_bases * self.in_channels
        uniform(size, self.basis)
        uniform(size, self.att)
        uniform(size, self.root)
        uniform(size, self.bias)

         # Initialize mean network to pass through confidence (identity-like)
        nn.init.xavier_uniform_(self.edge_weight_mean_mlp[0].weight)
        nn.init.zeros_(self.edge_weight_mean_mlp[0].bias)
        nn.init.xavier_uniform_(self.edge_weight_mean_mlp[2].weight)
        nn.init.zeros_(self.edge_weight_mean_mlp[2].bias)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.edge_weight_mean_mlp[4].weight)
            self.edge_weight_mean_mlp[4].bias.fill_(0.0)
        
        # Initialize variance network: higher variance for lower confidence
        nn.init.xavier_uniform_(self.edge_weight_var_mlp[0].weight)
        nn.init.zeros_(self.edge_weight_var_mlp[0].bias)
        nn.init.xavier_uniform_(self.edge_weight_var_mlp[2].weight)
        nn.init.zeros_(self.edge_weight_var_mlp[2].bias)
        # Initialize to produce higher variance for lower confidence
        with torch.no_grad():
            self.edge_weight_var_mlp[4].weight.fill_(-0.5)  # Negative to invert confidence
            self.edge_weight_var_mlp[4].bias.fill_(0.5)  # Bias to ensure some variance

    def forward(self, x, edge_index, edge_type, edge_norm=None, edge_weight=None, size=None):
        if edge_weight is None and edge_norm is not None:
            edge_weight = edge_norm
            
        return self.propagate(edge_index, size=size, x=x, edge_type=edge_type, edge_weight=edge_weight)

    def message(self, x_j, edge_index_j, edge_type, edge_weight):
        w = torch.matmul(self.att, self.basis.view(self.num_bases, -1))

        if x_j is None:
            w = w.view(-1, self.out_channels)
            index = edge_type * self.in_channels + edge_index_j
            out = torch.index_select(w, 0, index)
            dummy_w = torch.ones(out.size(0), 1, device=out.device, dtype=out.dtype)
            return torch.cat([out, dummy_w], dim=-1)

        assert edge_weight is not None, "edge_weight must be provided for weighted mode"
        edge_weight = edge_weight.view(-1, 1).float()

        if self.edge_weight_mode == "deviation":
            # Weights are pre-computed tanh deviations in [0,1] — use directly.
            # Skips Bayesian MLP; relies on per-gene baseline normalization done
            # in models.py (_compute_deviation_weights) before training starts.
            effective_weight = edge_weight
        else:
            # Bayesian mode: learn μ and σ² from input confidence scores.
            weight_mean = self.edge_weight_mean_mlp(edge_weight)              # [E, 1]
            weight_mean = weight_mean * self.mean_scale[edge_type].view(-1, 1)

            weight_var_raw = self.edge_weight_var_mlp(edge_weight)            # [E, 1]
            weight_var = weight_var_raw * F.softplus(self.var_scale[edge_type]).view(-1, 1) + 1e-6

            if self.training:
                eps = torch.randn_like(weight_mean)
                effective_weight = torch.clamp(weight_mean + eps * torch.sqrt(weight_var), 0, 1)
            else:
                effective_weight = weight_mean / (1.0 + weight_var)

        # Relation-specific transformation — per-relation loop to avoid
        # materializing [R, E, out] (~5 GB for large graphs like GSE65391).
        # Uses cat+argsort (same pattern as RGAT) instead of a pre-allocated
        # output buffer: avoids dtype conflicts when autocast returns float16
        # from matmul even when inputs are explicitly cast to float32.
        w = w.view(self.num_relations, self.in_channels, self.out_channels)
        parts, order_idx = [], []
        for r in range(self.num_relations):
            rel_idx = (edge_type == r).nonzero(as_tuple=True)[0]
            if rel_idx.numel() > 0:
                parts.append(torch.matmul(x_j[rel_idx].float(), w[r].float()))
                order_idx.append(rel_idx)
        all_order = torch.cat(order_idx)
        inv_perm  = torch.argsort(all_order)
        out = torch.cat(parts)[inv_perm]

        # Return [weighted_msg | weight] so update() can compute Σ(w·msg) / Σ(w)
        return torch.cat([out * effective_weight, effective_weight], dim=-1)  # [E, out+1]

    def update(self, aggr_out, x):
        # Weighted mean: Σ(w·msg) / Σ(w) — normalizes by total edge weight per node
        msg_sum = aggr_out[:, :-1]                    # [N, out_channels]
        w_sum   = aggr_out[:, -1:].clamp(min=1e-6)   # [N, 1]
        out = msg_sum / w_sum

        if self.root is not None:
            # root_scale (init=2.0) makes self-embedding dominate over neighbor aggregation,
            # preserving the patient's own expression signal through message passing.
            self_emb = (self.root if x is None else torch.matmul(x.float(), self.root))
            out = out + F.softplus(self.root_scale) * self_emb
        if self.bias is not None:
            out = out + self.bias
        return out

    def compute_effective_weights(self, edge_weight, edge_type):
        """Return Bayesian effective weights [E] — same computation as message().

        Exposes the μ/σ² output so external callers (e.g. APPNP weighted PPR)
        can use the learned Bayesian weights without running a full forward pass.
        Output is always in [0, 1], same guarantees as message():
          training : clamp(μ + ε·σ, 0, 1)
          inference: μ / (1 + σ²)
        """
        ew = edge_weight.float().view(-1, 1)

        if self.edge_weight_mode == "deviation":
            return ew.squeeze(1).clamp(0, 1)

        weight_mean    = self.edge_weight_mean_mlp(ew)
        weight_mean    = weight_mean * self.mean_scale[edge_type].view(-1, 1)
        weight_var_raw = self.edge_weight_var_mlp(ew)
        weight_var     = (weight_var_raw *
                          F.softplus(self.var_scale[edge_type]).view(-1, 1) + 1e-6)

        if self.training:
            eps = torch.randn_like(weight_mean)
            eff = torch.clamp(weight_mean + eps * torch.sqrt(weight_var), 0, 1)
        else:
            eff = weight_mean / (1.0 + weight_var)

        return eff.squeeze(1)   # [E], always in [0, 1]

    def __repr__(self):
        return f'{self.__class__.__name__}({self.in_channels}, {self.out_channels}, num_relations={self.num_relations}, edge_weight_mode={self.edge_weight_mode})'