"""Torch modules for graph attention networks with fully valuable edges (EGAT)."""
# pylint: disable= no-member, arguments-differ, invalid-name
import torch as th
from torch import nn
from torch.nn import init


import torch
import torch.nn as nn
import torch.nn.functional as F
import dgl
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from utils import uniform
from models_base.task_heads import NodeClassificationMixin
from models_base.appnp_rgcn import _init_entity_embedding


class EGATWrapper(NodeClassificationMixin, nn.Module):
    def __init__(self, node_features, num_relations, embedding_dim, dropout, num_layers=2, num_heads=4,
             use_bayesian=True, num_classes=0,
             expr_features_pca=None, expr_features_graph=None,
             expr_alpha=1.0, classifier_hidden_dim=0,
             embedding_init="random",
):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.use_bayesian = use_bayesian

        # ── Node embedding — same init as W-RGCN (random/pca/learnable) ───────
        projected, self.protein_proj, self.text_proj, pm, tm = \
            _init_entity_embedding(node_features, embedding_dim, embedding_init)

        self.entity_embedding = nn.Embedding(node_features.shape[0], embedding_dim)
        self.entity_embedding.weight = nn.Parameter(projected)

        if pm is not None:
            self.register_buffer('protein_mask',      pm)
            self.register_buffer('text_mask',         tm)
            self.register_buffer('node_features_raw', node_features.float())

        # ── Expression stream (same as W-RGCN) ─────────────────────────────────
        self.register_buffer('expr_features_pca',   expr_features_pca)
        self.register_buffer('expr_features_graph', expr_features_graph)
        has_expr = (expr_features_pca is not None and expr_features_graph is not None)
        self.expr_alpha = float(expr_alpha) if has_expr else None
        # Project scalar edge weight (confidence) to embedding_dim
        
        if self.use_bayesian==False:
            self.edge_project = nn.Linear(embedding_dim + 1, embedding_dim)

        # Relation embeddings (optional, used to produce edge features)
        self.relation_embedding = nn.Parameter(torch.Tensor(num_relations, embedding_dim))
        nn.init.xavier_uniform_(self.relation_embedding)

        self.dropout_ratio = dropout

        if num_classes > 0:
            self.init_classifier(embedding_dim, num_classes,
                                 hidden_dim=classifier_hidden_dim)

        # EGAT layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(
                EGATConv(
                    in_node_feats=embedding_dim,
                    in_edge_feats=embedding_dim,
                    out_node_feats=embedding_dim,
                    out_edge_feats=embedding_dim,
                    num_heads=num_heads,
                    num_relations=num_relations,
    use_bayesian=use_bayesian,
    default_edge_weight=1.0
                )
            )

    def forward(self, entity, edge_index, edge_type=None, edge_weight=None):
        x = self.entity_embedding(entity)

        # Learnable type-specific projections (only when embedding_init="learnable")
        if self.protein_proj is not None:
            nf = self.node_features_raw[entity]
            pm = self.protein_mask[entity].float().unsqueeze(1)
            tm = self.text_mask[entity].float().unsqueeze(1)
            x  = x + self.protein_proj(nf * pm) + self.text_proj(nf[:, :768] * tm)

        # Expression stream: interpolate PCA and graph-reg PCA (same as W-RGCN)
        if self.expr_alpha is not None:
            alpha = self.expr_alpha
            expr  = (alpha       * self.expr_features_graph[entity] +
                     (1 - alpha) * self.expr_features_pca[entity])
            if expr.abs().sum(dim=1).any():
                x = x + expr.to(x.dtype)

        # ------------------------------------------------
        # Edge features
        # ------------------------------------------------
        # Inference + Bayesian: skip materializing [E, embedding_dim] rel_emb upfront
        # (5.93 GB for the test graph). EGATConv computes it per chunk instead.
        _inference_bayesian = (not self.training) and self.use_bayesian

        if edge_weight is not None:
            edge_weight = edge_weight.unsqueeze(1)  # [E, 1]
        else:
            edge_weight = torch.ones(edge_type.shape[0], 1, device=x.device)

        if _inference_bayesian:
            efeats = None  # computed per chunk inside EGATConv
        else:
            rel_emb = self.relation_embedding[edge_type]  # [E, embedding_dim]
            if self.use_bayesian:
                efeats = rel_emb
            else:
                efeats = torch.cat([rel_emb, edge_weight], dim=1)  # [E, embedding_dim+1]
                efeats = self.edge_project(efeats)

        # DGL expects graph object — cache topology across epochs (only features change)
        src, dst = edge_index
        cache_key = (src.data_ptr(), dst.data_ptr(), x.size(0))
        if not hasattr(self, '_graph_cache') or self._graph_cache_key != cache_key:
            self._graph_cache = dgl.graph((src, dst), num_nodes=x.size(0))
            self._graph_cache_key = cache_key
        graph = self._graph_cache
        graph.ndata['h'] = x
        if efeats is not None:
            graph.edata['f'] = efeats

        _capture = getattr(self, '_capture_attn', False)
        for i, conv in enumerate(self.convs):
            conv._capture_attn = _capture
            if self.training:
                # Gradient checkpointing: recompute intermediates during backward
                # instead of retaining ~15 GB of Bayesian + chunked-attention tensors.
                # src/dst are passed explicitly so EGATConv skips graph.edges() during
                # recomputation — that DGL call allocates a CUDA Range array which fails
                # under memory pressure after ~100 epochs of fragmentation.
                def _conv_fn(x_, ef_,
                             _c=conv, _g=graph, _et=edge_type, _ew=edge_weight,
                             _src=src, _dst=dst):
                    return _c(_g, x_, ef_, edge_type=_et, edge_weight=_ew,
                              src=_src, dst=_dst)
                x, efeats = grad_checkpoint(_conv_fn, x, efeats, use_reentrant=False)
            else:
                # Layer 0 inference Bayesian: pass relation_embedding weight matrix so
                # EGATConv can compute rel_emb per chunk — avoids [E, emb] upfront alloc.
                # Layer 1+ inference: efeats is [E, emb] evolved features from prev layer;
                # EGATConv uses it as rel_emb per chunk (relation_emb_weight=None path).
                _rew = self.relation_embedding if (i == 0 and _inference_bayesian) else None
                x, efeats = conv(graph, x, efeats, edge_type=edge_type,
                                 edge_weight=edge_weight, src=src, dst=dst,
                                 relation_emb_weight=_rew)
            x = x.mean(dim=1)
            efeats = efeats.mean(dim=1)
            if i != len(self.convs)-1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout_ratio, training=self.training)

        if _capture:
            attn_list = [c._last_attn for c in self.convs if hasattr(c, '_last_attn')]
            if attn_list:
                self._last_attn = torch.stack(attn_list).mean(0)  # [E, num_heads]

        return x
    

    def distmult(self, embedding, triplets):

        s = embedding[triplets[:, 0]]
        r = self.relation_embedding[triplets[:, 1]]
        o = embedding[triplets[:, 2]]

        score = torch.sum(s * r * o, dim=1)
        return score

    def score_loss(self, embedding, triplets, target):

        score = self.distmult(embedding, triplets)
        return F.binary_cross_entropy_with_logits(score, target)

    def reg_loss(self, embedding):

        return torch.mean(embedding.pow(2)) + \
               torch.mean(self.relation_embedding.pow(2))
    

# pylint: enable=W0235
class EGATConv(nn.Module):
    r"""
    
    Description
    -----------
    Apply Graph Attention Layer over input graph. EGAT is an extension
    of regular `Graph Attention Network <https://arxiv.org/pdf/1710.10903.pdf>`__ 
    handling edge features, detailed description is available in
    `Rossmann-Toolbox <https://pubmed.ncbi.nlm.nih.gov/34571541/>`__ (see supplementary data).
     The difference appears in the method how unnormalized attention scores :math:`e_{ij}`
     are obtain:
        
    .. math::
        e_{ij} &= \vec{F} (f_{ij}^{\prime})

        f_{ij}^{\prim} &= \mathrm{LeakyReLU}\left(A [ h_{i} \| f_{ij} \| h_{j}]\right)

    where :math:`f_{ij}^{\prim}` are edge features, :math:`\mathrm{A}` is weight matrix and 
    :math: `\vec{F}` is weight vector. After that resulting node features 
    :math:`h_{i}^{\prim}` are updated in the same way as in regular GAT. 
   
    Parameters
    ----------
    in_node_feats : int
        Input node feature size :math:`h_{i}`.
    in_edge_feats : int
        Input edge feature size :math:`f_{ij}`.
    out_node_feats : int
        Output nodes feature size.
    out_edge_feats : int
        Output edge feature size.
    num_heads : int
        Number of attention heads.
        
    Examples
    ----------
    >>> import dgl
    >>> import torch as th
    >>> from dgl.nn import EGATConv
    >>> 
    >>> num_nodes, num_edges = 8, 30
    >>>#define connections
    >>> u, v = th.randint(num_nodes, num_edges), th.randint(num_nodes, num_edges) 
    >>> graph = dgl.graph((u,v))    

    >>> node_feats = th.rand((num_nodes, 20)) 
    >>> edge_feats = th.rand((num_edges, 12))
    >>> egat = EGATConv(in_node_feats=20,
                          in_edge_feats=12,
                          out_node_feats=15,
                          out_edge_feats=10,
                          num_heads=3)
    >>> #forward pass                    
    >>> new_node_feats, new_edge_feats = egat(graph, node_feats, edge_feats)
    >>> new_node_feats.shape, new_edge_feats.shape
    ((8, 3, 12), (30, 3, 10))
    """
    def __init__(self,
                 in_node_feats,
                 in_edge_feats,
                 out_node_feats,
                 out_edge_feats,
                 num_heads,
                    num_relations,
    use_bayesian=True,
    default_edge_weight=1.0,
                 **kw_args):
        
        super().__init__()
        self._num_heads = num_heads
        self._out_node_feats = out_node_feats
        self._out_edge_feats = out_edge_feats
        self.fc_nodes = nn.Linear(in_node_feats, out_node_feats*num_heads, bias=True)
        self.fc_edges = nn.Linear(in_edge_feats + 2*in_node_feats, out_edge_feats*num_heads, bias=False)
        self.fc_attn = nn.Linear(out_edge_feats, num_heads, bias=False)
        self.use_bayesian=use_bayesian
        if use_bayesian:
            self.edge_project = nn.Linear(in_edge_feats + 1, out_edge_feats)
            self.edge_weight_mean_mlp = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Linear(16, 8),
                nn.ReLU(),
                nn.Linear(8, 1),
                nn.Sigmoid()
            )

            self.edge_weight_var_mlp = nn.Sequential(
                nn.Linear(1, 16),
                nn.ReLU(),
                nn.Linear(16, 8),
                nn.ReLU(),
                nn.Linear(8, 1),
                 nn.Sigmoid()
            )

            self.var_scale = nn.Parameter(torch.ones(num_relations))
            self.mean_scale = nn.Parameter(torch.ones(num_relations))

        self.reset_parameters()

    def reset_parameters(self):
        """
        Reinitialize learnable parameters.
        """
        gain = init.calculate_gain('relu')
        init.xavier_normal_(self.fc_nodes.weight, gain=gain)
        init.xavier_normal_(self.fc_edges.weight, gain=gain)
        init.xavier_normal_(self.fc_attn.weight, gain=gain)

        if self.use_bayesian:
            # Initialize mean network to pass through confidence (identity-like)
            nn.init.xavier_uniform_(self.edge_weight_mean_mlp[0].weight)
            nn.init.zeros_(self.edge_weight_mean_mlp[0].bias)
            nn.init.xavier_uniform_(self.edge_weight_mean_mlp[2].weight)
            nn.init.zeros_(self.edge_weight_mean_mlp[2].bias)
            with torch.no_grad():
                self.edge_weight_mean_mlp[4].weight.fill_(0.1)
                self.edge_weight_mean_mlp[4].bias.fill_(0.0)

            # Initialize variance network: higher variance for lower confidence
            nn.init.xavier_uniform_(self.edge_weight_var_mlp[0].weight)
            nn.init.zeros_(self.edge_weight_var_mlp[0].bias)
            nn.init.xavier_uniform_(self.edge_weight_var_mlp[2].weight)
            nn.init.zeros_(self.edge_weight_var_mlp[2].bias)
            with torch.no_grad():
                self.edge_weight_var_mlp[4].weight.fill_(-0.5)
                self.edge_weight_var_mlp[4].bias.fill_(0.5)


    def edge_attention(self, edges):
        #extract features
        h_src = edges.src['h']
        h_dst = edges.dst['h']
        f = edges.data['f']
        #stack h_i | f_ij | h_j
        stack = th.cat([h_src, f, h_dst], dim=-1)
        # apply FC and activation
        f_out = self.fc_edges(stack)
        f_out = nn.functional.leaky_relu(f_out)
        f_out = f_out.view(-1, self._num_heads, self._out_edge_feats)
        # apply FC to reduce edge_feats to scalar
        a = self.fc_attn(f_out).sum(-1).unsqueeze(-1)

        return {'a': a, 'f' : f_out}

    def message_func(self, edges):
        return {'h': edges.src['h'], 'a': edges.data['a']}

    def reduce_func(self, nodes):
        alpha = nn.functional.softmax(nodes.mailbox['a'], dim=1)
        h = th.sum(alpha * nodes.mailbox['h'], dim=1)
        return {'h': h}

    def forward(self, graph, nfeats, efeats, edge_type=None, edge_weight=None,
                src=None, dst=None, relation_emb_weight=None):
        r"""
        Compute new node and edge features.

        Parameters
        ----------
        graph : DGLGraph
            The graph.
        nfeats : torch.Tensor
            The input node feature of shape :math:`(*, D_{in})`
            where:
                :math:`D_{in}` is size of input node feature,
                :math:`*` is the number of nodes.
        efeats: torch.Tensor
             The input edge feature of shape :math:`(*, F_{in})`
             where:
                 :math:`F_{in}` is size of input node feauture,
                 :math:`*` is the number of edges.
        relation_emb_weight : nn.Parameter, optional
            When provided (inference Bayesian, layer 0), rel_emb is computed
            per chunk as relation_emb_weight[edge_type[s:e]] instead of reading
            from a pre-materialized [E, emb] tensor, saving ~6 GB peak memory.

        Returns
        -------
        pair of torch.Tensor
            node output features followed by edge output features
            The node output feature of shape :math:`(*, H, D_{out})`
            The edge output feature of shape :math:`(*, H, F_{out})`
            where:
                :math:`H` is the number of heads,
                :math:`D_{out}` is size of output node feature,
                :math:`F_{out}` is size of output edge feature.
        """

        with graph.local_scope():
            graph.ndata['h'] = nfeats

            if src is None or dst is None:
                src, dst = graph.edges()
            num_edges = src.shape[0]
            _CHUNK = 200_000

            # ── Inference Bayesian chunk path ──────────────────────────────────
            # Avoids two OOM sources: (1) [E, emb] rel_emb via relation_emb_weight
            # per-chunk lookup; (2) f_chunks list + th.cat doubling via pre-allocated
            # full_a / full_f tensors (lazily sized on the first chunk's dtype).
            _inference_bayes = (not self.training) and self.use_bayesian
            if _inference_bayes:
                assert edge_weight is not None
                log_ew = torch.log1p(edge_weight.view(-1, 1).float().abs())  # [E, 1]
                full_a, full_f = None, None
                for _s in range(0, num_edges, _CHUNK):
                    _e   = min(_s + _CHUNK, num_edges)
                    # relation_emb_weight → layer 0: compute rel_emb on the fly.
                    # efeats (not None) → layer 1+: use evolved edge features from prev layer.
                    if relation_emb_weight is not None:
                        _re = relation_emb_weight[edge_type[_s:_e]]
                    else:
                        _re = efeats[_s:_e]
                    _ew  = log_ew[_s:_e]
                    _wm  = self.edge_weight_mean_mlp(_ew) * self.mean_scale[edge_type[_s:_e]].view(-1, 1)
                    _wv  = (self.edge_weight_var_mlp(_ew)
                            * F.softplus(self.var_scale[edge_type[_s:_e]]).view(-1, 1) + 1e-6)
                    _eff = _wm / (1.0 + _wv)
                    _ef  = self.edge_project(th.cat([_re, _eff], dim=1))
                    _h_src = nfeats[src[_s:_e]]
                    _h_dst = nfeats[dst[_s:_e]]
                    _stack = th.cat([_h_src, _ef, _h_dst], dim=-1)
                    _fout  = nn.functional.leaky_relu(self.fc_edges(_stack))
                    _fout  = _fout.view(-1, self._num_heads, self._out_edge_feats)
                    _a     = self.fc_attn(_fout).sum(-1).unsqueeze(-1)
                    if full_a is None:
                        # Lazy allocation on first chunk so dtype matches actual output.
                        full_a = _a.new_empty(num_edges, self._num_heads, 1)
                        full_f = _fout.new_empty(num_edges, self._num_heads,
                                                 self._out_edge_feats)
                    full_a[_s:_e] = _a
                    full_f[_s:_e] = _fout
                    del _re, _ew, _wm, _wv, _eff, _ef, _h_src, _h_dst, _stack, _fout, _a
                graph.edata['a'] = full_a
                graph.edata['f'] = full_f

            else:
                # ── Training path (or non-Bayesian inference) ─────────────────
                if self.use_bayesian:
                    rel_emb = efeats

                    assert edge_weight is not None, "edge_weight must be provided for 'bayesian' mode"
                    edge_weight = edge_weight.view(-1, 1).float()  # Shape: [num_edges, 1]
                    edge_weight = torch.log1p(edge_weight.abs())   # compress heterogeneous scales: STRING[0-1]→[0-0.69], expr(log2,~4-15)→[1.6-2.8], BioGRID(binary 1.0)→[0.69]

                    # Compute mean and variance of edge weight distribution
                    # μ: refined mean from input confidence
                    weight_mean = self.edge_weight_mean_mlp(edge_weight)  # [num_edges, 1]
                    weight_mean = weight_mean * self.mean_scale[edge_type].view(-1, 1)  # [num_edges, 1]

                    # σ²: variance (uncertainty) - higher for lower confidence
                    weight_var_raw = self.edge_weight_var_mlp(edge_weight)  # [num_edges, 1]
                    weight_var = weight_var_raw * F.softplus(self.var_scale[edge_type]).view(-1, 1) + 1e-6

                    # During training: stochastic sample; during eval fallback: mean / (1 + var)
                    if self.training:
                        eps = torch.randn_like(weight_mean)
                        effective_weight = weight_mean + eps * torch.sqrt(weight_var)
                        effective_weight = torch.clamp(effective_weight, 0, 1)
                    else:
                        effective_weight = weight_mean / (1.0 + weight_var)

                    efeats = torch.cat([rel_emb, effective_weight], dim=1)  # [E, embedding_dim+1]
                    efeats = self.edge_project(efeats)

                graph.edata['f'] = efeats

                # Chunked edge attention — avoids materializing [E, 600] all at once.
                # src/dst are passed in from the wrapper to avoid graph.edges() which
                # triggers a DGL CUDA Range allocation that OOMs under fragmentation.
                a_chunks, f_chunks = [], []
                for _start in range(0, num_edges, _CHUNK):
                    _end = min(_start + _CHUNK, num_edges)
                    _h_src = nfeats[src[_start:_end]]
                    _h_dst = nfeats[dst[_start:_end]]
                    _f     = efeats[_start:_end]
                    _stack = th.cat([_h_src, _f, _h_dst], dim=-1)
                    _fout  = nn.functional.leaky_relu(self.fc_edges(_stack))
                    _fout  = _fout.view(-1, self._num_heads, self._out_edge_feats)
                    _a     = self.fc_attn(_fout).sum(-1).unsqueeze(-1)
                    a_chunks.append(_a)
                    f_chunks.append(_fout)
                graph.edata['a'] = th.cat(a_chunks, dim=0)
                graph.edata['f'] = th.cat(f_chunks, dim=0)

            nfeats_ = self.fc_nodes(nfeats)
            nfeats_ = nfeats_.view(-1, self._num_heads, self._out_node_feats)

            # Chunked message passing — replaces update_all which gathers
            # edges.src['h'] for ALL edges at once ([E, H, D] ≈ 3 GB OOM).
            # Manual scatter softmax + chunked scatter_add keeps peak at
            # [chunk, H, D] per iteration.
            _a_raw = graph.edata['a'].squeeze(-1)          # [E, H]
            _N     = nfeats.shape[0]
            _H, _D = self._num_heads, self._out_node_feats

            # ── Scatter softmax (per-destination normalisation) ────────────
            _a_max = _a_raw.new_zeros(_N, _H)
            _a_max.scatter_reduce_(
                0, dst.unsqueeze(1).expand_as(_a_raw),
                _a_raw, reduce='amax', include_self=True)
            _a_exp = torch.exp(_a_raw - _a_max[dst])       # [E, H]
            _a_sum = _a_raw.new_zeros(_N, _H)
            _a_sum.scatter_add_(
                0, dst.unsqueeze(1).expand_as(_a_exp), _a_exp)
            # Cast to nfeats_.dtype: dividing by (tensor + python-float 1e-16)
            # upcasts to float32 under AMP, which would mismatch _h and _aggr.
            _alpha = (_a_exp / (_a_sum[dst] + 1e-16)).to(nfeats_.dtype)  # [E, H]

            # ── Chunked weighted aggregation ──────────────────────────────
            _aggr = torch.zeros(_N, _H, _D,
                                device=_alpha.device, dtype=nfeats_.dtype)
            _E = src.shape[0]
            for _s in range(0, _E, _CHUNK):
                _e   = min(_s + _CHUNK, _E)
                _cs  = _e - _s
                _h   = nfeats_[src[_s:_e]]                 # [cs, H, D]
                _msg = _alpha[_s:_e].unsqueeze(-1) * _h    # [cs, H, D]
                _idx = dst[_s:_e].view(-1, 1, 1).expand(_cs, _H, _D)
                _aggr.scatter_add_(0, _idx, _msg.to(_aggr.dtype))

            graph.ndata['h'] = _aggr

            # Capture raw attention scores before local_scope exits
            if getattr(self, '_capture_attn', False):
                self._last_attn = graph.edata['a'].detach().squeeze(-1)  # [E, num_heads]

            return graph.ndata.pop('h'), graph.edata.pop('f')
    