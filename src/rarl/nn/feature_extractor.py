"""
RAFeatureExtractor: combines an NRI encoder with RAGNN.

This is the central nn.Module for the RARL pipeline:
  1. Encoder predicts edge-type logits for every ordered pair of node slots.
  2. Softmax gives the posterior p(z|x) that is used in the KL loss.
  3. The graph mode turns the logits into edge weights (see ``GraphMode``).
  4. RAGNN performs conditioned message passing on the real nodes to produce a graph embedding.

Padded graphs: with a node mask, padded nodes are excluded from the encoder's attention, pairs with a padded
endpoint get no messages, and RAGNN (incl. its readout) only sees real nodes. ``last_pair_mask`` marks the pairs
of real nodes, for the KL loss.
"""

import time
from typing import Callable, Literal, Optional, Tuple, get_args

import torch
import torch.nn.functional as F
from torch import nn, Tensor

from .encoder import GraphormerNRIEncoder
from .ragnn import RAGNN
from .readout import ReadoutType
from .sampling import GumbelSoftmax
from .sparsification import sparse_top_k_posterior
from ..graph import fully_connected_edge_index_batched

# How the encoder's logits become edge weights for RAGNN:
#   "sample": hard Gumbel-Softmax samples with straight-through gradients (RL sampling, PPO loss, Junior training)
#   "round":  the most probable edge type of the posterior (evaluation, rollouts, graph recordings)
#   "soft":   the posterior itself (integrated gradients)
GraphMode = Literal["sample", "round", "soft"]

# Replaces the encoder's edge-type probabilities before the graph mode applies (analyses: mean graph, prior,
# shuffled pairs, integrated-gradient paths): (posterior [B, E, K], pair_mask [B, E]) -> probabilities [B, E, K].
GraphTransform = Callable[[Tensor, Tensor], Tensor]


def one_hot_argmax(probs: Tensor) -> Tensor:
    """One-hot of the most probable type per row, [..., K] -> [..., K]."""
    return F.one_hot(probs.argmax(dim=-1), probs.shape[-1]).to(probs.dtype)


def compact_real_nodes(
    node_mask: Tensor, edge_index: Tensor, batch: Tensor
) -> Tuple[Tensor, Tensor]:
    """Map slot indices to indices among the real nodes.

    Args:
        node_mask: Real nodes [B*N] (bool).
        edge_index: Edges between real nodes in slot indices [2, E].
        batch: Graph index of every slot [B*N].

    Returns:
        `(edge_index_real, batch_real)`: edges in real-node indices [2, E] and the graph index of every
        real node [n_real].
    """
    new_index = torch.cumsum(node_mask.long(), dim=0) - 1  # slot -> position among the real nodes
    return new_index[edge_index], batch[node_mask]


class RAFeatureExtractor(nn.Module):
    """
    Relation-Aware feature extractor.

    :param x_dim: Input node feature dimension.
    :param graph_max_degree: Maximum node degree in the input graph (used for graph transformer encodings).
    :param graph_max_path_distance: Maximum shortest-path distance in the input graph (used for graph transformer encodings).
    :param hidden_dim_enc: Hidden dimension for the encoder.
    :param num_layers_enc: Number of encoder layers.
    :param num_attention_heads_enc: Number of attention heads in the encoder (except last enc layer).
    :param num_edge_types: Number of edge types K (and therefore number of attention head in the last layer)
    :param hidden_dim_gnn: Hidden dimension for the RAGNN.
    :param num_layers_gnn: Number of RAGNN message-passing layers.
    :param x_out_dim: Node embedding dimension of the readout (per substation for the substation readout).
    :param dropout_prob: Dropout probability.
    :param tau: Initial Gumbel-Softmax temperature.
    :param residual: Use residual connections in RAGNN.
    :param top_k_budget: Number of edges per sample passed to RAGNN (0 = disabled, use full FC graph).
        Not supported together with a node mask.
    :param sparsify_threshold: Passed to RAGNN — edges whose summed interaction probability is below
        this value are dropped before message passing. 0.0 disables (default).
    :param diagnose_every: Passed to RAGNN — run self-loop diagnostics every N eval calls.
        0 disables diagnostics (default).
    :param readout: RAGNN readout, ``"mean"`` or ``"substation"`` (needs ``n_sub`` and node substations).
    :param n_sub: Substations per graph (substation readout only).
    """

    def __init__(
        self,
        x_dim: int,
        graph_max_degree: int,
        graph_max_path_distance: int,
        hidden_dim_enc: int,
        num_layers_enc: int,
        num_attention_heads_enc: int,
        num_edge_types: int,
        hidden_dim_gnn: int,
        num_layers_gnn: int,
        x_out_dim: int,
        dropout_prob: float = 0.0,
        tau: float = 1.0,
        residual: bool = True,
        top_k_budget: int = 0,
        conv_type: str = "gcn",
        sparsify_threshold: float = 0.0,
        diagnose_every: int = 0,
        readout: ReadoutType = "mean",
        n_sub: Optional[int] = None,
    ):
        super().__init__()

        self.encoder: nn.Module = GraphormerNRIEncoder(
            x_dim=x_dim,
            hidden_dim=hidden_dim_enc,
            num_edge_types=num_edge_types,
            max_degree=graph_max_degree,
            max_path_distance=graph_max_path_distance,
            num_layers=num_layers_enc,
            num_attention_heads=num_attention_heads_enc
        )
        self.gumbel_softmax = GumbelSoftmax(tau=tau)
        self.gnn = RAGNN(
            x_dim=x_dim,
            hidden_dim=hidden_dim_gnn,
            x_out_dim=x_out_dim,
            num_layers=num_layers_gnn,
            num_edge_types=num_edge_types,
            dropout_prob=dropout_prob,
            residual=residual,
            skip_last=True,
            sparsify_threshold=sparsify_threshold,
            diagnose_every=diagnose_every,
            readout=readout,
            n_sub=n_sub,
        )
        self.x_out_dim = x_out_dim
        self.top_k_budget = top_k_budget
        self.graph_mode: GraphMode = "sample"
        self.last_pair_mask: Optional[Tensor] = None
        self.graph_transform: Optional[GraphTransform] = None
        self._sparsification_stats: dict = {}
        self._timings: dict[str, float] = {}

    def set_tau(self, tau: float) -> None:
        """Update the Gumbel-Softmax temperature (called by the annealing callback)."""
        self.gumbel_softmax.tau = tau

    def set_graph_mode(self, mode: GraphMode) -> None:
        """Select how logits become edge weights (see ``GraphMode``)."""
        if mode not in get_args(GraphMode):
            raise ValueError(f"Unknown graph mode {mode!r}, expected one of {get_args(GraphMode)}")
        self.graph_mode = mode

    def set_graph_transform(self, transform: Optional[GraphTransform]) -> None:
        """Replace the encoder's edge-type probabilities in the following forward passes (None = off).

        The graph mode still applies to the replacement: "round" takes its most probable type, "soft" uses it as
        is (gradients flow into tensors the transform returns), "sample" draws hard samples from it.
        """
        self.graph_transform = transform

    def _transformed_weights(self, posterior: Tensor, pair_mask: Tensor, num_graphs: int) -> Tensor:
        """Edge weights [B*E, K] of the graph transform's probabilities (see ``set_graph_transform``)."""
        K = posterior.shape[-1]
        probs = self.graph_transform(posterior.view(num_graphs, -1, K), pair_mask.view(num_graphs, -1))
        probs = probs.reshape(-1, K)
        return self.edge_weights(torch.log(probs.clamp_min(1e-12)), probs)

    def edge_weights(self, logits: Tensor, posterior: Tensor) -> Tensor:
        """Edge-type weights [E, K] for RAGNN according to ``graph_mode``."""
        if self.graph_mode == "sample":
            return self.gumbel_softmax(logits, hard=True)
        if self.graph_mode == "round":
            return one_hot_argmax(posterior)
        return posterior

    def _drops_absent_edges(self) -> bool:
        """Absent edges (weight 0 for every interaction type) carry no message and no gradient here."""
        return self.graph_mode == "round" or not torch.is_grad_enabled()

    def forward(
        self,
        x: Tensor,
        batch: Optional[Tensor] = None,
        powerline_edge_index: Optional[Tensor] = None,
        edge_set: Optional[Tensor] = None,
        node_mask: Optional[Tensor] = None,
        node_substations: Optional[Tensor] = None,
        edge_weight_override: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """
        Forward pass.

        :param x: Node features [B*N, x_dim] (N node slots per graph, padded nodes included).
        :param batch: Batch vector [B*N]. Defaults to single graph.
        :param powerline_edge_index: Known graph edges [2, B*E'] in slot indices, for the encoder's
            structural encodings.
        :param edge_set: Edges to infer [2, B*E]. Must have a consistent number of edges per graph element.
            Defaults to all ordered pairs of slots (order of ``rarl.graph.fully_connected_edge_index``).
        :param node_mask: Real nodes [B*N] (bool). None = all real.
        :param node_substations: Substation(s) of every slot [B*N, 2], -1 = none (substation readout only).
        :param edge_weight_override: Edge-type weights [B*E, K] used as they are instead of the encoder's (takes
            precedence over ``graph_transform``). The posterior is still returned.
        :return:
            - ``embeddings``: Graph-level features [B, x_out_dim] or [B, n_sub * x_out_dim].
            - ``batched_posterior``: Soft edge-type posterior [B, E, K] over all pairs (``last_pair_mask``
              [B, E] marks the pairs of real nodes).
        """
        BxN = x.shape[0]
        if batch is None:
            batch = torch.zeros(BxN, dtype=torch.long, device=x.device)
        num_graphs = int(batch[-1]) + 1
        if edge_set is None:
            edge_set = fully_connected_edge_index_batched(num_graphs, BxN // num_graphs, x.device)
        if node_mask is not None and self.top_k_budget > 0:
            raise NotImplementedError("Top-K sparsification does not support node masks.")

        # --- Encoder: predict edge-type logits ---
        t0 = time.perf_counter()
        logits: Tensor = self.encoder(
            x=x, batch=batch, edge_set=edge_set, powerline_edge_index=powerline_edge_index, node_mask=node_mask
        )  # [B*E, K]
        self._timings["encoder_ms"] = (time.perf_counter() - t0) * 1000

        posterior: Tensor = F.softmax(logits, dim=-1)  # [B*E, K]
        pair_mask = (torch.ones(edge_set.shape[1], dtype=torch.bool, device=x.device) if node_mask is None
                     else node_mask[edge_set[0]] & node_mask[edge_set[1]])
        if edge_weight_override is not None:
            weights = edge_weight_override
        elif self.graph_transform is not None:
            weights = self._transformed_weights(posterior, pair_mask, num_graphs)
        else:
            weights = self.edge_weights(logits, posterior)

        # --- Edges for RAGNN: optional top-K, then only pairs of real nodes (and present edges if allowed) ---
        gnn_edge_set, gnn_weights = self._sparsify(posterior, weights, edge_set, num_graphs, BxN // num_graphs)
        if self.top_k_budget == 0:
            keep = pair_mask
            if self._drops_absent_edges():
                keep = keep & (gnn_weights[:, :-1].sum(dim=-1) > 0)
            gnn_edge_set, gnn_weights = gnn_edge_set[:, keep], gnn_weights[keep]

        # --- RAGNN on the real nodes ---
        t0 = time.perf_counter()
        gnn_x, gnn_batch, gnn_subs = x, batch, node_substations
        if node_mask is not None:
            gnn_edge_set, gnn_batch = compact_real_nodes(node_mask, gnn_edge_set, batch)
            gnn_x = x[node_mask]
            gnn_subs = None if node_substations is None else node_substations[node_mask]
        embeddings: Tensor = self.gnn(
            x=gnn_x, edge_index=gnn_edge_set, edge_type_posterior=gnn_weights, batch=gnn_batch,
            node_substations=gnn_subs, num_graphs=num_graphs,
        )
        self._timings["gnn_ms"] = (time.perf_counter() - t0) * 1000
        self._timings.update(self.encoder._timings)
        self._timings.update(self.gumbel_softmax._timings)

        # --- Posterior over all pairs [B, E, K] for the KL loss (pairs per graph are contiguous) ---
        self.last_pair_mask = pair_mask.view(num_graphs, -1)
        return embeddings, posterior.view(num_graphs, -1, posterior.shape[-1])

    def _sparsify(
        self, posterior: Tensor, weights: Tensor, edge_set: Tensor, num_graphs: int, num_nodes: int
    ) -> Tuple[Tensor, Tensor]:
        """Optional top-K selection of the edges passed to RAGNN; returns ``(edge_set, weights)``."""
        if self.top_k_budget == 0:
            self._sparsification_stats = {}
            self._timings["sparsification_ms"] = 0.0
            return edge_set, weights
        t0 = time.perf_counter()
        gnn_weights, gnn_edge_set, self._sparsification_stats = sparse_top_k_posterior(
            posterior_flat=posterior, sampled_flat=weights, edge_set=edge_set, K_budget=self.top_k_budget,
            B=num_graphs, N=num_nodes,
        )
        self._timings["sparsification_ms"] = (time.perf_counter() - t0) * 1000
        return gnn_edge_set, gnn_weights
