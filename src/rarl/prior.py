"""
Prior distribution construction for the RARL KL regularization term.

The key idea: the prior separates edges that are part of the observed graph
(e.g. power-grid transmission lines) from *latent* edges (potential hidden
dependencies). Graph edges receive a high prior existence probability; the
prior for latent edges is derived so that the *average* existence probability
across all edges equals ``(1 + temperature) * num_graph_edges / num_total_edges``.

``get_priors`` returns a 2-element (exists, no-edge) vector. ``get_prior_tensor``
then expands this to K types: the "exists" probability is split equally across
the first K-1 interaction types, and the last slot holds the "no-edge" probability.
This works for any K >= 2.

``batched_prior`` builds the prior per state for padded graphs (``PriorBatch``): only pairs of real nodes
count, so it follows the topology of every observation.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch import Tensor


def get_priors(
    prob_graph_edges_exist: float,
    num_graph_edges: int,
    num_non_graph_edges: int,
    temperature: float = 0.2,
) -> Tuple[Tensor, Tensor]:
    """
    Compute the two-class prior for graph edges and non-graph (latent) edges.

    The *temperature* controls how many latent edges the prior expects:
    ``(1 + temperature) * num_graph_edges`` edges in total on average.
    Temperature must satisfy ``0 <= temperature < num_non_graph_edges / num_graph_edges``.

    :param prob_graph_edges_exist: Prior probability that a graph edge is active (e.g. 0.9).
    :param num_graph_edges: Number of known graph edges.
    :param num_non_graph_edges: Number of possible latent (non-graph) edges.
    :param temperature: Controls expected number of discovered latent edges.
    :return: ``(prior_graph_edges, prior_non_graph_edges)``, each of shape [2].
    """
    assert num_non_graph_edges > 0
    assert num_graph_edges >= 0
    assert 0 <= temperature < num_non_graph_edges / (num_graph_edges + 1)
    assert 0.0 <= prob_graph_edges_exist <= 1.0

    num_total = num_graph_edges + num_non_graph_edges
    p1 = np.array([prob_graph_edges_exist, 1.0 - prob_graph_edges_exist], dtype=np.float64)
    avg_exist = (1.0 + temperature) * num_graph_edges / num_total
    p_hat = np.array([avg_exist, 1.0 - avg_exist], dtype=np.float64)
    p2 = (num_total * p_hat - num_graph_edges * p1) / num_non_graph_edges

    eps = 1e-6
    p1 = np.clip(p1, 0.0, 1.0).astype(np.float32)
    p1 /= p1.sum()
    p2 = np.clip(p2, 0.0, 1.0).astype(np.float32)
    p2 /= p2.sum()

    assert np.all(p1 >= -eps) and np.isclose(p1.sum(), 1.0, atol=1e-5), \
        f"Prior for graph edges is invalid: {p1}"
    assert np.all(p2 >= -eps) and np.isclose(p2.sum(), 1.0, atol=1e-5), \
        f"Prior for non-graph edges is invalid: {p2}"

    return Tensor(p1), Tensor(p2)


def create_graph_edge_mask(graph_edges: Tensor, all_edges: Tensor) -> Tensor:
    """
    Boolean mask identifying which edges in *all_edges* are graph edges.

    Both directions of each graph edge are matched (undirected semantics).

    :param graph_edges: Known graph edge index [2, E_graph].
    :param all_edges: Full edge index to mask [2, E_all].
    :return: Bool mask [E_all].
    """
    device = all_edges.device
    all_edges_T = all_edges.T  # [E_all, 2]
    graph_edges = graph_edges.to(device)
    mask = torch.zeros(all_edges_T.shape[0], dtype=torch.bool, device=device)
    reversed_edges = graph_edges[[1, 0], :]

    for e in range(graph_edges.shape[1]):
        mask |= torch.all(all_edges_T == graph_edges[:, e], dim=1)
        mask |= torch.all(all_edges_T == reversed_edges[:, e], dim=1)

    return mask


def get_prior_tensor(
    graph_edges: Tensor,
    all_edges: Tensor,
    prior_for_graph_edges: Tensor,
    prior_for_non_graph_edges: Tensor,
    num_edge_types: int = 2,
    return_mask: bool = False,
) -> Tensor:
    """
    Build a per-edge prior tensor of shape [E_all, K].

    Graph edges receive *prior_for_graph_edges*; the rest receive
    *prior_for_non_graph_edges*. When K > 2, the "exists" probability
    (index 0) is split equally across the first K-1 types, while the last
    type represents "no edge".

    :param graph_edges: Known graph edge index [2, E_graph].
    :param all_edges: Full edge index [2, E_all].
    :param prior_for_graph_edges: 2-element prior for graph edges.
    :param prior_for_non_graph_edges: 2-element prior for non-graph edges.
    :param num_edge_types: Number of edge types K.
    :param return_mask: If True, also return the graph-edge boolean mask.
    :return: Prior tensor [E_all, K], optionally ``(prior, mask)``.
    """
    assert prior_for_graph_edges.shape == prior_for_non_graph_edges.shape

    device = all_edges.device
    mask = create_graph_edge_mask(graph_edges, all_edges)
    E = mask.shape[0]
    prior = torch.zeros((E, num_edge_types), dtype=torch.float32, device=device)
    prior_for_graph_edges = prior_for_graph_edges.to(device)
    prior_for_non_graph_edges = prior_for_non_graph_edges.to(device)

    # Spread "exists" probability evenly over the first (K-1) types
    prior[mask, : num_edge_types - 1] = prior_for_graph_edges[0] / (num_edge_types - 1)
    prior[mask, -1] = prior_for_graph_edges[1]
    prior[~mask, : num_edge_types - 1] = prior_for_non_graph_edges[0] / (num_edge_types - 1)
    prior[~mask, -1] = prior_for_non_graph_edges[1]

    return (prior, mask) if return_mask else prior


@dataclass
class PriorBatch:
    """Per-state prior of a batch of padded graphs, on the fully-connected pairs of the node slots.

    Pairs follow the order of :func:`rarl.graph.fully_connected_edge_index` (row-major, no self-loops).

    Attributes:
        prior: Prior over edge types [B, E, K]; the last type is "no edge".
        line_mask: Pair is a line edge of the observed graph (either direction) [B, E].
        pair_mask: Both endpoints are real nodes [B, E]; the KL and the GNN only use these pairs.
    """

    prior: Tensor
    line_mask: Tensor
    pair_mask: Tensor


def resolve_node_mask(node_mask: Optional[Tensor], batch_size: int, num_nodes: int, device: torch.device) -> Tensor:
    """Boolean node mask [B, N]; all nodes are real if the mask is missing or all-False.

    All-False masks come from RLlib's zero-filled dummy batches, which have no real graph.
    """
    if node_mask is None or not node_mask.bool().any():
        return torch.ones(batch_size, num_nodes, dtype=torch.bool, device=device)
    return node_mask.bool()


def line_pair_mask(edge_index: Tensor, edge_mask: Tensor, num_nodes: int) -> Tensor:
    """Which fully-connected pairs are line edges, in either direction.

    Args:
        edge_index: Padded line edges per graph [B, 2, E_max] (local node indices).
        edge_mask: Valid entries of edge_index [B, E_max].
        num_nodes: Node slots per graph N.

    Returns:
        Bool [B, N*(N-1)] in the pair order of `fully_connected_edge_index`.
    """
    B = edge_index.shape[0]
    adj = torch.zeros(B, num_nodes, num_nodes, dtype=torch.bool, device=edge_index.device)
    b, e = torch.nonzero(edge_mask.bool(), as_tuple=True)
    src, dst = edge_index[b, 0, e].long(), edge_index[b, 1, e].long()
    adj[b, src, dst] = True
    adj[b, dst, src] = True
    return _offdiagonal(adj)


def real_pair_mask(node_mask: Tensor) -> Tensor:
    """Pairs whose endpoints are both real nodes, [B, N*(N-1)], from node_mask [B, N]."""
    return _offdiagonal(node_mask[:, :, None] & node_mask[:, None, :])


def _offdiagonal(square: Tensor) -> Tensor:
    """Entries of [B, N, N] without the diagonal, row-major -> [B, N*(N-1)]."""
    n = square.shape[-1]
    keep = ~torch.eye(n, dtype=torch.bool, device=square.device)
    return square[:, keep]


def batched_prior(
    edge_index: Tensor,
    edge_mask: Tensor,
    node_mask: Tensor,
    prob_line_edge: float,
    kappa: float,
    num_edge_types: int = 2,
) -> PriorBatch:
    """Prior of every state, counting only real nodes.

    With n1 line pairs and n0 other pairs among the real nodes, line pairs exist with probability p1 and the
    others with p2 = ((1 + kappa) * n1 - p1 * n1) / n0 (clipped to [0, 1]), so the prior expects
    (1 + kappa) * n1 edges in total. The existence probability is split equally over the first K-1 types.

    Args:
        edge_index: Padded line edges [B, 2, E_max] (local node indices).
        edge_mask: Valid entries of edge_index [B, E_max].
        node_mask: Real nodes [B, N] (see `resolve_node_mask`).
        prob_line_edge: p1, prior existence probability of line edges.
        kappa: Extra edges the prior expects, as a fraction of the line edges.
        num_edge_types: K >= 2.

    Returns:
        The prior and its masks.
    """
    pair_mask = real_pair_mask(node_mask)
    line_mask = line_pair_mask(edge_index, edge_mask, node_mask.shape[1]) & pair_mask
    n1 = line_mask.sum(dim=1).float()
    n0 = (pair_mask & ~line_mask).sum(dim=1).float()
    p2 = (((1.0 + kappa) * n1 - prob_line_edge * n1) / n0.clamp(min=1.0)).clamp(0.0, 1.0)  # [B]
    p_exist = torch.where(line_mask, n1.new_tensor(prob_line_edge), p2[:, None])  # [B, E]
    per_type = (p_exist / (num_edge_types - 1)).unsqueeze(-1).expand(-1, -1, num_edge_types - 1)
    prior = torch.cat([per_type, (1.0 - p_exist).unsqueeze(-1)], dim=-1)
    return PriorBatch(prior=prior, line_mask=line_mask, pair_mask=pair_mask)
