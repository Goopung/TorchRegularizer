"""Random dropping for graph neural networks: DropEdge, DropNode, DropMessage and DropGNN.

The module does not depend on a graph library.  A graph is given the way
PyTorch Geometric gives it: ``edge_index`` is a ``2 x E`` tensor of node
indices with one column ``(source, target)`` per directed edge, so an
undirected edge appears as two columns, and the node features are an
``N x C`` matrix.

The four methods differ in what they remove, which is easiest to see on the
matrix of messages (one row per directed edge, one column per feature), the
view of the DropMessage paper:

==============  ==========================================================
Dropout         single entries of the node features, hence the same column
                entries of every message a node sends
DropEdge        whole rows of the message matrix (one edge)
DropNode        all rows that leave one node
DropMessage     single entries of the message matrix
==============  ==========================================================

:class:`GraphConv` is a plain graph convolution that offers all four, for
experiments and tests.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, check_probability, resolve_drop_rate
from ..core.registry import register

__all__ = ["drop_edge", "DropEdge", "drop_node", "DropNode", "drop_message", "DropMessage", "DropGNN",
           "gcn_norm", "propagate", "GraphConv", "grand_consistency"]


def _num_nodes(edge_index: Tensor, num_nodes: Optional[int]) -> int:
    if num_nodes is not None:
        return int(num_nodes)
    return int(edge_index.max()) + 1 if edge_index.numel() else 0


# -------------------------------------------------------------------------------- DropEdge
def drop_edge(edge_index: Tensor, p: float, training: bool = True, *, mode: str = "count",
              undirected: bool = False, num_nodes: Optional[int] = None, return_mask: bool = False
              ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    """Remove a random subset of the edges (DropEdge; Rong et al., arXiv:1907.10903, Eq. 2).

    Parameters
    ----------
    edge_index:
        ``2 x E`` tensor of directed edges.
    p:
        Fraction of the edges to remove.
    mode:
        ``"count"`` removes a uniformly random subset of exactly ``E * p`` edges,
        which is what the paper describes (the number is rounded to the nearest
        integer; the paper does not say how).  ``"bernoulli"`` removes every edge
        independently with probability ``p``.
    undirected:
        Treat the two directions of an edge as one unit, so that both are kept or
        both are removed.  The paper does not say which it does; without this
        option the result of dropping on an undirected graph is a directed graph.
    return_mask:
        Also return the boolean mask of the kept columns, to select edge
        attributes with.

    Call it again for every epoch (or step) of training, and once per layer for
    the layer-wise variant.  The paper re-normalises the adjacency after
    dropping; :func:`gcn_norm` does that.  Nothing is dropped when ``training``
    is false.
    """
    check_probability(p, "p")
    if mode not in ("count", "bernoulli"):
        raise ValueError("mode must be 'count' or 'bernoulli'")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("edge_index must have shape 2 x E")
    edges = edge_index.shape[1]
    device = edge_index.device
    if not training or p == 0.0 or edges == 0:
        keep = torch.ones(edges, dtype=torch.bool, device=device)
    else:
        group = None
        units = edges
        if undirected:
            n = _num_nodes(edge_index, num_nodes)
            low, high = edge_index.min(dim=0)[0], edge_index.max(dim=0)[0]
            _, group = torch.unique(low * n + high, return_inverse=True)      # one id per undirected edge
            units = int(group.max()) + 1
        if mode == "count":
            dropped = min(units, int(units * p + 0.5))
            unit_keep = torch.ones(units, dtype=torch.bool, device=device)
            unit_keep[torch.randperm(units, device=device)[:dropped]] = False
        else:
            unit_keep = torch.rand(units, device=device) >= p
        keep = unit_keep if group is None else unit_keep[group]
    kept = edge_index[:, keep]
    return (kept, keep) if return_mask else kept


@register
class DropEdge(Regularizer):
    """DropEdge as a module: ``edge_index = drop(edge_index)`` once per training step (or per layer).

    With edge attributes, ``edge_index, edge_attr = drop(edge_index, edge_attr)``.
    The paper searches the fraction of kept edges per model and data set (its
    best drop rates range from 0.05 to 0.95) and gives no default.
    """

    info = MethodInfo(
        name="drop_edge", title="DropEdge", family="graph",
        distribution="uniform subset of fixed size (or bernoulli)", granularity="edge",
        scaling="none; the adjacency is re-normalised after dropping (gcn_norm), and the full graph is used "
                "at inference",
        source="Rong, Huang, Xu, Huang, arXiv:1907.10903 (Eq. 2; ICLR 2020 according to the authors' repository)",
        status="paper",
        notes="The paper removes a subset of exactly E * p edges (mode='count', rounded to the nearest integer, "
              "which the paper leaves open); mode='bernoulli' drops edges independently. The paper does not say "
              "whether the two directions of an undirected edge are dropped together; undirected=True does that.",
    )
    scaling = "none"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, mode: str = "count",
                 undirected: bool = False) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.5)
        if mode not in ("count", "bernoulli"):
            raise ValueError("mode must be 'count' or 'bernoulli'")
        self.mode = mode
        self.undirected = bool(undirected)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, edge_index: Tensor, edge_attr: Optional[Tensor] = None, num_nodes: Optional[int] = None):
        kept, mask = drop_edge(edge_index, self.p, self.training, mode=self.mode, undirected=self.undirected,
                               num_nodes=num_nodes, return_mask=True)
        if edge_attr is None:
            return kept
        return kept, edge_attr[mask]

    def extra_repr(self) -> str:
        return f"p={self.p:g}, mode={self.mode!r}, undirected={self.undirected}"


def gcn_norm(edge_index: Tensor, num_nodes: Optional[int] = None, edge_weight: Optional[Tensor] = None,
             add_self_loops: bool = True) -> Tuple[Tensor, Tensor]:
    """Symmetric normalisation ``D^-1/2 (A + I) D^-1/2`` of Kipf and Welling, as edge weights.

    Returns ``(edge_index, weight)`` with the self-loops appended when
    ``add_self_loops`` is true (the input is assumed to have none).  ``D`` is the
    degree matrix of ``A + I``, counted at the target of every edge.  DropEdge
    applies this to the graph that is left after dropping.
    """
    n = _num_nodes(edge_index, num_nodes)
    device = edge_index.device
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1], device=device)
    if add_self_loops:
        loops = torch.arange(n, device=device)
        edge_index = torch.cat([edge_index, torch.stack([loops, loops])], dim=1)
        edge_weight = torch.cat([edge_weight, edge_weight.new_ones(n)])
    degree = edge_weight.new_zeros(n).index_add(0, edge_index[1], edge_weight)
    inverse = degree.clamp_min(torch.finfo(degree.dtype).tiny).pow(-0.5)
    inverse = torch.where(degree > 0, inverse, torch.zeros_like(inverse))
    return edge_index, inverse[edge_index[0]] * edge_weight * inverse[edge_index[1]]


# -------------------------------------------------------------------------------- DropNode
def drop_node(x: Tensor, p: float, training: bool = True) -> Tensor:
    """Zero the whole feature row of a random subset of the nodes (DropNode of GRAND).

    ``x`` is ``N x ...``; each node is dropped with probability ``p`` and the
    rows that stay are divided by ``1 - p``, so the expectation is ``x``.  The
    identity when ``training`` is false.
    """
    check_probability(p, "p")
    if not training or p == 0.0:
        return x
    keep = 1.0 - p
    mask = torch.empty((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device).bernoulli_(keep)
    if keep > 0.0:
        mask = mask / keep
    return x * mask


@register
class DropNode(Regularizer):
    """DropNode: drop all features of a node at once (Feng et al., GRAND, NeurIPS 2020).

    Unlike dropout, which masks single entries of the feature matrix, DropNode
    removes whole rows, so that in the propagation step every node aggregates
    from a random subset of its (multi-hop) neighbours.  GRAND applies it to the
    input features before a parameter-free propagation and trains with the
    consistency loss :func:`grand_consistency` over several DropNode samples.
    The paper uses a drop rate of 0.5 in all experiments.
    """

    info = MethodInfo(
        name="drop_node", title="DropNode", family="graph", distribution="bernoulli", granularity="node",
        scaling="inverted: kept rows are divided by the keep probability; the identity at inference",
        source="Feng, Zhang, Dong, Han, Luan, Xu, Yang, Kharlamov, Tang, NeurIPS 2020, arXiv:2005.11079 (Sec. 3.1)",
        status="paper",
    )
    scaling = "inverted"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.5)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        return drop_node(x, self.p, self.training)

    def extra_repr(self) -> str:
        return f"p={self.p:g}"


def grand_consistency(probabilities: Sequence[Tensor], temperature: float = 0.5, *, detach_target: bool = True,
                      reduction: str = "sum") -> Tensor:
    """Consistency loss of GRAND over ``S`` stochastic predictions (its Eq. 2 and 3).

    ``probabilities`` holds the class probabilities ``nodes x classes`` of ``S``
    forward passes with different DropNode masks.  Their mean is sharpened,
    ``target_ij = mean_ij^(1/T) / sum_c mean_ic^(1/T)``, and the loss is
    ``(1/S) sum_s sum_i |target_i - prediction_i^(s)|^2``.  The paper adds it to
    the supervised loss with a weight between 0.5 and 1 and uses ``S`` of 2 to 4
    and ``T`` of 0.2 to 0.5.

    ``detach_target`` treats the sharpened target as a constant; the paper does
    not say whether it does.  ``reduction="sum"`` sums over the nodes as the
    equation does, ``"mean"`` averages over them.
    """
    if reduction not in ("sum", "mean"):
        raise ValueError("reduction must be 'sum' or 'mean'")
    if not 0.0 < temperature <= 1.0:
        raise ValueError("temperature must lie in (0, 1]")
    stacked = torch.stack(list(probabilities))
    sharpened = stacked.mean(dim=0).pow(1.0 / temperature)
    sharpened = sharpened / sharpened.sum(dim=-1, keepdim=True)
    if detach_target:
        sharpened = sharpened.detach()
    per_node = (stacked - sharpened).pow(2).sum(dim=-1).mean(dim=0)
    return per_node.sum() if reduction == "sum" else per_node.mean()


# ----------------------------------------------------------------------------- DropMessage
def drop_message(messages: Tensor, p: float, training: bool = True) -> Tensor:
    """Drop single entries of the message matrix (DropMessage; Fang et al., AAAI 2023).

    ``messages`` has one row per directed edge.  Every entry is zeroed
    independently with probability ``p`` and the others are divided by
    ``1 - p``.  The identity when ``training`` is false.
    """
    check_probability(p, "p")
    return F.dropout(messages, p, training)


@register
class DropMessage(Regularizer):
    """DropMessage as a module, to apply to the messages of a layer before they are aggregated.

    With :func:`propagate` or :class:`GraphConv` pass the rate as
    ``message_dropout``.  The paper searches the rate from 0.05 to 0.95 per
    model and data set.
    """

    info = MethodInfo(
        name="drop_message", title="DropMessage", family="graph", distribution="bernoulli",
        granularity="entry of the message matrix (edge x feature)",
        scaling="inverted: kept entries are divided by the keep probability; the identity at inference",
        source="Fang, Xiao, Wang, Xu, Yang, Yang, AAAI 2023, arXiv:2204.10037 (Sec. 4.1)",
        status="paper",
        notes="The paper does not say whether the mask is drawn anew for every layer; here every call draws "
              "a new one.",
    )
    scaling = "inverted"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.5)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, messages: Tensor) -> Tensor:
        return drop_message(messages, self.p, self.training)

    def extra_repr(self) -> str:
        return f"p={self.p:g}"


def propagate(x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None, *,
              num_nodes: Optional[int] = None, message_dropout: float = 0.0, training: bool = True) -> Tensor:
    """Sum the messages ``weight * x[source]`` at the target of every edge.

    ``message_dropout`` applies :func:`drop_message` to the matrix of messages
    before the sum.
    """
    source, target = edge_index[0], edge_index[1]
    messages = x[source]
    if edge_weight is not None:
        messages = messages * edge_weight.to(messages.dtype).reshape((-1,) + (1,) * (messages.ndim - 1))
    messages = drop_message(messages, message_dropout, training)
    out = x.new_zeros((x.shape[0] if num_nodes is None else int(num_nodes),) + tuple(x.shape[1:]))
    return out.index_add(0, target, messages)


class GraphConv(nn.Module):
    """A plain graph convolution with every random-dropping method of this module.

    A reference block for experiments and tests, not a tuned architecture.  The
    order is: dropout of feature entries -> DropNode -> DropEdge -> symmetric
    normalisation of what is left -> linear map -> DropMessage on the messages
    -> sum at the targets -> bias.  Its linear map is an ``nn.Linear``, so
    :func:`torchregularizer.convert` can gate it.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, dropout: float = 0.0,
                 drop_node: float = 0.0, drop_edge: float = 0.0, drop_message: float = 0.0,
                 undirected: bool = True, normalize: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.dropout = nn.Dropout(dropout)
        self.drop_node = DropNode(drop_node)
        self.drop_edge = DropEdge(drop_edge, undirected=undirected)
        self.drop_message = DropMessage(drop_message)
        self.normalize = bool(normalize)

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Optional[Tensor] = None) -> Tensor:
        nodes = x.shape[0]
        x = self.drop_node(self.dropout(x))
        if edge_weight is None:
            edge_index = self.drop_edge(edge_index, num_nodes=nodes)
        else:
            edge_index, edge_weight = self.drop_edge(edge_index, edge_weight, num_nodes=nodes)
        if self.normalize:
            edge_index, edge_weight = gcn_norm(edge_index, nodes, edge_weight)
        out = propagate(self.linear(x), edge_index, edge_weight, num_nodes=nodes,
                        message_dropout=self.drop_message.p, training=self.training)
        return out if self.bias is None else out + self.bias


# --------------------------------------------------------------------------------- DropGNN
@register
class DropGNN(nn.Module):
    """Run a graph network several times, each time without a random subset of the nodes (DropGNN).

    In every run each node is removed independently with probability ``p``; the
    outputs of the runs are averaged.  The dropping is part of the model: it
    happens in training and at test time alike, because its purpose is to make
    the network more expressive, not to regularize it (Papp et al., NeurIPS
    2021).

    Parameters
    ----------
    model:
        A module called as ``model(x, edge_index, ...)`` that returns one row
        per node (the node embeddings before the read-out).
    runs:
        Number of runs ``r``.
    p:
        Probability of removing a node in a run.  The paper's experiments derive
        both from the mean number of nodes per graph ``m``: ``r = m`` and
        ``p = 1 / m`` by default, ``p = 2 / m`` with about 20 runs for graph
        classification.
    mode:
        ``"features"`` sets the features of a removed node to zero and leaves
        the edges in place, which is how the paper's experiments implement the
        removal.  ``"remove"`` also deletes the edges of the node, so that it
        neither sends nor receives messages in any layer, the definition in the
        text of the paper.  The two coincide for a network with one layer.
    aggregate:
        ``"mean"`` (the paper's experiments) or ``"sum"`` over the runs.

    ``forward(..., return_runs=True)`` also returns the stacked outputs of the
    runs (``runs x nodes x ...``), which the paper uses for an auxiliary loss on
    the prediction of every single run.
    """

    info = MethodInfo(
        name="drop_gnn", title="DropGNN", family="graph", distribution="bernoulli", granularity="node, per run",
        scaling="none; the runs are aggregated, in training and at test time alike",
        source="Papp, Martinkus, Faber, Wattenhofer, NeurIPS 2021, arXiv:2111.06283",
        status="paper",
        notes="The paper defines removal as 'sends and receives no messages' and implements it in its "
              "experiments by zeroing the features of the node; the two are offered as mode='remove' and "
              "mode='features' (default). The runs are executed one after the other, not in one batch. The "
              "auxiliary loss on single runs is left to the caller.",
    )

    def __init__(self, model: nn.Module, runs: int, p: float, *, mode: str = "features",
                 aggregate: str = "mean") -> None:
        super().__init__()
        if runs < 1:
            raise ValueError("runs must be at least 1")
        if mode not in ("features", "remove"):
            raise ValueError("mode must be 'features' or 'remove'")
        if aggregate not in ("mean", "sum"):
            raise ValueError("aggregate must be 'mean' or 'sum'")
        self.model = model
        self.runs = int(runs)
        self.p = check_probability(p, "p")
        self.mode = mode
        self.aggregate = aggregate

    def forward(self, x: Tensor, edge_index: Tensor, *args, return_runs: bool = False, **kwargs):
        outputs = []
        for _ in range(self.runs):
            keep = torch.rand(x.shape[0], device=x.device) >= self.p
            x_run = x * keep.to(x.dtype).reshape((-1,) + (1,) * (x.ndim - 1))
            edges = edge_index
            if self.mode == "remove":
                edges = edge_index[:, keep[edge_index[0]] & keep[edge_index[1]]]
            outputs.append(self.model(x_run, edges, *args, **kwargs))
        stacked = torch.stack(outputs)
        out = stacked.mean(dim=0) if self.aggregate == "mean" else stacked.sum(dim=0)
        return (out, stacked) if return_runs else out

    def extra_repr(self) -> str:
        return f"runs={self.runs}, p={self.p:g}, mode={self.mode!r}, aggregate={self.aggregate!r}"
