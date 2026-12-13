"""Random dropping on a graph: Dropout, DropEdge, DropNode, DropMessage and DropGNN.

    python examples/06_graph_dropping.py

The graph is drawn at random with three planted communities, and a two-layer
graph network learns the community of a node from one labelled node in eight.
The methods differ in what one random number removes: an entry of the feature
matrix, an edge, a whole node, or one entry of a message.
"""
from __future__ import annotations

from _toy import tr

import torch
from torch import nn

from torchregularizer import graph

NOTICE = "synthetic graph (three planted communities, noisy features); the numbers only illustrate the tools"
FEATURES, HIDDEN, CLASSES = 8, 16, 3


def make_graph(seed: int = 0, size: int = 40, p_in: float = 0.15, p_out: float = 0.02):
    """A planted-partition graph: an edge inside a community is likelier than one between two communities."""
    generator = torch.Generator().manual_seed(seed)
    nodes = CLASSES * size
    labels = torch.arange(nodes) // size
    same = labels[:, None] == labels[None, :]
    probability = torch.where(same, torch.tensor(p_in), torch.tensor(p_out))
    upper = torch.triu(torch.rand(nodes, nodes, generator=generator) < probability, diagonal=1)
    source, target = upper.nonzero(as_tuple=True)
    edge_index = torch.stack([torch.cat([source, target]), torch.cat([target, source])])   # both directions
    centres = torch.randn(CLASSES, FEATURES, generator=generator)
    x = 0.5 * centres[labels] + torch.randn(nodes, FEATURES, generator=generator)
    labelled = torch.zeros(nodes, dtype=torch.bool)
    labelled[torch.randperm(nodes, generator=generator)[: nodes // 8]] = True
    return x, edge_index, labels, labelled


class Network(nn.Module):
    """Two graph convolutions; the keyword arguments choose what is dropped in both of them."""

    def __init__(self, **dropping: float) -> None:
        super().__init__()
        self.first = graph.GraphConv(FEATURES, HIDDEN, **dropping)
        self.second = graph.GraphConv(HIDDEN, CLASSES, **dropping)

    def forward(self, x, edge_index):
        return self.second(torch.relu(self.first(x, edge_index)), edge_index)


def accuracy(model: nn.Module, data, steps: int = 200) -> float:
    """Train on the labelled nodes and return the accuracy on the others."""
    x, edge_index, labels, labelled = data
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x, edge_index)[labelled], labels[labelled]).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(x, edge_index).argmax(-1)
    return (predictions[~labelled] == labels[~labelled]).float().mean().item()


METHODS = {
    "no dropping": lambda: Network(),
    "Dropout 0.3": lambda: Network(dropout=0.3),
    "DropEdge 0.3": lambda: Network(drop_edge=0.3),
    "DropNode 0.3": lambda: Network(drop_node=0.3),
    "DropMessage 0.3": lambda: Network(drop_message=0.3),
    "DropGNN, 8 runs, p = 0.05": lambda: graph.DropGNN(Network(), runs=8, p=0.05),
}


def main() -> None:
    print(NOTICE)
    seeds = range(3)
    x, edge_index, _, labelled = make_graph()
    print(f"{x.shape[0]} nodes, {edge_index.shape[1] // 2} edges, {int(labelled.sum())} labelled nodes; "
          f"cards in the graph family: {tr.available('graph')}")
    print(f"\n{'method':<28} {'accuracy on the unlabelled nodes, ' + str(len(seeds)) + ' graphs':>42}")
    for name, build in METHODS.items():
        values = []
        for seed in seeds:
            torch.manual_seed(seed)
            values.append(accuracy(build(), make_graph(seed)))
        mean = sum(values) / len(values)
        print(f"{name:<28} {mean:>10.3f}   ({', '.join(f'{v:.3f}' for v in values)})")
    print("\nno rate was tuned and three small graphs say nothing about which method is better")
    print("DropGNN drops at test time too: it is part of the model, not a regularizer (see its method card)")


if __name__ == "__main__":
    main()
