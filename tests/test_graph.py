"""Random dropping on graphs: DropEdge, DropNode, DropMessage, DropGNN."""
from __future__ import annotations

import unittest

from _helpers import TestCase, nn, torch, tr

graph = tr.graph


def ring(n: int = 6) -> torch.Tensor:
    """An undirected ring as 2n directed edges."""
    source = torch.arange(n)
    target = (source + 1) % n
    return torch.cat([torch.stack([source, target]), torch.stack([target, source])], dim=1)


class TestDropEdge(TestCase):
    def test_count_mode_removes_an_exact_number(self):
        edges = ring(10)                                         # 20 directed edges
        for p, kept in ((0.25, 15), (0.5, 10), (0.0, 20), (1.0, 0), (0.33, 13)):
            with self.subTest(p=p):
                out = graph.drop_edge(edges, p)
                self.assertEqual(out.shape, (2, kept))
        out, mask = graph.drop_edge(edges, 0.25, return_mask=True)
        self.assertTrue(torch.equal(out, edges[:, mask]))
        self.assertEqual(int(mask.sum()), 15)

    def test_the_kept_edges_are_a_subset_in_the_original_order(self):
        edges = ring(8)
        out, mask = graph.drop_edge(edges, 0.5, return_mask=True)
        self.assertEqual(mask.dtype, torch.bool)
        position = mask.nonzero().flatten()
        self.assertTrue(torch.equal(position, position.sort().values))
        self.assertTrue(torch.equal(out, edges[:, position]))

    def test_undirected_keeps_or_drops_both_directions(self):
        edges = ring(12)
        for mode in ("count", "bernoulli"):
            with self.subTest(mode=mode):
                out = graph.drop_edge(edges, 0.5, mode=mode, undirected=True, num_nodes=12)
                pairs = {(int(a), int(b)) for a, b in out.t()}
                self.assertTrue(all((b, a) in pairs for a, b in pairs))
        out = graph.drop_edge(edges, 0.5, undirected=True)       # 12 undirected edges -> 6 kept -> 12 columns
        self.assertEqual(out.shape[1], 12)

    def test_bernoulli_rate(self):
        edges = torch.randint(0, 50, (2, 20000))
        out = graph.drop_edge(edges, 0.3, mode="bernoulli")
        self.assertAlmostEqual(out.shape[1] / 20000, 0.7, delta=0.02)

    def test_nothing_is_dropped_in_evaluation(self):
        edges = ring(5)
        self.assertTrue(torch.equal(graph.drop_edge(edges, 0.9, training=False), edges))
        drop = graph.DropEdge(0.9).eval()
        self.assertTrue(torch.equal(drop(edges), edges))
        empty = torch.zeros(2, 0, dtype=torch.long)
        self.assertEqual(graph.drop_edge(empty, 0.5).shape, (2, 0))

    def test_the_module_selects_edge_attributes(self):
        edges = ring(6)
        attributes = torch.arange(12.0)
        drop = graph.DropEdge(0.5)
        kept, kept_attributes = drop(edges, attributes)
        self.assertEqual(kept.shape[1], 6)
        for column, value in zip(kept.t(), kept_attributes):
            original = edges[:, int(value)]
            self.assertTrue(torch.equal(column, original))
        self.assertClose(drop.keep_probability(), 0.5)
        self.assertEqual(graph.DropEdge(keep=0.8).p, 1.0 - 0.8)

    def test_arguments_are_checked(self):
        with self.assertRaises(ValueError):
            graph.drop_edge(ring(4), 0.5, mode="half")
        with self.assertRaises(ValueError):
            graph.drop_edge(torch.zeros(3, 4, dtype=torch.long), 0.5)
        with self.assertRaises(ValueError):
            graph.drop_edge(ring(4), 1.5)
        with self.assertRaises(ValueError):
            graph.DropEdge(0.5, mode="half")

    def test_gcn_norm_matches_the_dense_formula(self):
        edges = torch.tensor([[0, 1, 1, 2, 0, 3], [1, 0, 2, 1, 3, 0]])
        index, weight = graph.gcn_norm(edges, 4)
        dense = torch.zeros(4, 4)
        dense[index[1], index[0]] = weight                       # row = target, column = source
        adjacency = torch.zeros(4, 4)
        adjacency[edges[1], edges[0]] = 1.0
        adjacency = adjacency + torch.eye(4)
        inverse = adjacency.sum(dim=1).pow(-0.5)
        self.assertClose(dense, inverse[:, None] * adjacency * inverse[None, :])
        index, weight = graph.gcn_norm(edges, 5, add_self_loops=False)      # node 4 is isolated
        self.assertEqual(index.shape[1], 6)
        self.assertTrue(torch.isfinite(weight).all())


class TestDropNodeAndMessage(TestCase):
    def test_drop_node_removes_whole_rows(self):
        x = torch.ones(2000, 7)
        out = graph.drop_node(x, 0.25)
        row = out[:, 0]
        self.assertTrue(torch.equal(out, row[:, None].expand_as(out)))
        self.assertClose(row.unique(), torch.tensor([0.0, 1.0 / 0.75]))
        self.assertAlmostEqual(out.mean().item(), 1.0, delta=0.05)
        self.assertIs(graph.drop_node(x, 0.25, training=False), x)
        self.assertIs(graph.drop_node(x, 0.0), x)
        self.assertEqual(graph.drop_node(x, 1.0).abs().sum().item(), 0.0)

    def test_drop_node_module(self):
        drop = graph.DropNode()
        self.assertEqual(drop.p, 0.5)
        x = torch.randn(30, 4, 3)
        out = drop(x)
        dropped = out.flatten(1).abs().sum(dim=1) == 0
        self.assertTrue(dropped.any() and not dropped.all())
        self.assertClose(out[~dropped], x[~dropped] * 2.0)
        self.assertIs(drop.eval()(x), x)

    def test_drop_message_masks_single_entries(self):
        messages = torch.ones(4000, 5)
        out = graph.drop_message(messages, 0.4)
        self.assertClose(out.unique(), torch.tensor([0.0, 1.0 / 0.6]))
        self.assertAlmostEqual((out == 0).float().mean().item(), 0.4, delta=0.02)
        rows_partly_dropped = ((out == 0).any(dim=1) & (out != 0).any(dim=1)).float().mean().item()
        self.assertGreater(rows_partly_dropped, 0.8)             # entries, not whole edges
        self.assertIs(graph.DropMessage(0.4).eval()(messages), messages)

    def test_propagate_sums_messages_at_the_targets(self):
        x = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 3.0]])
        edges = torch.tensor([[0, 1, 2, 2], [1, 2, 0, 1]])
        weight = torch.tensor([1.0, 0.5, 2.0, 1.0])
        out = graph.propagate(x, edges, weight)
        expected = torch.tensor([[6.0, 6.0], [4.0, 3.0], [0.0, 1.0]])
        self.assertClose(out, expected)
        self.assertClose(graph.propagate(x, edges, weight, num_nodes=5)[:3], expected)
        self.assertClose(graph.propagate(x, edges, weight, message_dropout=0.9, training=False), expected)

    def test_grand_consistency_by_hand(self):
        a = torch.tensor([[0.8, 0.2], [0.5, 0.5]])
        b = torch.tensor([[0.6, 0.4], [0.1, 0.9]])
        mean = (a + b) / 2
        sharp = mean.pow(2.0)
        sharp = sharp / sharp.sum(dim=1, keepdim=True)
        expected = 0.5 * ((a - sharp).pow(2).sum() + (b - sharp).pow(2).sum())
        self.assertClose(graph.grand_consistency([a, b], temperature=0.5), expected)
        self.assertClose(graph.grand_consistency([a, b], temperature=0.5, reduction="mean"), expected / 2)
        self.assertClose(graph.grand_consistency([a, a], temperature=1.0), 0.0)
        with self.assertRaises(ValueError):
            graph.grand_consistency([a, b], temperature=0.0)

    def test_grand_target_is_a_constant_by_default(self):
        a = torch.tensor([[0.7, 0.3]], requires_grad=True)
        b = torch.tensor([[0.4, 0.6]])
        loss = graph.grand_consistency([a, b], temperature=0.5)
        (gradient,) = torch.autograd.grad(loss, a)
        mean = (a.detach() + b) / 2
        sharp = mean.pow(2.0) / mean.pow(2.0).sum()
        self.assertClose(gradient, (a.detach() - sharp))        # d/da of 0.5 * |a - target|^2


class TestGraphConvAndDropGNN(TestCase):
    def test_graph_conv_is_a_normalised_convolution_in_evaluation(self):
        conv = graph.GraphConv(5, 3, dropout=0.5, drop_node=0.5, drop_edge=0.5, drop_message=0.5).eval()
        x, edges = torch.randn(6, 5), ring(6)
        index, weight = graph.gcn_norm(edges, 6)
        expected = graph.propagate(conv.linear(x), index, weight, num_nodes=6) + conv.bias
        self.assertClose(conv(x, edges), expected)
        self.assertClose(conv(x, edges), conv(x, edges))

    def test_graph_conv_trains(self):
        conv = graph.GraphConv(5, 3, drop_node=0.2, drop_edge=0.25, drop_message=0.2)
        out = conv(torch.randn(6, 5), ring(6))
        self.assertEqual(out.shape, (6, 3))
        out.sum().backward()
        self.assertIsNotNone(conv.linear.weight.grad)
        out = conv(torch.randn(6, 5), ring(6), torch.rand(12))
        self.assertEqual(out.shape, (6, 3))

    def test_graph_conv_can_be_gated(self):
        conv = graph.GraphConv(5, 3)
        tr.convert(conv, tr.DropConnect(0.5))
        self.assertIsInstance(conv.linear, tr.MaskedLinear)
        self.assertEqual(conv(torch.randn(6, 5), ring(6)).shape, (6, 3))

    def test_dropgnn_averages_runs_in_both_modes(self):
        class Record(nn.Module):
            def __init__(self):
                super().__init__()
                self.seen = []

            def forward(self, x, edge_index):
                self.seen.append((x.clone(), edge_index.clone()))
                return x

        x, edges = torch.ones(40, 3), ring(40)
        model = Record()
        gnn = graph.DropGNN(model, runs=5, p=0.25).eval()        # dropping is part of the model, also in eval
        out, runs = gnn(x, edges, return_runs=True)
        self.assertEqual(runs.shape, (5, 40, 3))
        self.assertClose(out, runs.mean(dim=0))
        self.assertEqual(len(model.seen), 5)
        self.assertTrue(any((seen == 0).any() for seen, _ in model.seen))
        self.assertTrue(all(torch.equal(index, edges) for _, index in model.seen))     # edges stay in place
        self.assertClose(graph.DropGNN(model, 3, 0.2, aggregate="sum")(x, edges).mean(), 3 * 0.8, atol=0.5)

    def test_dropgnn_remove_mode_deletes_the_edges_of_dropped_nodes(self):
        class Record(nn.Module):
            def forward(self, x, edge_index):
                alive = x.abs().sum(dim=1) > 0
                assert bool(alive[edge_index[0]].all()) and bool(alive[edge_index[1]].all())
                self.count = edge_index.shape[1]
                return x

        model = Record()
        gnn = graph.DropGNN(model, runs=4, p=0.3, mode="remove")
        gnn(torch.ones(30, 2), ring(30))
        self.assertLess(model.count, 60)
        with self.assertRaises(ValueError):
            graph.DropGNN(model, 0, 0.1)
        with self.assertRaises(ValueError):
            graph.DropGNN(model, 2, 0.1, mode="x")
        with self.assertRaises(ValueError):
            graph.DropGNN(model, 2, 0.1, aggregate="max")

    def test_cards(self):
        for name in ("drop_edge", "drop_node", "drop_message", "drop_gnn"):
            self.assertEqual(tr.info(name).family, "graph")
        self.assertEqual(tr.available("graph"), ["drop_edge", "drop_gnn", "drop_message", "drop_node"])


if __name__ == "__main__":
    unittest.main()
