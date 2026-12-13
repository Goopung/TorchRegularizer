"""Regularizers of recurrent networks and of token sequences."""
from __future__ import annotations

import unittest

import torch.nn.functional as F
from _helpers import TestCase, mean_output, nn, torch, tr

R = tr.recurrent


class TestZoneout(TestCase):
    def test_function(self):
        previous, new = torch.randn(4, 6), torch.randn(4, 6)
        self.assertClose(R.zoneout(previous, new, 0.0), new)
        self.assertClose(R.zoneout(previous, new, 1.0), previous)
        self.assertClose(R.zoneout(previous, new, 0.3, training=False), 0.3 * previous + 0.7 * new)
        mask = torch.empty(4, 6).bernoulli_(0.5)
        self.assertClose(R.zoneout(previous, new, 0.3, mask=mask), torch.where(mask.bool(), previous, new))
        kept = R.zoneout(torch.zeros(200, 100), torch.ones(200, 100), 0.3)
        self.assertAlmostEqual((kept == 0).float().mean().item(), 0.3, delta=0.02)
        with self.assertRaises(ValueError):
            R.zoneout(previous, new, 1.5)

    def test_lstm_cell(self):
        cell = nn.LSTMCell(5, 7)
        x, h, c = torch.randn(3, 5), torch.randn(3, 7), torch.randn(3, 7)
        with torch.no_grad():
            new_h, new_c = cell(x, (h, c))
            got_h, got_c = R.Zoneout(cell, hidden=0.0, cell_state=0.0)(x, (h, c))
            self.assertClose(got_h, new_h)
            self.assertClose(got_c, new_c)
            got_h, got_c = R.Zoneout(cell, hidden=1.0, cell_state=1.0)(x, (h, c))
            self.assertClose(got_h, h)
            self.assertClose(got_c, c)
            got_h, got_c = R.Zoneout(cell, hidden=0.2, cell_state=0.4).eval()(x, (h, c))
            self.assertClose(got_h, 0.2 * h + 0.8 * new_h)
            self.assertClose(got_c, 0.4 * c + 0.6 * new_c)
            got_h, got_c = R.Zoneout(cell, hidden=0.5, cell_state=0.5)(x, (h, c))
            self.assertTrue(bool(((got_h == h) | (got_h == new_h)).all()))       # every unit is old or new
            self.assertTrue(bool(((got_c == c) | (got_c == new_c)).all()))
            self.assertFalse(torch.equal(got_h == h, got_c == c))                 # separate masks by default

    def test_shared_mask(self):
        cell = nn.LSTMCell(5, 16)
        x, h, c = torch.randn(8, 5), torch.randn(8, 16), torch.randn(8, 16)
        with torch.no_grad():
            got_h, got_c = R.Zoneout(cell, hidden=0.5, cell_state=0.5, shared_mask=True)(x, (h, c))
        kept = got_h == h
        self.assertTrue(torch.equal(kept, got_c == c))
        self.assertTrue(bool(kept.any()) and not bool(kept.all()))

    def test_other_cells_and_sequences(self):
        for cell in (nn.GRUCell(5, 7), nn.RNNCell(5, 7)):
            x, h = torch.randn(3, 5), torch.randn(3, 7)
            with torch.no_grad():
                self.assertClose(R.Zoneout(cell, hidden=0.25).eval()(x, h), 0.25 * h + 0.75 * cell(x, h))
                self.assertClose(R.Zoneout(cell, hidden=0.0)(x), cell(x))         # the state starts at zero
        zoneout = R.Zoneout(nn.LSTMCell(5, 7))
        sequence = torch.randn(3, 9, 5)
        outputs, (h, c) = zoneout.run(sequence)
        self.assertEqual(outputs.shape, (3, 9, 7))
        self.assertClose(outputs[:, -1].detach(), h.detach())
        outputs, _ = zoneout.run(sequence.transpose(0, 1), batch_first=False)
        self.assertEqual(outputs.shape, (9, 3, 7))
        outputs.sum().backward()
        self.assertIsNotNone(zoneout.cell.weight_hh.grad)
        self.assertIn("hidden=0.05, cell_state=0.5", repr(zoneout))
        with self.assertRaises(TypeError):
            R.Zoneout(nn.Linear(5, 7))


class TestRecurrentDropout(TestCase):
    def gates(self, cell, x, h):
        gates = F.linear(x, cell.weight_ih, cell.bias_ih) + F.linear(h, cell.weight_hh, cell.bias_hh)
        return [part for part in gates.chunk(4, dim=1)]

    def test_lstm_cell_by_hand(self):
        cell = R.RecurrentDropoutLSTMCell(5, 7, p=0.4)
        x, h, c = torch.randn(3, 5), torch.randn(3, 7), torch.randn(3, 7)
        mask = torch.empty(3, 7).bernoulli_(0.6)
        with torch.no_grad():
            i, f, g, o = self.gates(cell, x, h)
            got_h, got_c = cell(x, (h, c), mask)
            expected = torch.sigmoid(f) * c + torch.sigmoid(i) * mask * torch.tanh(g)
            self.assertClose(got_c, expected)
            self.assertClose(got_h, torch.sigmoid(o) * torch.tanh(expected))
            _, kept = cell(x, (h, c), torch.zeros(3, 7))
            self.assertClose(kept, torch.sigmoid(f) * c)                          # the memory survives any mask
            cell.eval()
            _, at_test = cell(x, (h, c))
            self.assertClose(at_test, torch.sigmoid(f) * c + torch.sigmoid(i) * 0.6 * torch.tanh(g))

    def test_inverted_scaling_and_the_plain_cell(self):
        cell = R.RecurrentDropoutLSTMCell(5, 7, p=0.4, scaling="inverted")
        plain = nn.LSTMCell(5, 7)
        plain.load_state_dict(cell.state_dict())                                  # same parameter names
        x, h, c = torch.randn(3, 5), torch.randn(3, 7), torch.randn(3, 7)
        mask = torch.empty(3, 7).bernoulli_(0.6)
        with torch.no_grad():
            i, f, g, o = self.gates(cell, x, h)
            _, got = cell(x, (h, c), mask)
            self.assertClose(got, torch.sigmoid(f) * c + torch.sigmoid(i) * (mask / 0.6) * torch.tanh(g))
            cell.eval()
            for a, b in zip(cell(x, (h, c)), plain(x, (h, c))):
                self.assertClose(a, b)
            none = R.RecurrentDropoutLSTMCell(5, 7, p=0.0)
            none.load_state_dict(plain.state_dict())
            for a, b in zip(none(x), plain(x)):
                self.assertClose(a, b)
        self.assertEqual(R.RecurrentDropoutLSTMCell(5, 7).p, 0.25)
        self.assertEqual(R.RecurrentDropoutLSTMCell(5, 7, keep=0.9).p, 1.0 - 0.9)
        self.assertIn("scaling='inverted'", repr(cell))
        with self.assertRaises(ValueError):
            R.RecurrentDropoutLSTMCell(5, 7, scaling="none")

    def test_one_mask_per_sequence(self):
        cell = R.RecurrentDropoutLSTMCell(5, 7, p=0.5)
        sequence = torch.randn(4, 6, 5)
        with torch.no_grad():
            torch.manual_seed(8)
            outputs, _ = cell.run(sequence, per_sequence=True)
            torch.manual_seed(8)
            mask = cell.sample_mask(4, sequence)
            state, expected = None, []
            for t in range(6):
                state = cell(sequence[:, t], state, mask)
                expected.append(state[0])
            self.assertClose(outputs, torch.stack(expected, dim=1))
            self.assertEqual(mask.shape, (4, 7))
            self.assertTrue(bool(((mask == 0) | (mask == 1)).all()))
            cell.eval()
            first, _ = cell.run(sequence, per_sequence=True)
            second, _ = cell.run(sequence)
            self.assertClose(first, second)                                       # no randomness at inference
        self.assertAlmostEqual(cell.sample_mask(2000).mean().item(), 0.5, delta=0.02)

    def test_gru_cell(self):
        cell = R.RecurrentDropoutGRUCell(5, 7, p=0.0)
        plain = nn.GRUCell(5, 7)
        plain.load_state_dict(cell.state_dict())
        x, h = torch.randn(3, 5), torch.randn(3, 7)
        with torch.no_grad():
            self.assertClose(cell(x, h), plain(x, h))
            self.assertClose(cell(x), plain(x))
            dropped = R.RecurrentDropoutGRUCell(5, 7, p=0.5)
            dropped.load_state_dict(plain.state_dict())
            z = torch.sigmoid(F.linear(x, plain.weight_ih, plain.bias_ih).chunk(3, dim=1)[1]
                              + F.linear(h, plain.weight_hh, plain.bias_hh).chunk(3, dim=1)[1])
            self.assertClose(dropped(x, h, torch.zeros(3, 7)), z * h)             # the candidate is dropped entirely
            outputs, last = dropped.run(torch.randn(3, 4, 5), per_sequence=True)
            self.assertEqual(outputs.shape, (3, 4, 7))
            self.assertClose(outputs[:, -1], last)
            dropped.eval()
            n = (plain(x, h) - z * h) / (1 - z)                                   # the candidate of the plain cell
            self.assertClose(dropped(x, h), (1 - z) * 0.5 * n + z * h, atol=1e-5)


class TestVariationalRNN(TestCase):
    def test_without_dropout_it_is_the_lstm(self):
        cell = nn.LSTMCell(5, 7)
        lstm = nn.LSTM(5, 7, batch_first=True)
        with torch.no_grad():
            lstm.weight_ih_l0.copy_(cell.weight_ih)
            lstm.weight_hh_l0.copy_(cell.weight_hh)
            lstm.bias_ih_l0.copy_(cell.bias_ih)
            lstm.bias_hh_l0.copy_(cell.bias_hh)
            sequence = torch.randn(4, 6, 5)
            expected, (h, c) = lstm(sequence)
            outputs, (got_h, got_c) = R.VariationalRNN(cell)(sequence)
            self.assertClose(outputs, expected, atol=1e-5)
            self.assertClose(got_h, h[0], atol=1e-5)
            self.assertClose(got_c, c[0], atol=1e-5)
            evaluated, _ = R.VariationalRNN(cell, 0.5, 0.5).eval()(sequence)
            self.assertClose(evaluated, expected, atol=1e-5)
            time_first, _ = R.VariationalRNN(cell, batch_first=False)(sequence.transpose(0, 1))
            self.assertClose(time_first.transpose(0, 1), expected, atol=1e-5)
            start = (torch.randn(4, 7), torch.randn(4, 7))
            expected, _ = lstm(sequence, (start[0][None], start[1][None]))
            outputs, _ = R.VariationalRNN(cell)(sequence, start)
            self.assertClose(outputs, expected, atol=1e-5)

    def relu_cell(self, recurrent: float):
        cell = nn.RNNCell(4, 4, bias=False, nonlinearity="relu")
        with torch.no_grad():
            cell.weight_ih.copy_(torch.eye(4))
            cell.weight_hh.copy_(recurrent * torch.eye(4))
        return cell

    def test_the_input_mask_is_the_same_at_every_step(self):
        sequence = torch.rand(64, 5, 4) + 0.5
        with torch.no_grad():
            outputs, _ = R.VariationalRNN(self.relu_cell(0.0), input_p=0.5)(sequence)
        ratio = outputs / sequence                                                # the mask, since h_t = x_t * z
        self.assertClose(ratio, ratio[:, :1].expand_as(ratio), atol=1e-6)
        self.assertClose(ratio.unique(), torch.tensor([0.0, 2.0]), atol=1e-6)
        self.assertGreater(ratio[:, 0].unique(dim=0).shape[0], 1)                 # another mask per sequence

    def test_the_state_mask_is_the_same_at_every_step(self):
        sequence = torch.rand(64, 4, 4) + 0.5
        with torch.no_grad():
            outputs, _ = R.VariationalRNN(self.relu_cell(1.0), state_p=0.5)(sequence)
        h1, h2, h3, h4 = outputs.unbind(1)
        self.assertClose(h1, sequence[:, 0])                                      # the first state is zero
        masks = [(h2 - sequence[:, 1]) / h1, (h3 - sequence[:, 2]) / h2, (h4 - sequence[:, 3]) / h3]
        self.assertClose(masks[0], masks[1], atol=1e-4)
        self.assertClose(masks[1], masks[2], atol=1e-4)
        self.assertTrue(bool(((masks[0].abs() < 1e-4) | ((masks[0] - 2.0).abs() < 1e-4)).all()))
        self.assertTrue(bool((masks[0] > 1).any()) and bool((masks[0] < 1).any()))

    def test_lstm_masks_act_on_the_input_and_the_hidden_state(self):
        cell = nn.LSTMCell(5, 7)
        module = R.VariationalRNN(cell, input_p=0.3, state_p=0.4)
        sequence = torch.randn(6, 4, 5)
        with torch.no_grad():
            torch.manual_seed(3)
            outputs, _ = module(sequence)
            torch.manual_seed(3)
            z_x = torch.empty(6, 5).bernoulli_(0.7) / 0.7
            z_h = torch.empty(6, 7).bernoulli_(0.6) / 0.6
            state, expected = (torch.zeros(6, 7), torch.zeros(6, 7)), []
            for t in range(4):
                state = cell(sequence[:, t] * z_x, (state[0] * z_h, state[1]))    # the cell state is not masked
                expected.append(state[0])
            self.assertClose(outputs, torch.stack(expected, dim=1))
        self.assertIn("input_p=0.3, state_p=0.4", repr(module))
        with self.assertRaises(TypeError):
            R.VariationalRNN(nn.LSTM(5, 7))


class TestWeightDrop(TestCase):
    def test_lstm(self):
        lstm = nn.LSTM(5, 7, num_layers=2, batch_first=True)
        module = R.WeightDrop(lstm)
        self.assertEqual(module.weights, ["weight_hh_l0", "weight_hh_l1"])
        self.assertEqual(module.p, 0.5)
        sequence = torch.randn(4, 6, 5)
        module.eval()
        with torch.no_grad():
            reference = lstm(sequence)[0]
            self.assertClose(module(sequence)[0], reference)
        module.train()
        raw = lstm.weight_hh_l0.detach().clone()
        flat = list(lstm._flat_weights)
        outputs = module(sequence)[0]
        self.assertFalse(torch.allclose(outputs.detach(), reference))
        self.assertTrue(torch.equal(lstm.weight_hh_l0.detach(), raw))             # the raw weight is untouched
        self.assertTrue(all(a is b for a, b in zip(lstm._flat_weights, flat)))    # and back in its place
        outputs.sum().backward()
        zero = (lstm.weight_hh_l0.grad == 0).float().mean().item()
        self.assertTrue(0.3 < zero < 0.7, zero)                                   # dropped weights get no gradient
        self.assertEqual((lstm.weight_ih_l0.grad == 0).float().mean().item(), 0.0)
        with self.assertRaises(RuntimeError):
            module(torch.randn(4, 6, 9))                                          # wrong input size
        self.assertTrue(all(a is b for a, b in zip(lstm._flat_weights, flat)))
        with torch.no_grad():
            self.assertClose(R.WeightDrop(lstm, p=0.0)(sequence)[0], reference)
        self.assertEqual(R.WeightDrop(nn.GRU(5, 7, bidirectional=True)).weights,
                         ["weight_hh_l0", "weight_hh_l0_reverse"])

    def test_other_modules_through_named_weights(self):
        linear = nn.Linear(4, 3, bias=False)
        with self.assertRaises(ValueError):
            R.WeightDrop(linear)
        with self.assertRaises(KeyError):
            R.WeightDrop(linear, ["weigth"])
        module = R.WeightDrop(linear, "weight", p=0.5)
        identity = torch.eye(4)
        with torch.no_grad():
            ratio = module(identity).t() / linear.weight                          # the dropped weight over the raw one
            self.assertClose(ratio.unique(), torch.tensor([0.0, 2.0]))
            self.assertClose(mean_output(module, identity, 4000), linear(identity), atol=0.06)
            rows = R.WeightDrop(linear, ["weight"], p=0.5, variational=True)
            for _ in range(8):
                ratio = rows(identity).t() / linear.weight
                self.assertClose(ratio, ratio[:, :1].expand_as(ratio))            # whole rows at once
            self.assertClose(module.eval()(identity), linear(identity))
        self.assertIn("variational=True", repr(rows))
        self.assertEqual(len(list(module.parameters())), 1)


class TestEmbeddingAndWordDropout(TestCase):
    def test_word_types_are_dropped_together(self):
        embedding = nn.Embedding(50, 8)
        tokens = torch.tensor([[1, 2, 1, 3, 2, 1], [4, 1, 4, 4, 2, 7]])
        with torch.no_grad():
            plain = embedding(tokens)
            self.assertClose(R.embedding_dropout(embedding, tokens, 0.5, training=False), plain)
            self.assertClose(R.embedding_dropout(embedding, tokens, 0.0), plain)
            seen = set()
            for _ in range(10):
                ratio = R.embedding_dropout(embedding, tokens, 0.5) / plain
                self.assertClose(ratio, ratio[..., :1].expand_as(ratio))          # a whole vector at once
                factor = ratio[..., 0]
                for word in (1, 2, 4):
                    values = factor[tokens == word].unique()
                    self.assertEqual(values.numel(), 1)                           # also across the two sequences
                seen.update(factor.unique().tolist())
            self.assertEqual(seen, {0.0, 2.0})
            mean = torch.zeros_like(plain)
            for _ in range(3000):
                mean += R.embedding_dropout(embedding, tokens, 0.2) / 3000
            self.assertClose(mean, plain, atol=0.15)

    def test_one_mask_per_sequence(self):
        embedding = nn.Embedding(20, 4)
        with torch.no_grad():
            tokens = torch.full((200, 3), 5)
            factor = (R.embedding_dropout(embedding, tokens, 0.5, per_sequence=True) / embedding(tokens))[..., 0]
            self.assertClose(factor, factor[:, :1].expand_as(factor))             # constant within a sequence
            self.assertClose(factor[:, 0].unique(), torch.tensor([0.0, 2.0]))     # and different between sequences
            time_first = torch.full((3, 200), 5)
            factor = (R.embedding_dropout(embedding, time_first, 0.5, per_sequence=True, batch_first=False)
                      / embedding(time_first))[..., 0]
            self.assertClose(factor, factor[:1].expand_as(factor))
            self.assertClose(factor[0].unique(), torch.tensor([0.0, 2.0]))
        with self.assertRaises(ValueError):
            R.embedding_dropout(embedding, torch.tensor([1, 2, 3]), 0.5, per_sequence=True)

    def test_module_padding_and_gradient(self):
        embedding = nn.Embedding(10, 4, padding_idx=0)
        module = R.EmbeddingDropout(embedding)
        self.assertEqual(module.p, 0.1)
        tokens = torch.tensor([[0, 3, 0, 4]])
        out = R.EmbeddingDropout(embedding, 0.5)(tokens)
        self.assertClose(out[0, 0].detach(), torch.zeros(4))
        out.sum().backward()
        self.assertIsNotNone(embedding.weight.grad)
        with torch.no_grad():
            self.assertClose(module.eval()(tokens), embedding(tokens))
        self.assertIn("p=0.1", repr(module))
        self.assertEqual(len(list(module.parameters())), 1)

    def test_word_dropout(self):
        tokens = torch.randint(2, 100, (200, 50))
        out = R.word_dropout(tokens, 0.3, unk_index=1)
        self.assertEqual(out.dtype, tokens.dtype)
        self.assertAlmostEqual((out == 1).float().mean().item(), 0.3, delta=0.02)
        self.assertTrue(torch.equal(out[out != 1], tokens[out != 1]))
        self.assertIs(R.word_dropout(tokens, 0.3, 1, training=False), tokens)
        protect = tokens % 2 == 0
        hidden = R.word_dropout(tokens, 1.0, 1, protect=protect)
        self.assertTrue(torch.equal(hidden[protect], tokens[protect]))
        self.assertTrue(bool((hidden[~protect] == 1).all()))
        module = R.WordDropout(unk_index=1)
        self.assertEqual(module.p, 0.25)
        self.assertAlmostEqual((module(tokens) == 1).float().mean().item(), 0.25, delta=0.02)
        self.assertIs(module.eval()(tokens), tokens)
        self.assertIn("unk_index=1", repr(module))

    def test_dropped_mean(self):
        embeddings = torch.randn(5, 7, 3)
        self.assertClose(R.dropped_mean(embeddings, 0.5, training=False), embeddings.mean(dim=1))
        self.assertClose(R.dropped_mean(embeddings, 0.0), embeddings.mean(dim=1))
        self.assertClose(R.dropped_mean(embeddings, 1.0), embeddings.mean(dim=1))   # nothing left: keep everything
        lengths = torch.tensor([7, 3, 1, 5, 2])
        mask = torch.arange(7)[None, :] < lengths[:, None]
        masked = torch.stack([embeddings[row, :length].mean(dim=0) for row, length in enumerate(lengths.tolist())])
        self.assertClose(R.dropped_mean(embeddings, 0.5, training=False, mask=mask), masked)
        torch.manual_seed(5)
        got = R.dropped_mean(embeddings, 0.5, mask=mask)
        torch.manual_seed(5)
        kept = mask & (torch.rand(5, 7) >= 0.5)
        kept = torch.where(kept.any(dim=1, keepdim=True), kept, mask)
        expected = torch.stack([embeddings[row][kept[row]].mean(dim=0) for row in range(5)])
        self.assertClose(got, expected)
        self.assertFalse(torch.allclose(got, masked))


class TestActivationRegularization(TestCase):
    def test_both_conventions(self):
        output = torch.randn(4, 6, 5)
        self.assertClose(R.activation_regularization(output), 2.0 * output.pow(2).mean())
        self.assertClose(R.activation_regularization(output, 0.5, "paper"), 0.5 * output.norm(dim=-1).mean())
        change = output[:, 1:] - output[:, :-1]
        self.assertClose(R.temporal_activation_regularization(output), change.pow(2).mean())
        self.assertClose(R.temporal_activation_regularization(output, 3.0, "paper"), 3.0 * change.norm(dim=-1).mean())
        along_first = output[1:] - output[:-1]
        self.assertClose(R.temporal_activation_regularization(output, batch_first=False), along_first.pow(2).mean())
        self.assertClose(R.temporal_activation_regularization(output[:, :1]), 0.0)
        with self.assertRaises(ValueError):
            R.temporal_activation_regularization(torch.randn(4, 5))
        for function in (R.activation_regularization, R.temporal_activation_regularization):
            with self.assertRaises(ValueError):
                function(output, 1.0, "norm")

    def test_module(self):
        dropped, raw = torch.randn(4, 6, 5), torch.randn(4, 6, 5)
        module = R.ActivationRegularization(2.0, 1.0)
        expected = 2.0 * dropped.pow(2).mean() + (raw[:, 1:] - raw[:, :-1]).pow(2).mean()
        self.assertClose(module(dropped, raw), expected)
        self.assertClose(module(dropped), 2.0 * dropped.pow(2).mean() + (dropped[:, 1:] - dropped[:, :-1]).pow(2).mean())
        self.assertIn("alpha=2, beta=1", repr(module))
        with self.assertRaises(ValueError):
            R.ActivationRegularization(convention="norm")

    def test_cards(self):
        self.assertEqual(sorted(tr.available("recurrent")),
                         ["activation_regularization", "embedding_dropout", "recurrent_dropout", "variational_rnn",
                          "weight_drop", "word_dropout", "zoneout"])


if __name__ == "__main__":
    unittest.main()
