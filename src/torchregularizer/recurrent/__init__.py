"""Regularization of recurrent networks and of token sequences.

==========================  ==================================================
Zoneout                     keep the previous state of a random subset of units
recurrent dropout           drop the candidate update, not the state
variational RNN dropout     one mask per sequence on inputs and states
WeightDrop                  DropConnect on the hidden-to-hidden weights
embedding / word dropout    drop word types, or replace tokens
AR and TAR                  penalise large and fast-changing activations
==========================  ==================================================

Dropout between the layers of a recurrent network with one mask per sequence is
:class:`torchregularizer.LockedDropout`.  Sequences are ``batch x time x ...``
unless ``batch_first=False`` is given.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, check_probability, resolve_drop_rate
from ..core.registry import register

__all__ = ["zoneout", "Zoneout", "RecurrentDropoutLSTMCell", "RecurrentDropoutGRUCell", "VariationalRNN",
           "WeightDrop", "embedding_dropout", "EmbeddingDropout", "word_dropout", "WordDropout", "dropped_mean",
           "activation_regularization", "temporal_activation_regularization", "ActivationRegularization"]

State = Union[Tensor, Tuple[Tensor, Tensor]]


def _zero_state(cell: nn.Module, x: Tensor) -> State:
    hidden = x.new_zeros(x.shape[0], cell.hidden_size)
    return (hidden, hidden.clone()) if isinstance(cell, nn.LSTMCell) else hidden


def _run(step, inputs: Tensor, state: Optional[State], batch_first: bool) -> Tuple[Tensor, State]:
    """Apply ``step(x_t, state) -> state`` along the time axis; returns the hidden states and the last state."""
    sequence = inputs.unbind(1 if batch_first else 0)
    outputs: List[Tensor] = []
    for x in sequence:
        state = step(x, state)
        outputs.append(state[0] if isinstance(state, tuple) else state)
    return torch.stack(outputs, dim=1 if batch_first else 0), state


# --------------------------------------------------------------------------------- Zoneout
def zoneout(previous: Tensor, new: Tensor, p: float, training: bool = True, mask: Optional[Tensor] = None) -> Tensor:
    """Zoneout of one state: every unit keeps its previous value with probability ``p``.

    In training ``d * previous + (1 - d) * new`` with ``d ~ Bernoulli(p)`` drawn
    per unit and per example; at inference the expectation
    ``p * previous + (1 - p) * new``.  ``mask`` supplies ``d`` (to share it
    between the cell and the hidden state).
    """
    check_probability(p, "p")
    if not training:
        return p * previous + (1.0 - p) * new
    if mask is None:
        mask = torch.empty_like(new).bernoulli_(p)
    return mask * previous + (1.0 - mask) * new


@register
class Zoneout(nn.Module):
    """Zoneout around a recurrent cell (Krueger et al., arXiv:1606.01305).

    ``Zoneout(nn.LSTMCell(10, 20), hidden=0.05, cell_state=0.5)`` is called like
    the cell it wraps, ``h, c = zoneout_cell(x, (h, c))``, and :meth:`run`
    applies it to a whole sequence.  For an ``nn.LSTMCell`` the cell state and
    the hidden state are zoned out as in the paper's Sec. 3.2: the new hidden
    state is computed from the new cell state *before* zoneout; for
    ``nn.GRUCell`` and ``nn.RNNCell`` there is only the hidden state.

    The paper's best rates for a character-level LSTM are 0.5 for the cell and
    0.05 for the hidden state, the defaults here; it reports that 0.05 to 0.2
    on the states is reliably useful.  ``shared_mask`` uses one mask for both
    (the paper's pixel-MNIST runs, with equal rates), which did worse than
    separate masks in its language experiments.
    """

    info = MethodInfo(
        name="zoneout", title="Zoneout", family="recurrent", distribution="bernoulli",
        granularity="unit of the recurrent state, per time step",
        scaling="expectation: the state is the mixture p * previous + (1 - p) * new at inference",
        source="Krueger, Maharaj, Kramar, Pezeshki, Ballas, Ke, Goyal, Bengio, Courville, Pal, arXiv:1606.01305 "
               "(Sec. 3)",
        status="paper",
        notes="The rate is the probability of keeping the previous value; the paper's two formulas use "
              "opposite conventions for the mask and never state the Bernoulli parameter. The test-time "
              "mixture is derived from the paper's statement that the expectation of the noise is used. Masks "
              "are drawn per example and per time step.",
    )

    def __init__(self, cell: nn.Module, hidden: float = 0.05, cell_state: float = 0.5, *,
                 shared_mask: bool = False) -> None:
        super().__init__()
        if not isinstance(cell, (nn.LSTMCell, nn.GRUCell, nn.RNNCell)):
            raise TypeError("cell must be an nn.LSTMCell, nn.GRUCell or nn.RNNCell")
        self.cell = cell
        self.hidden = check_probability(hidden, "hidden")
        self.cell_state = check_probability(cell_state, "cell_state")
        self.shared_mask = bool(shared_mask)

    def forward(self, x: Tensor, state: Optional[State] = None) -> State:
        if state is None:
            state = _zero_state(self.cell, x)
        if not isinstance(self.cell, nn.LSTMCell):
            return zoneout(state, self.cell(x, state), self.hidden, self.training)
        h, c = state
        new_h, new_c = self.cell(x, (h, c))
        mask = torch.empty_like(new_h).bernoulli_(self.hidden) if (self.shared_mask and self.training) else None
        return (zoneout(h, new_h, self.hidden, self.training, mask),
                zoneout(c, new_c, self.cell_state, self.training, mask))

    def run(self, inputs: Tensor, state: Optional[State] = None, batch_first: bool = True) -> Tuple[Tensor, State]:
        """Apply the cell along a sequence; returns the hidden states and the final state."""
        return _run(self, inputs, state, batch_first)

    def extra_repr(self) -> str:
        return f"hidden={self.hidden:g}, cell_state={self.cell_state:g}, shared_mask={self.shared_mask}"


# ----------------------------------------------------------------------- recurrent dropout
class _CandidateDropout:
    """Dropout of the candidate update, shared by the two cells below."""

    p: float
    scaling: str
    training: bool
    hidden_size: int

    def _init_dropout(self, p: Optional[float], keep: Optional[float], scaling: str) -> None:
        if scaling not in ("paper", "inverted"):
            raise ValueError("scaling must be 'paper' or 'inverted'")
        self.p = resolve_drop_rate(p, keep, default=0.25)
        self.scaling = scaling

    def sample_mask(self, batch_size: int, like: Optional[Tensor] = None) -> Tensor:
        """A mask to pass to every time step of one sequence (per-sequence recurrent dropout)."""
        reference = self.weight_hh if like is None else like        # type: ignore[attr-defined]
        return torch.empty(batch_size, self.hidden_size, dtype=reference.dtype,
                           device=reference.device).bernoulli_(1.0 - self.p)

    def _drop(self, candidate: Tensor, mask: Optional[Tensor]) -> Tensor:
        keep = 1.0 - self.p
        if not self.training:
            return candidate * keep if self.scaling == "paper" else candidate
        if mask is None:
            mask = torch.empty_like(candidate).bernoulli_(keep)
        if self.scaling == "inverted" and keep > 0.0:
            mask = mask / keep
        return candidate * mask


@register
class RecurrentDropoutLSTMCell(nn.LSTMCell, _CandidateDropout):
    """An LSTM cell with dropout on the cell update (Semeniuta et al., COLING 2016).

    ``c_t = f_t * c_{t-1} + i_t * d(g_t)`` (the paper's Eq. 9): the dropout
    ``d`` acts on the candidate ``g_t`` only, so that the memory of the cell is
    never erased by a mask.  The class has the parameters of ``nn.LSTMCell``
    and is called like it; ``mask=`` supplies the mask of a time step
    (:meth:`sample_mask` draws one to reuse over a sequence, the per-sequence
    variant of the paper).  The paper's experiments use rates of 0.25 and 0.5.

    ``scaling="paper"`` follows the paper's Eq. 3: the mask is applied as it is
    in training and the candidate is multiplied by the keep probability at
    inference.  ``"inverted"`` divides by the keep probability in training
    instead.
    """

    info = MethodInfo(
        name="recurrent_dropout", title="Recurrent dropout without memory loss", family="recurrent",
        distribution="bernoulli", granularity="unit of the candidate update",
        scaling="the paper's Eq. 3: mask in training, candidate times keep probability at inference; or inverted",
        source="Semeniuta, Severyn, Barth, COLING 2016, arXiv:1603.05118 (Eq. 3, 9, 13)",
        status="paper",
        notes="Masks are drawn per example, and per time step unless a mask is passed in; the paper finds "
              "per-step masks at least as good as per-sequence ones. The GRU version is "
              "RecurrentDropoutGRUCell.",
    )

    def __init__(self, input_size: int, hidden_size: int, p: Optional[float] = None, bias: bool = True, *,
                 keep: Optional[float] = None, scaling: str = "paper") -> None:
        super().__init__(input_size, hidden_size, bias)
        self._init_dropout(p, keep, scaling)

    def forward(self, x: Tensor, state: Optional[Tuple[Tensor, Tensor]] = None,  # type: ignore[override]
                mask: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if state is None:
            state = _zero_state(self, x)
        h, c = state
        gates = F.linear(x, self.weight_ih, self.bias_ih) + F.linear(h, self.weight_hh, self.bias_hh)
        i, f, g, o = gates.chunk(4, dim=1)
        new_c = torch.sigmoid(f) * c + torch.sigmoid(i) * self._drop(torch.tanh(g), mask)
        return torch.sigmoid(o) * torch.tanh(new_c), new_c

    def run(self, inputs: Tensor, state: Optional[Tuple[Tensor, Tensor]] = None, batch_first: bool = True,
            per_sequence: bool = False) -> Tuple[Tensor, Tuple[Tensor, Tensor]]:
        """Apply the cell along a sequence, with one mask for the whole sequence if ``per_sequence``."""
        batch = inputs.shape[0 if batch_first else 1]
        mask = self.sample_mask(batch, inputs) if (per_sequence and self.training) else None
        return _run(lambda x, s: self(x, s, mask), inputs, state, batch_first)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, p={self.p:g}, scaling={self.scaling!r}"


class RecurrentDropoutGRUCell(nn.GRUCell, _CandidateDropout):
    """A GRU cell with dropout on the candidate state (Semeniuta et al., COLING 2016, Eq. 13).

    Written in the gate convention of ``nn.GRUCell``, in which ``z`` multiplies
    the previous state: ``h_t = (1 - z_t) * d(n_t) + z_t * h_{t-1}``.  See
    :class:`RecurrentDropoutLSTMCell` for the options.
    """

    def __init__(self, input_size: int, hidden_size: int, p: Optional[float] = None, bias: bool = True, *,
                 keep: Optional[float] = None, scaling: str = "paper") -> None:
        super().__init__(input_size, hidden_size, bias)
        self._init_dropout(p, keep, scaling)

    def forward(self, x: Tensor, state: Optional[Tensor] = None,  # type: ignore[override]
                mask: Optional[Tensor] = None) -> Tensor:
        if state is None:
            state = _zero_state(self, x)
        gi = F.linear(x, self.weight_ih, self.bias_ih)
        gh = F.linear(state, self.weight_hh, self.bias_hh)
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        candidate = self._drop(torch.tanh(i_n + r * h_n), mask)
        return (1.0 - z) * candidate + z * state

    def run(self, inputs: Tensor, state: Optional[Tensor] = None, batch_first: bool = True,
            per_sequence: bool = False) -> Tuple[Tensor, Tensor]:
        batch = inputs.shape[0 if batch_first else 1]
        mask = self.sample_mask(batch, inputs) if (per_sequence and self.training) else None
        return _run(lambda x, s: self(x, s, mask), inputs, state, batch_first)

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, p={self.p:g}, scaling={self.scaling!r}"


# ----------------------------------------------------------------- variational RNN dropout
@register
class VariationalRNN(nn.Module):
    """Variational dropout for a recurrent cell: one mask per sequence on the input and on the state.

    Gal & Ghahramani (NIPS 2016) drop the same units at every time step,
    including on the recurrent connections: the cell sees ``x_t * z_x`` and
    ``h_{t-1} * z_h`` with masks drawn once per sequence (their Eq. 7, the form
    with tied weights).  ``VariationalRNN(cell, input_p, state_p)(inputs)``
    runs an ``nn.LSTMCell``, ``nn.GRUCell`` or ``nn.RNNCell`` over a sequence
    in that way and returns the hidden states and the final state.  For an LSTM
    the mask is on the hidden state, not on the cell state.

    Dropout between layers and on the output with a per-sequence mask is
    :class:`torchregularizer.LockedDropout`; on the embedding matrix,
    :class:`EmbeddingDropout` with ``per_sequence=True``.
    """

    info = MethodInfo(
        name="variational_rnn", title="Variational RNN dropout", family="recurrent", distribution="bernoulli",
        granularity="unit of the input and of the recurrent state, one mask per sequence",
        scaling="inverted; no dropout at inference (the paper's standard approximation)",
        source="Gal and Ghahramani, NIPS 2016, arXiv:1512.05287 (Sec. 4, Eq. 7)",
        status="paper",
        notes="The paper does not say how the masks are scaled; they are divided by the keep probability "
              "here. The form with separate masks per gate (untied weights) is not implemented. For Monte "
              "Carlo prediction keep the module in training mode and average several passes.",
    )

    def __init__(self, cell: nn.Module, input_p: float = 0.0, state_p: float = 0.0, *,
                 batch_first: bool = True) -> None:
        super().__init__()
        if not isinstance(cell, (nn.LSTMCell, nn.GRUCell, nn.RNNCell)):
            raise TypeError("cell must be an nn.LSTMCell, nn.GRUCell or nn.RNNCell")
        self.cell = cell
        self.input_p = check_probability(input_p, "input_p")
        self.state_p = check_probability(state_p, "state_p")
        self.batch_first = bool(batch_first)

    @staticmethod
    def _mask(batch: int, size: int, p: float, like: Tensor) -> Optional[Tensor]:
        if p == 0.0:
            return None
        keep = 1.0 - p
        mask = torch.empty(batch, size, dtype=like.dtype, device=like.device).bernoulli_(keep)
        return mask / keep if keep > 0.0 else mask

    def forward(self, inputs: Tensor, state: Optional[State] = None) -> Tuple[Tensor, State]:
        batch = inputs.shape[0 if self.batch_first else 1]
        z_x = self._mask(batch, inputs.shape[-1], self.input_p, inputs) if self.training else None
        z_h = self._mask(batch, self.cell.hidden_size, self.state_p, inputs) if self.training else None
        lstm = isinstance(self.cell, nn.LSTMCell)

        def step(x: Tensor, current: Optional[State]) -> State:
            if current is None:
                current = _zero_state(self.cell, x)
            if z_x is not None:
                x = x * z_x
            if z_h is not None:
                current = (current[0] * z_h, current[1]) if lstm else current * z_h
            return self.cell(x, current)

        return _run(step, inputs, state, self.batch_first)

    def extra_repr(self) -> str:
        return f"input_p={self.input_p:g}, state_p={self.state_p:g}, batch_first={self.batch_first}"


# ------------------------------------------------------------------------------ WeightDrop
@register
class WeightDrop(nn.Module):
    """DropConnect on chosen weights of a module, by default the hidden-to-hidden weights of an RNN.

    The weight-dropped LSTM of Merity et al. (ICLR 2018) applies DropConnect to
    the recurrent weight matrices: a mask is drawn once per forward pass, so
    the same weights are missing at every time step and the fast (cuDNN)
    implementation of the LSTM can still be used::

        lstm = WeightDrop(nn.LSTM(400, 1150), p=0.5)
        output, state = lstm(inputs)

    ``weights`` names the parameters to drop; for ``nn.LSTM``, ``nn.GRU`` and
    ``nn.RNN`` the default is every ``weight_hh_l*``.  The raw parameters stay
    where they are, so the optimizer and the checkpoint are unaffected.  The
    paper uses ``p = 0.5``.

    ``variational=True`` drops whole rows of each weight (one mask entry per
    output unit) instead of single weights.
    """

    info = MethodInfo(
        name="weight_drop", title="WeightDrop (weight-dropped LSTM)", family="recurrent",
        distribution="bernoulli", granularity="connection of the recurrent weights, one mask per forward pass",
        scaling="inverted",
        source="Merity, Keskar, Socher, ICLR 2018, arXiv:1708.02182 (Sec. 2); rescaling as in the authors' code "
               "(salesforce/awd-lstm-lm)",
        status="paper+code",
        notes="The paper does not mention rescaling; the authors' code divides the kept weights by the keep "
              "probability, as is done here. One mask is shared by the whole mini-batch.",
    )

    def __init__(self, module: nn.Module, weights: Optional[Sequence[str]] = None, p: Optional[float] = None, *,
                 keep: Optional[float] = None, variational: bool = False) -> None:
        super().__init__()
        self.module = module
        if weights is None:
            if not isinstance(module, nn.RNNBase):
                raise ValueError("name the weights to drop, for example weights=['weight']")
            weights = [name for name, _ in module.named_parameters() if name.startswith("weight_hh")]
        self.weights = [weights] if isinstance(weights, str) else list(weights)
        named = dict(module.named_parameters())
        for name in self.weights:
            if name not in named:
                raise KeyError(f"{type(module).__name__} has no parameter {name!r}")
        self.p = resolve_drop_rate(p, keep, default=0.5)
        self.variational = bool(variational)

    def _dropped(self, weight: Tensor) -> Tensor:
        if not self.variational:
            return F.dropout(weight, self.p, True)
        mask = F.dropout(weight.new_ones((weight.shape[0],) + (1,) * (weight.ndim - 1)), self.p, True)
        return weight * mask

    def forward(self, *args, **kwargs):
        if not self.training or self.p == 0.0:
            return self.module(*args, **kwargs)
        named = dict(self.module.named_parameters())
        dropped = {name: self._dropped(named[name]) for name in self.weights}
        if isinstance(self.module, nn.RNNBase):
            flat, names = self.module._flat_weights, self.module._flat_weights_names
            originals = list(flat)
            try:
                for name, value in dropped.items():
                    flat[names.index(name)] = value
                return self.module(*args, **kwargs)
            finally:
                flat[:] = originals
        return torch.func.functional_call(self.module, dropped, args, kwargs)

    def extra_repr(self) -> str:
        return f"weights={self.weights}, p={self.p:g}, variational={self.variational}"


# ------------------------------------------------------------- embedding and word dropout
def embedding_dropout(embedding: nn.Embedding, tokens: Tensor, p: float, training: bool = True, *,
                      per_sequence: bool = False, batch_first: bool = True) -> Tensor:
    """Look up ``tokens`` in an embedding matrix from which whole word types have been dropped.

    Every row of the matrix (a word type) is removed with probability ``p`` and
    the others are divided by ``1 - p``, so that all occurrences of a dropped
    word disappear together (Gal & Ghahramani, 2016, Sec. 4.2; Merity et al.,
    2018, Sec. 4.3).

    ``per_sequence=False`` draws one mask over the vocabulary per call, shared
    by the mini-batch, as the code of Merity et al. does.  ``per_sequence=True``
    draws a mask per sequence, as Gal & Ghahramani describe; it needs
    ``batch x vocabulary`` random numbers.
    """
    check_probability(p, "p")
    if not training or p == 0.0:
        return embedding(tokens)
    keep = 1.0 - p
    weight = embedding.weight
    if not per_sequence:
        mask = torch.empty(weight.shape[0], 1, dtype=weight.dtype, device=weight.device).bernoulli_(keep)
        mask = mask / keep if keep > 0.0 else mask
        return F.embedding(tokens, weight * mask, embedding.padding_idx, embedding.max_norm,
                           embedding.norm_type, embedding.scale_grad_by_freq, embedding.sparse)
    if tokens.ndim != 2:
        raise ValueError("per_sequence=True expects tokens of shape batch x time (or time x batch)")
    rows = tokens if batch_first else tokens.t()
    types = torch.empty(rows.shape[0], weight.shape[0], dtype=weight.dtype, device=weight.device).bernoulli_(keep)
    mask = torch.gather(types, 1, rows)
    mask = mask / keep if keep > 0.0 else mask
    if not batch_first:
        mask = mask.t()
    return embedding(tokens) * mask.unsqueeze(-1)


@register
class EmbeddingDropout(nn.Module):
    """:func:`embedding_dropout` around an ``nn.Embedding``: ``EmbeddingDropout(embedding, 0.1)(tokens)``.

    Merity et al. use ``p = 0.1``.
    """

    info = MethodInfo(
        name="embedding_dropout", title="Embedding dropout (word-type dropout)", family="recurrent",
        distribution="bernoulli", granularity="row of the embedding matrix (word type)", scaling="inverted",
        source="Gal and Ghahramani, NIPS 2016, arXiv:1512.05287 (Sec. 4.2); Merity, Keskar, Socher, ICLR 2018, "
               "arXiv:1708.02182 (Sec. 4.3)",
        status="paper+code",
        notes="One mask per call shared by the mini-batch follows the code of Merity et al.; "
              "per_sequence=True follows the description of Gal and Ghahramani.",
    )

    def __init__(self, embedding: nn.Embedding, p: Optional[float] = None, *, keep: Optional[float] = None,
                 per_sequence: bool = False, batch_first: bool = True) -> None:
        super().__init__()
        self.embedding = embedding
        self.p = resolve_drop_rate(p, keep, default=0.1)
        self.per_sequence = bool(per_sequence)
        self.batch_first = bool(batch_first)

    def forward(self, tokens: Tensor) -> Tensor:
        return embedding_dropout(self.embedding, tokens, self.p, self.training, per_sequence=self.per_sequence,
                                 batch_first=self.batch_first)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, per_sequence={self.per_sequence}"


def word_dropout(tokens: Tensor, p: float, unk_index: int, training: bool = True, *,
                 protect: Optional[Tensor] = None) -> Tensor:
    """Replace every token by the unknown-word token with probability ``p`` (Bowman et al., CoNLL 2016).

    Used on the inputs of a decoder so that it must rely on its latent
    variable; ``p = 1`` hides the inputs completely.  ``protect`` is a boolean
    mask of positions that are never replaced (padding, sentence boundaries).
    All tokens are kept when ``training`` is false.
    """
    check_probability(p, "p")
    if not training or p == 0.0:
        return tokens
    replace = torch.rand(tokens.shape, device=tokens.device) < p
    if protect is not None:
        replace = replace & ~protect
    return torch.where(replace, torch.full_like(tokens, unk_index), tokens)


@register
class WordDropout(nn.Module):
    """:func:`word_dropout` as a module: ``WordDropout(0.25, unk_index=1)(tokens)``."""

    info = MethodInfo(
        name="word_dropout", title="Word dropout", family="recurrent", distribution="bernoulli",
        granularity="token", scaling="none; tokens are replaced, not rescaled",
        source="Bowman, Vilnis, Vinyals, Dai, Jozefowicz, Bengio, CoNLL 2016, arXiv:1511.06349 (Sec. 3.1); for "
               "the averaging form, Iyyer, Manjunatha, Boyd-Graber, Daume III, ACL 2015 (Sec. 3.1)",
        status="paper",
        notes="The paper of Bowman et al. parameterises the method by the keep rate; here p is the "
              "probability of replacing a token, drawn independently per token. The averaging form of Iyyer et "
              "al. is the function dropped_mean.",
    )

    def __init__(self, p: Optional[float] = None, unk_index: int = 0, *, keep: Optional[float] = None) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.25)
        self.unk_index = int(unk_index)

    def forward(self, tokens: Tensor, protect: Optional[Tensor] = None) -> Tensor:
        return word_dropout(tokens, self.p, self.unk_index, self.training, protect=protect)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, unk_index={self.unk_index}"


def dropped_mean(embeddings: Tensor, p: float, training: bool = True, *, mask: Optional[Tensor] = None) -> Tensor:
    """Average of the token embeddings of a sequence after dropping whole tokens (Iyyer et al., ACL 2015).

    ``embeddings`` is ``batch x time x dim``; every token is dropped with
    probability ``p`` and the mean is taken over the tokens that remain (the
    paper's Eq. 6-8; it uses ``p = 0.3``).  ``mask`` marks the real tokens of
    padded sequences.  A sequence that would lose all its tokens keeps them
    all; the paper does not say what it does in that case.
    """
    check_probability(p, "p")
    valid = torch.ones(embeddings.shape[:2], dtype=torch.bool, device=embeddings.device) if mask is None \
        else mask.to(torch.bool)
    kept = valid
    if training and p > 0.0:
        kept = valid & (torch.rand(valid.shape, device=valid.device) >= p)
        kept = torch.where(kept.any(dim=1, keepdim=True), kept, valid)
    weights = kept.to(embeddings.dtype).unsqueeze(-1)
    return (embeddings * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


# ----------------------------------------------------------------------------- AR and TAR
def activation_regularization(output: Tensor, alpha: float = 2.0, convention: str = "code") -> Tensor:
    """Activation regularization (AR): a penalty on the size of the RNN output.

    Pass the output of the last recurrent layer *after* dropout, ``m * h_t``.
    ``convention="code"`` is ``alpha * mean(output^2)``, what the code of
    Merity et al. computes; ``"paper"`` is ``alpha`` times the Euclidean norm
    of the output vector, as the papers write it, averaged over time steps and
    examples.  AWD-LSTM uses ``alpha = 2``.
    """
    if convention not in ("code", "paper"):
        raise ValueError("convention must be 'code' or 'paper'")
    if convention == "code":
        return alpha * output.pow(2).mean()
    return alpha * output.norm(dim=-1).mean()


def temporal_activation_regularization(output: Tensor, beta: float = 1.0, convention: str = "code",
                                       batch_first: bool = True) -> Tensor:
    """Temporal activation regularization (TAR): a penalty on the change of the RNN output between steps.

    Pass the output of the last recurrent layer *before* dropout.  The
    conventions are those of :func:`activation_regularization`, applied to
    ``h_{t+1} - h_t``.  AWD-LSTM uses ``beta = 1``.
    """
    if convention not in ("code", "paper"):
        raise ValueError("convention must be 'code' or 'paper'")
    if output.ndim != 3:
        raise ValueError("expected a sequence batch x time x features (or time x batch x features)")
    difference = output[:, 1:] - output[:, :-1] if batch_first else output[1:] - output[:-1]
    if difference.numel() == 0:
        return output.new_zeros(())
    if convention == "code":
        return beta * difference.pow(2).mean()
    return beta * difference.norm(dim=-1).mean()


@register
class ActivationRegularization(nn.Module):
    """AR and TAR together: ``ActivationRegularization(2.0, 1.0)(dropped_output, raw_output)``.

    ``dropped_output`` is the output of the last recurrent layer after its
    dropout and ``raw_output`` the same before dropout; with one argument both
    terms use it.
    """

    info = MethodInfo(
        name="activation_regularization", title="Activation regularization (AR and TAR)", family="recurrent",
        distribution="none", granularity="output of the last recurrent layer", scaling="not applicable",
        source="Merity, McCann, Socher, arXiv:1708.01009; Merity, Keskar, Socher, ICLR 2018, arXiv:1708.02182 "
               "(Sec. 4.6)",
        status="paper+code",
        notes="The papers write both terms with the Euclidean norm; the authors' code uses the mean of "
              "squares, on the dropped output for AR and on the output before dropout for TAR. The default "
              "follows the code; convention='paper' uses the norm, averaged over time steps and examples, "
              "which the papers leave open.",
    )

    def __init__(self, alpha: float = 2.0, beta: float = 1.0, convention: str = "code",
                 batch_first: bool = True) -> None:
        super().__init__()
        if convention not in ("code", "paper"):
            raise ValueError("convention must be 'code' or 'paper'")
        self.alpha, self.beta = float(alpha), float(beta)
        self.convention = convention
        self.batch_first = bool(batch_first)

    def forward(self, dropped_output: Tensor, raw_output: Optional[Tensor] = None) -> Tensor:
        raw = dropped_output if raw_output is None else raw_output
        return (activation_regularization(dropped_output, self.alpha, self.convention)
                + temporal_activation_regularization(raw, self.beta, self.convention, self.batch_first))

    def extra_repr(self) -> str:
        return f"alpha={self.alpha:g}, beta={self.beta:g}, convention={self.convention!r}"
