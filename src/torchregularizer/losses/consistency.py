"""Consistency regularization: the prediction should not change under noise.

All methods here compare two predictions of the same input: under two dropout
masks (fraternal dropout, the Pi-model), under a small or an adversarial input
perturbation (R3F, virtual adversarial training), against a slowly moving
target (temporal ensembling, mean teacher) or against the prediction of the
network without dropout (expectation-linear dropout).  Most were proposed for
semi-supervised learning, where the consistency term is the only signal on
unlabelled examples.

Conventions.  ``logits`` have the classes on the last axis.  Where a paper and
the authors' code disagree about a normalisation, the function follows the
paper and says so; where the paper leaves a choice open, the choice is an
argument.
"""
from __future__ import annotations

import copy
import math
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, resolve_drop_rate
from ..core.registry import register
from ..core.utils import frozen_running_stats

__all__ = ["softmax_mse", "gaussian_rampup", "kl_divergence", "entropy_loss", "vat_loss", "VATLoss",
           "MeanTeacher", "PiModel", "TemporalEnsemble", "expectation_linear_penalty", "ExpectationLinear",
           "fraternal_loss", "FraternalDropout", "r3f_noise", "r3f_penalty", "R3F", "MultiSampleDropout",
           "multi_sample_loss", "js_consistency", "cutoff_loss"]


# --------------------------------------------------------------------------------- helpers
def softmax_mse(logits: Tensor, target_logits: Tensor, *, average_classes: bool = True,
                detach_target: bool = True) -> Tensor:
    """Squared distance between two softmax outputs, averaged over the batch.

    ``average_classes=True`` also divides by the number of classes, the
    normalisation ``1 / (C |B|)`` of the Pi-model and of temporal ensembling;
    ``False`` keeps the squared Euclidean distance, as the consistency cost of
    the mean teacher is written.  ``detach_target`` treats the second argument
    as a constant.
    """
    target = F.softmax(target_logits, dim=-1)
    if detach_target:
        target = target.detach()
    return _squared_distance(F.softmax(logits, dim=-1), target, average_classes)


def _squared_distance(p: Tensor, q: Tensor, average_classes: bool) -> Tensor:
    distance = (p - q).pow(2)
    return distance.mean() if average_classes else distance.sum(dim=-1).mean()


def gaussian_rampup(step: float, length: float) -> float:
    """The ramp-up ``exp(-5 * (1 - x)^2)`` with ``x = step / length`` clipped to ``[0, 1]``.

    The weight of the consistency term (and the learning rate) follows this
    curve in Laine & Aila (2017) and in Tarvainen & Valpola (2017): about 0.007
    at the start and 1 from ``step = length`` on.
    """
    if length <= 0:
        return 1.0
    x = min(max(step / length, 0.0), 1.0)
    return math.exp(-5.0 * (1.0 - x) ** 2)


def kl_divergence(target_logits: Tensor, logits: Tensor, reduction: str = "batchmean") -> Tensor:
    """``KL(p_target || p)`` of two sets of logits over the last axis.

    ``reduction`` is ``"batchmean"`` (mean over everything but the class axis),
    ``"sum"`` or ``"none"``.
    """
    if reduction not in ("batchmean", "sum", "none"):
        raise ValueError("reduction must be 'batchmean', 'sum' or 'none'")
    log_p = F.log_softmax(target_logits, dim=-1)
    log_q = F.log_softmax(logits, dim=-1)
    kl = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
    if reduction == "none":
        return kl
    return kl.sum() if reduction == "sum" else kl.mean()


def entropy_loss(logits: Tensor) -> Tensor:
    """Mean entropy of the predictions, the conditional-entropy term of VAT with entropy minimisation.

    Adding it to the loss makes predictions confident; it is the opposite of the
    confidence penalty.
    """
    log_p = F.log_softmax(logits, dim=-1)
    return -(log_p.exp() * log_p).sum(dim=-1).mean()


def _unit(direction: Tensor) -> Tensor:
    norm = direction.flatten(1).norm(dim=1).clamp_min(torch.finfo(direction.dtype).tiny)
    return direction / norm.reshape((-1,) + (1,) * (direction.ndim - 1))


# ------------------------------------------------------------------------------------- VAT
def vat_loss(model: Callable[[Tensor], Tensor], x: Tensor, eps: float, *, xi: float = 1e-6, iterations: int = 1,
             logits: Optional[Tensor] = None, freeze_stats: bool = True) -> Tensor:
    """Virtual adversarial training: local distributional smoothness (Miyato et al., arXiv:1704.03976).

    Returns ``KL(p(.|x) || p(.|x + r))`` averaged over the batch, where ``r`` is
    the perturbation of Euclidean norm ``eps`` (per example) that changes the
    prediction most.  ``r`` is found by ``iterations`` steps of the power
    iteration with the finite difference ``xi`` (the paper's Eq. 12-15 and
    Algorithm 1) and is then treated as a constant, as is the clean prediction;
    the gradient flows through the perturbed prediction only.  No labels are
    needed, so the term can be computed on unlabelled examples; add it to the
    supervised loss with a weight (1 in the paper's experiments).

    Parameters
    ----------
    model:
        Maps the (continuous) input to logits.
    eps:
        Norm of the perturbation.  The paper selects it per data set on a
        validation set; it depends on the scale and the dimension of the input.
    xi, iterations:
        ``1e-6`` and 1 in all experiments of the paper.  In single precision a
        step of ``1e-6`` is at the resolution of inputs of unit scale, and the
        direction it finds is noisy: on small synthetic networks it reached
        40 to 85 per cent of the divergence reached by the
        direction computed in double precision, while ``xi = 1e-2`` reached all
        of it.  The default is the paper's value; raise it for an accurate
        direction in single precision.
    logits:
        The clean prediction ``model(x)`` if it has been computed already; it is
        detached here.
    freeze_stats:
        Keep the extra forward passes out of the running statistics of
        normalisation layers when ``model`` is a module.  The paper does not
        discuss this; it is a choice of this library.

    The cost is ``iterations + 1`` forward and backward passes on top of the
    clean one.
    """
    if eps < 0:
        raise ValueError("eps must not be negative")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    module = model if (freeze_stats and isinstance(model, nn.Module)) else None
    with frozen_running_stats(module):
        if logits is None:
            with torch.no_grad():
                logits = model(x)
        clean = logits.detach()
        direction = _unit(torch.randn_like(x))
        for _ in range(iterations):
            r = (xi * direction).requires_grad_(True)
            distance = kl_divergence(clean, model(x + r), reduction="sum")
            gradient, = torch.autograd.grad(distance, r)
            direction = _unit(gradient.detach())
        return kl_divergence(clean, model(x + eps * direction))


@register
class VATLoss(nn.Module):
    """:func:`vat_loss` as a module: ``VATLoss(eps=2.0)(model, x)``.

    With ``entropy=True`` the conditional entropy of the clean prediction is
    added (the paper's VAT with entropy minimisation, its Eq. 18); the clean
    logits must then carry a gradient, so pass ``logits=model(x)``.
    """

    info = MethodInfo(
        name="vat", title="Virtual adversarial training (VAT)", family="loss", distribution="none",
        granularity="output distribution under an input perturbation", scaling="not applicable",
        source="Miyato, Maeda, Koyama, Ishii, arXiv:1704.03976 (Eq. 5-8, 12-15, 18, Algorithm 1)",
        status="paper",
        notes="The perturbation is eps times the normalised direction, as in Eq. 14; the norm is the Euclidean "
              "norm of each example over all its input dimensions. The extra passes are kept out of the "
              "running statistics of normalisation layers by default, which the paper does not discuss. In "
              "single precision the paper's xi = 1e-6 gives a noisy direction (40 to 85 per cent of the "
              "divergence of the double-precision direction on small synthetic networks; "
              "xi = 1e-2 reached all of it); the default is still the paper's value.",
    )

    def __init__(self, eps: float, xi: float = 1e-6, iterations: int = 1, entropy: bool = False,
                 freeze_stats: bool = True) -> None:
        super().__init__()
        self.eps = float(eps)
        self.xi = float(xi)
        self.iterations = int(iterations)
        self.entropy = bool(entropy)
        self.freeze_stats = bool(freeze_stats)

    def forward(self, model: Callable[[Tensor], Tensor], x: Tensor, logits: Optional[Tensor] = None) -> Tensor:
        loss = vat_loss(model, x, self.eps, xi=self.xi, iterations=self.iterations, logits=logits,
                        freeze_stats=self.freeze_stats)
        if self.entropy:
            if logits is None:
                raise ValueError("entropy=True needs the clean logits with their gradient: pass logits=model(x)")
            loss = loss + entropy_loss(logits)
        return loss

    def extra_repr(self) -> str:
        return f"eps={self.eps:g}, xi={self.xi:g}, iterations={self.iterations}, entropy={self.entropy}"


# ---------------------------------------------------------------------------- mean teacher
@register
class MeanTeacher(nn.Module):
    """Mean teacher: consistency with an exponential moving average of the weights (Tarvainen & Valpola, 2017).

    ``MeanTeacher(student)`` makes the teacher, a copy of the student that is
    never trained by gradients::

        mean_teacher = MeanTeacher(student, decay=0.999)
        ...
        logits = student(x_view_1)
        target = mean_teacher(x_view_2)                       # teacher prediction, no gradient
        loss = F.cross_entropy(logits[labelled], y) + w * mean_teacher.consistency(logits, target)
        loss.backward(); optimizer.step()
        mean_teacher.update()                                 # after every optimizer step

    The teacher is in the mode it was copied in; in training mode it has its
    own dropout noise, as in the paper.  The paper evaluates the teacher.

    Parameters
    ----------
    decay:
        The moving-average coefficient ``alpha``: 0.999 for the paper's
        convolutional network on CIFAR-10, 0.99 during the ramp-up and 0.999
        afterwards on SVHN, 0.97 to 0.99 for its ResNet, 0.9997 on ImageNet.
        Change the attribute during training to follow such a schedule.
    warmup:
        Cap the coefficient at ``1 - 1 / step`` in the first steps, so that the
        teacher starts as a plain average of the student's weights.  The paper
        does not describe this.
    buffers:
        What happens to buffers such as the running statistics of batch
        normalisation at every update: ``"copy"`` (from the student, the
        default), ``"ema"`` (averaged like the weights) or ``"keep"`` (left to
        the teacher's own forward passes).  The paper does not discuss it.
    average_classes:
        Normalisation of :meth:`consistency`, see :func:`softmax_mse`.
    """

    info = MethodInfo(
        name="mean_teacher", title="Mean Teacher", family="loss", distribution="none",
        granularity="output distribution against a weight-averaged model", scaling="not applicable",
        source="Tarvainen and Valpola, NIPS 2017, arXiv:1703.01780 (Sec. 2)",
        status="paper",
        notes="The consistency cost is the squared distance between the softmax outputs of student and "
              "teacher, as the paper uses for its convolutional network. The weight of the cost and its "
              "ramp-up (gaussian_rampup) are left to the caller: the paper ramps it up over the first 40000 "
              "steps in one place and 80 epochs in another and does not give the maximum for that network.",
    )

    def __init__(self, student: nn.Module, decay: float = 0.999, *, warmup: bool = False, buffers: str = "copy",
                 average_classes: bool = False) -> None:
        super().__init__()
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must lie in [0, 1]")
        if buffers not in ("copy", "ema", "keep"):
            raise ValueError("buffers must be 'copy', 'ema' or 'keep'")
        self.teacher = copy.deepcopy(student)
        for param in self.teacher.parameters():
            param.requires_grad_(False)
        self._student = [student]                    # in a list: the student is not a sub-module of the teacher
        self.decay = float(decay)
        self.warmup = bool(warmup)
        self.buffers = buffers
        self.average_classes = bool(average_classes)
        self.steps = 0

    @property
    def student(self) -> nn.Module:
        return self._student[0]

    @torch.no_grad()
    def update(self, decay: Optional[float] = None) -> float:
        """One moving-average step, ``teacher = a * teacher + (1 - a) * student``; returns the ``a`` used."""
        self.steps += 1
        alpha = self.decay if decay is None else float(decay)
        if self.warmup:
            alpha = min(alpha, 1.0 - 1.0 / self.steps)
        for target, source in zip(self.teacher.parameters(), self.student.parameters()):
            target.mul_(alpha).add_(source.detach(), alpha=1.0 - alpha)
        if self.buffers != "keep":
            for target, source in zip(self.teacher.buffers(), self.student.buffers()):
                if self.buffers == "ema" and target.is_floating_point():
                    target.mul_(alpha).add_(source, alpha=1.0 - alpha)
                else:
                    target.copy_(source)
        return alpha

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        """The prediction of the teacher, without a gradient."""
        return self.teacher(*args, **kwargs)

    def consistency(self, student_logits: Tensor, teacher_logits: Tensor) -> Tensor:
        return softmax_mse(student_logits, teacher_logits, average_classes=self.average_classes)

    def extra_repr(self) -> str:
        return f"decay={self.decay:g}, warmup={self.warmup}, buffers={self.buffers!r}"


# ---------------------------------------------------------- Pi-model and temporal ensembling
@register
class PiModel(nn.Module):
    """The Pi-model: two noisy evaluations of every input should agree (Laine & Aila, ICLR 2017).

    ``forward(logits1, logits2)`` returns the unsupervised term
    ``(1 / (C |B|)) * sum_i |z_i - z~_i|^2`` between the softmax outputs of two
    passes with different dropout masks and augmentations.  The full loss of
    the paper's Algorithm 1 is the cross-entropy on the labelled examples plus
    ``w(t)`` times this term, with ``w(t) = w_max * (M / N) * gaussian_rampup(t, 80 epochs)``
    for ``M`` labelled among ``N`` training examples (``w_max = 100`` in most of
    the paper's runs); :meth:`weight` computes it.
    """

    info = MethodInfo(
        name="pi_model", title="Pi-model", family="loss", distribution="none",
        granularity="output distribution under two noise draws", scaling="not applicable",
        source="Laine and Aila, ICLR 2017, arXiv:1610.02242 (Algorithm 1)",
        status="paper",
        notes="The paper does not say whether one of the two outputs is treated as a constant; here the "
              "gradient flows through both unless detach_target=True.",
    )

    def __init__(self, w_max: float = 100.0, rampup: float = 80.0, detach_target: bool = False) -> None:
        super().__init__()
        self.w_max = float(w_max)
        self.rampup = float(rampup)
        self.detach_target = bool(detach_target)

    def weight(self, step: float, labelled_fraction: float = 1.0) -> float:
        """``w(t)``; ``step`` and the ramp-up length are in the same unit (epochs in the paper)."""
        return self.w_max * labelled_fraction * gaussian_rampup(step, self.rampup)

    def forward(self, logits1: Tensor, logits2: Tensor) -> Tensor:
        return softmax_mse(logits1, logits2, average_classes=True, detach_target=self.detach_target)

    def extra_repr(self) -> str:
        return f"w_max={self.w_max:g}, rampup={self.rampup:g}"


@register
class TemporalEnsemble(nn.Module):
    """Temporal ensembling: consistency with an average of the predictions of earlier epochs.

    The module stores one row of class probabilities per training example
    (Laine & Aila, ICLR 2017, Algorithm 2)::

        ensemble = TemporalEnsemble(num_examples=len(dataset), num_classes=10)
        for epoch in range(epochs):
            for x, y, index in loader:                      # index: position of each example in the data set
                logits = model(x)
                loss = supervised(logits, y) + w(epoch) * ensemble.loss(logits, index)
                ...
                ensemble.record(index, logits)
            ensemble.end_epoch()

    After every epoch the stored average becomes ``Z = alpha * Z + (1 - alpha) * z``
    and the targets of the next epoch are ``Z / (1 - alpha^t)``.  In the first
    epoch the targets are zero and the weight ``w`` should be zero as well.
    The paper uses ``alpha = 0.6``.
    """

    info = MethodInfo(
        name="temporal_ensemble", title="Temporal Ensembling", family="loss", distribution="none",
        granularity="output distribution against its running average", scaling="not applicable",
        source="Laine and Aila, ICLR 2017, arXiv:1610.02242 (Algorithm 2)",
        status="paper",
        notes="The start-up correction divides the row of every example by 1 - alpha^n with n the number of "
              "epochs in which that example was recorded, which is the paper's 1 - alpha^t when every example "
              "is seen in every epoch.",
    )

    def __init__(self, num_examples: int, num_classes: int, alpha: float = 0.6) -> None:
        super().__init__()
        if not 0.0 <= alpha < 1.0:
            raise ValueError("alpha must lie in [0, 1)")
        self.alpha = float(alpha)
        self.register_buffer("ensemble", torch.zeros(num_examples, num_classes))
        self.register_buffer("current", torch.zeros(num_examples, num_classes))
        self.register_buffer("seen", torch.zeros(num_examples, dtype=torch.bool))
        self.register_buffer("updates", torch.zeros(num_examples, dtype=torch.long))

    def targets(self, indices: Tensor) -> Tensor:
        """The ensemble targets of the given examples (zero rows for examples never recorded)."""
        count = self.updates[indices].to(self.ensemble.dtype).unsqueeze(-1)
        correction = 1.0 - self.alpha ** count
        return torch.where(count > 0, self.ensemble[indices] / correction.clamp_min(1e-12),
                           torch.zeros_like(self.ensemble[indices]))

    @torch.no_grad()
    def record(self, indices: Tensor, logits: Tensor) -> None:
        """Store the predictions of this epoch for the given examples."""
        self.current[indices] = F.softmax(logits.detach(), dim=-1).to(self.current.dtype)
        self.seen[indices] = True

    @torch.no_grad()
    def end_epoch(self) -> None:
        seen = self.seen
        self.ensemble[seen] = self.alpha * self.ensemble[seen] + (1.0 - self.alpha) * self.current[seen]
        self.updates[seen] += 1
        self.seen.zero_()

    def loss(self, logits: Tensor, indices: Tensor) -> Tensor:
        """``(1 / (C |B|)) * sum_i |z_i - target_i|^2`` for the softmax outputs ``z`` of ``logits``."""
        return _squared_distance(F.softmax(logits, dim=-1), self.targets(indices).to(logits.dtype), True)

    def extra_repr(self) -> str:
        return f"examples={self.ensemble.shape[0]}, classes={self.ensemble.shape[1]}, alpha={self.alpha:g}"


# ------------------------------------------------------------ expectation-linear dropout
def expectation_linear_penalty(stochastic: Tensor, deterministic: Tensor, *, detach_deterministic: bool = True
                               ) -> Tensor:
    """Squared distance between the output with dropout and the output without, averaged over the batch.

    This is the practical form (Eq. 17) of the regularizer of Ma et al. (ICLR
    2017), which penalises the gap between the dropout network that is trained
    and the deterministic network that is used at inference.
    """
    if detach_deterministic:
        deterministic = deterministic.detach()
    return (stochastic - deterministic).flatten(1).pow(2).sum(dim=1).mean()


@register
class ExpectationLinear(nn.Module):
    """Expectation-linear dropout: ``penalty, output = ExpectationLinear()(model, x)``.

    Runs the model once as it is (in training mode, with dropout) and once in
    evaluation mode, and returns :func:`expectation_linear_penalty` together
    with the output of the stochastic pass, which is the one to feed to the task
    loss.  Add ``lam`` times the penalty to the loss; the paper finds the best
    ``lam`` between 0.5 and 3 depending on the data set and the model.
    """

    info = MethodInfo(
        name="expectation_linear", title="Expectation-linear dropout", family="loss", distribution="none",
        granularity="network output with and without dropout", scaling="not applicable",
        source="Ma, Gao, Hu, Yu, Deng, Hovy, ICLR 2017, arXiv:1609.08017 (Eq. 15-17)",
        status="paper",
        notes="The paper does not say whether the distance is taken between logits or probabilities; it is "
              "taken between whatever the model returns. The deterministic pass runs in evaluation mode and is "
              "treated as a constant by default; that only the dropout network is trained is how the R-Drop "
              "paper describes this method.",
    )

    def __init__(self, detach_deterministic: bool = True) -> None:
        super().__init__()
        self.detach_deterministic = bool(detach_deterministic)

    def forward(self, model: nn.Module, x: Tensor, stochastic: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        if stochastic is None:
            stochastic = model(x)
        was_training = model.training
        model.eval()
        try:
            if self.detach_deterministic:
                with torch.no_grad():
                    deterministic = model(x)
            else:
                deterministic = model(x)
        finally:
            model.train(was_training)
        penalty = expectation_linear_penalty(stochastic, deterministic,
                                             detach_deterministic=self.detach_deterministic)
        return penalty, stochastic


# ----------------------------------------------------------------------- fraternal dropout
def fraternal_loss(logits1: Tensor, logits2: Tensor, targets: Tensor, kappa: float = 0.1, *,
                   return_parts: bool = False):
    """Fraternal dropout: mean task loss of two dropout passes plus the distance of their logits.

    ``loss = (CE1 + CE2) / 2 + kappa * mean((logits1 - logits2)^2)`` (Zolna et
    al., ICLR 2018, Eq. 1-2).  The penalty is on the predictions before the
    softmax and is divided by their dimension and by the sequence length, which
    is the mean over all entries.  The paper uses ``kappa = 0.1`` for language
    modelling and 0.005 to 0.15 elsewhere.

    ``logits`` have the classes on the last axis; ``targets`` hold class
    indices.
    """
    classes = logits1.shape[-1]
    flat_y = targets.reshape(-1)
    task = 0.5 * (F.cross_entropy(logits1.reshape(-1, classes), flat_y)
                  + F.cross_entropy(logits2.reshape(-1, classes), flat_y))
    penalty = (logits1 - logits2).pow(2).mean()
    total = task + kappa * penalty
    return (total, task, penalty) if return_parts else total


@register
class FraternalDropout(nn.Module):
    """:func:`fraternal_loss` as a module."""

    info = MethodInfo(
        name="fraternal_dropout", title="Fraternal Dropout", family="loss", distribution="none",
        granularity="logits under two dropout masks", scaling="not applicable",
        source="Zolna, Arpit, Suhubdy, Bengio, ICLR 2018, arXiv:1711.00066 (Eq. 1-2)",
        status="paper",
        notes="One pair of masks estimates the expectation over masks, and both passes are trained.",
    )

    def __init__(self, kappa: float = 0.1) -> None:
        super().__init__()
        self.kappa = float(kappa)

    def forward(self, logits1: Tensor, logits2: Tensor, targets: Tensor) -> Tensor:
        return fraternal_loss(logits1, logits2, targets, self.kappa)

    def extra_repr(self) -> str:
        return f"kappa={self.kappa:g}"


# ------------------------------------------------------------------------------------- R3F
def r3f_noise(embeddings: Tensor, eps: float = 1e-5, noise: str = "uniform", detach: bool = True) -> Tensor:
    """The input of the noisy pass of R3F: ``embeddings + z``.

    ``z ~ U(-eps, eps)`` (``noise="uniform"``) or ``z ~ N(0, eps^2 I)``
    (``"normal"``), the two laws of the paper's Eq. 4; ``eps = 1e-5`` in all its
    experiments.  ``detach`` cuts the gradient to the embeddings in the noisy
    pass, as the authors' code does.
    """
    if noise not in ("uniform", "normal"):
        raise ValueError("noise must be 'uniform' or 'normal'")
    base = embeddings.detach() if detach else embeddings
    if noise == "uniform":
        z = torch.empty_like(base).uniform_(-eps, eps)
    else:
        z = torch.randn_like(base) * eps
    return base + z


def r3f_penalty(clean_logits: Tensor, noisy_logits: Tensor) -> Tensor:
    """``KL(p || q) + KL(q || p)`` of the clean and the noisy prediction, averaged over the batch (Eq. 3)."""
    return kl_divergence(clean_logits, noisy_logits) + kl_divergence(noisy_logits, clean_logits)


@register
class R3F(nn.Module):
    """R3F: keep the prediction stable under small noise on the input embeddings (Aghajanyan et al., ICLR 2021).

    ``penalty = R3F()(head, embeddings, clean_logits)`` where ``head`` maps
    embeddings to logits.  The full loss is ``task + lam * penalty``; the paper
    searches ``lam`` per task (0.1 to 5 on GLUE) and gives no default.

    R4F additionally constrains the classification head to be 1-Lipschitz by
    spectral normalisation; wrap its linear layers with
    ``torch.nn.utils.parametrizations.spectral_norm`` for that.
    """

    info = MethodInfo(
        name="r3f", title="R3F", family="loss", distribution="uniform or gaussian input noise",
        granularity="output distribution under input noise", scaling="not applicable",
        source="Aghajanyan, Shrivastava, Gupta, Goyal, Zettlemoyer, Gupta, ICLR 2021, arXiv:2008.03156 (Eq. 3-4)",
        status="paper+code",
        notes="The paper writes f(x + z) without saying where the noise enters; following the authors' code "
              "it is added to the token embeddings, which are detached in the noisy pass. The divergence is "
              "averaged over the batch.",
    )

    def __init__(self, eps: float = 1e-5, noise: str = "uniform", detach: bool = True) -> None:
        super().__init__()
        if noise not in ("uniform", "normal"):
            raise ValueError("noise must be 'uniform' or 'normal'")
        self.eps = float(eps)
        self.noise = noise
        self.detach = bool(detach)

    def forward(self, head: Callable[[Tensor], Tensor], embeddings: Tensor, clean_logits: Optional[Tensor] = None
                ) -> Tensor:
        if clean_logits is None:
            clean_logits = head(embeddings)
        noisy = head(r3f_noise(embeddings, self.eps, self.noise, self.detach))
        return r3f_penalty(clean_logits, noisy)

    def extra_repr(self) -> str:
        return f"eps={self.eps:g}, noise={self.noise!r}"


# -------------------------------------------------------------------- multi-sample dropout
def multi_sample_loss(sample_logits: Tensor, targets: Tensor,
                      criterion: Callable[[Tensor, Tensor], Tensor] = F.cross_entropy) -> Tensor:
    """Mean of the losses of the dropout samples; ``sample_logits`` is ``samples x batch x ...``."""
    losses = [criterion(logits, targets) for logits in sample_logits]
    return torch.stack(losses).mean()


@register
class MultiSampleDropout(nn.Module):
    """Multi-sample dropout: several dropout masks on the features of one forward pass (Inoue, 2019).

    The expensive part of the network runs once; the dropout layer and the
    ``head`` after it run ``samples`` times with different masks and shared
    weights, and the loss is the mean of the losses of the samples::

        msd = MultiSampleDropout(nn.Linear(512, 10), p=0.3, samples=8)
        logits, sample_logits = msd(features, return_samples=True)
        loss = multi_sample_loss(sample_logits, y)

    ``forward`` returns the mean of the logits of the samples in training mode
    and a single pass without dropout in evaluation mode.  The paper uses 8
    samples.
    """

    info = MethodInfo(
        name="multi_sample_dropout", title="Multi-Sample Dropout", family="loss", distribution="bernoulli",
        granularity="unit, several masks per example",
        scaling="inverted dropout in every sample; one pass without dropout at inference",
        source="Inoue, arXiv:1905.09788 (Sec. II)",
        status="paper",
    )

    def __init__(self, head: nn.Module, p: Optional[float] = None, samples: int = 8, *,
                 keep: Optional[float] = None) -> None:
        super().__init__()
        if samples < 1:
            raise ValueError("samples must be at least 1")
        self.head = head
        self.p = resolve_drop_rate(p, keep, default=0.5)
        self.samples = int(samples)

    def forward(self, features: Tensor, return_samples: bool = False):
        if not self.training:
            out = self.head(features)
            return (out, out.unsqueeze(0)) if return_samples else out
        stacked = torch.stack([self.head(F.dropout(features, self.p, True)) for _ in range(self.samples)])
        mean = stacked.mean(dim=0)
        return (mean, stacked) if return_samples else mean

    def extra_repr(self) -> str:
        return f"p={self.p:g}, samples={self.samples}"


# ----------------------------------------------------------------------- cutoff objective
def js_consistency(logits: Sequence[Tensor]) -> Tensor:
    """``(1 / n) * sum_i KL(p_i || p_avg)`` of several predictions of the same inputs.

    The consistency term of Cutoff (Shen et al., 2020, Eq. 3), a
    Jensen-Shannon-style divergence of the predictions on the original input and
    on its cutoff views, averaged over the batch.
    """
    log_probs = [F.log_softmax(item, dim=-1) for item in logits]
    average = torch.stack([lp.exp() for lp in log_probs]).mean(dim=0)
    log_average = average.clamp_min(torch.finfo(average.dtype).tiny).log()
    terms = [(lp.exp() * (lp - log_average)).sum(dim=-1).mean() for lp in log_probs]
    return torch.stack(terms).mean()


def cutoff_loss(logits: Tensor, view_logits: Sequence[Tensor], targets: Tensor, alpha: float = 1.0,
                beta: float = 1.0) -> Tensor:
    """The training objective of Cutoff (Shen et al., 2020, Eq. 2).

    ``CE(original) + alpha * sum_i CE(view_i) + beta * js_consistency([original, views...])``
    where the views are predictions on inputs with part of the embeddings
    removed (see :class:`torchregularizer.data.Cutoff`).  The paper chooses ``alpha``
    and ``beta`` from ``{0.1, 0.3, 1, 3}``.
    """
    views: List[Tensor] = list(view_logits)
    loss = F.cross_entropy(logits, targets)
    for view in views:
        loss = loss + alpha * F.cross_entropy(view, targets)
    return loss + beta * js_consistency([logits] + views)
