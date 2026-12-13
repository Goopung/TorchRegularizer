"""Data-level regularization on batches of tensors: Cutout, Hide-and-Seek, mixup, CutMix, Manifold Mixup,
and Cutoff for token embeddings (:mod:`.text`).

torchvision provides the image-pipeline versions of most data augmentations
(``transforms.v2.MixUp`` and ``CutMix``, ``RandomErasing``, ``AugMix``,
``RandAugment``, ``AutoAugment``); the catalog lists those as *native* and this
library does not duplicate them.  What is here acts on a batch inside the
training step, on inputs or on hidden activations, which is what methods such as
Manifold Mixup need and what works for data that are not images.

Mixing methods return ``(mixed, index, lam)``: example ``i`` was mixed with
example ``index[i]`` and ``lam`` is the weight of the original.  Use
:func:`mixed_loss` or :func:`mixed_targets` to mix the labels the same way.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, check_probability
from ..core.registry import register

__all__ = ["cutout", "Cutout", "hide_and_seek", "HideAndSeek", "mixup", "Mixup", "cutmix", "CutMix",
           "mixed_targets", "mixed_loss", "ManifoldMixup", "sample_lambda",
           "token_cutoff", "feature_cutoff", "span_cutoff", "Cutoff"]

Mixed = Tuple[Tensor, Tensor, float]


def _images(x: Tensor) -> Tuple[Tensor, bool]:
    if x.ndim == 3:
        return x.unsqueeze(0), False
    if x.ndim == 4:
        return x, True
    raise ValueError("expected an image C x H x W or a batch N x C x H x W")


# ---------------------------------------------------------------------------------- Cutout
def cutout(x: Tensor, size: int, training: bool = True, *, fill: float = 0.0, p: float = 1.0,
           inside: bool = False) -> Tensor:
    """Mask a square of side ``size`` at a random place of every image (Cutout; DeVries & Taylor, 2017).

    The centre of the square is a pixel of the image drawn uniformly, so part of
    the square may lie outside the image, which the paper calls critical for
    good performance: some images keep most of their content.  ``inside=True``
    is the alternative the paper also describes, a square that always lies
    within the image, used with ``p = 0.5``.

    ``fill`` is the value written into the square.  The paper fills with zero on
    data normalised about zero, so apply the function after the normalisation.
    The paper uses ``size`` 16 for CIFAR-10, 8 for CIFAR-100 and 20 for SVHN.
    Nothing is rescaled, and nothing happens when ``training`` is false.
    """
    check_probability(p, "p")
    if size < 0:
        raise ValueError("size must not be negative")
    images, batched = _images(x)
    if not training or size == 0 or p == 0.0:
        return x
    n, _, height, width = images.shape
    device = x.device
    if inside:
        top = torch.randint(0, max(height - size, 0) + 1, (n,), device=device)
        left = torch.randint(0, max(width - size, 0) + 1, (n,), device=device)
    else:
        top = torch.randint(0, height, (n,), device=device) - size // 2
        left = torch.randint(0, width, (n,), device=device) - size // 2
    rows = torch.arange(height, device=device).view(1, height, 1)
    cols = torch.arange(width, device=device).view(1, 1, width)
    top, left = top.view(n, 1, 1), left.view(n, 1, 1)
    hole = (rows >= top) & (rows < top + size) & (cols >= left) & (cols < left + size)
    if p < 1.0:
        hole = hole & (torch.rand(n, 1, 1, device=device) < p)
    out = images.masked_fill(hole.unsqueeze(1), fill)
    return out if batched else out.squeeze(0)


@register
class Cutout(Regularizer):
    """:func:`cutout` as a module; the identity in evaluation mode."""

    info = MethodInfo(
        name="cutout", title="Cutout", family="data", distribution="one square per image, uniform centre",
        granularity="square of input pixels", scaling="none",
        source="DeVries and Taylor, arXiv:1708.04552 (Sec. 3.2)",
        status="paper",
        notes="The square has side `size` for odd and even sizes alike and is centred on a uniformly drawn "
              "pixel; the paper says only that the centre is a pixel coordinate within the image. "
              "torchvision.transforms.RandomErasing is a related transform with random size and aspect ratio.",
    )
    scaling = "none"

    def __init__(self, size: int = 16, *, fill: float = 0.0, p: float = 1.0, inside: bool = False) -> None:
        super().__init__()
        if size < 0:
            raise ValueError("size must not be negative")
        self.size = int(size)
        self.fill = float(fill)
        self.p = check_probability(p, "p")
        self.inside = bool(inside)

    def forward(self, x: Tensor) -> Tensor:
        return cutout(x, self.size, self.training, fill=self.fill, p=self.p, inside=self.inside)

    def extra_repr(self) -> str:
        return f"size={self.size}, fill={self.fill:g}, p={self.p:g}, inside={self.inside}"


# --------------------------------------------------------------------------- Hide-and-Seek
def hide_and_seek(x: Tensor, patch_size: int, p: float = 0.5, training: bool = True, *,
                  fill: Union[float, Tensor] = 0.0) -> Tensor:
    """Hide the patches of a grid independently (Hide-and-Seek; Singh & Lee, ICCV 2017).

    The image is divided into patches of ``patch_size`` pixels and every patch
    is hidden with probability ``p``.  Hidden pixels are set to ``fill``; the
    paper fills with the mean of the data set, so that the expected input
    matches what the network sees at test time, which is zero for
    mean-normalised inputs.  ``fill`` may be a tensor with one value per
    channel.  The paper uses ``p = 0.5`` and patch sizes of 16 to 56 pixels on
    224-pixel images.  The full image is used when ``training`` is false.
    """
    check_probability(p, "p")
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    images, batched = _images(x)
    if not training or p == 0.0:
        return x
    n, channels, height, width = images.shape
    grid_h, grid_w = -(-height // patch_size), -(-width // patch_size)
    hidden = torch.rand(n, 1, grid_h, grid_w, device=x.device) < p
    hidden = hidden.repeat_interleave(patch_size, dim=2).repeat_interleave(patch_size, dim=3)
    hidden = hidden[:, :, :height, :width]
    if isinstance(fill, Tensor):
        value = fill.to(dtype=x.dtype, device=x.device).reshape(1, channels, 1, 1).expand_as(images)
        out = torch.where(hidden, value, images)
    else:
        out = images.masked_fill(hidden, float(fill))
    return out if batched else out.squeeze(0)


@register
class HideAndSeek(Regularizer):
    """:func:`hide_and_seek` as a module; the identity in evaluation mode."""

    info = MethodInfo(
        name="hide_and_seek", title="Hide-and-Seek", family="data", distribution="bernoulli",
        granularity="patch of a grid over the input", scaling="none; hidden pixels take the mean of the data",
        source="Singh and Lee, ICCV 2017, arXiv:1704.04232",
        status="paper",
        notes="The variant of the paper that draws the patch size per image from several sizes is not "
              "implemented; call the function with different sizes for that.",
    )
    scaling = "none"

    def __init__(self, patch_size: int = 16, p: float = 0.5, *, fill: float = 0.0) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.patch_size = int(patch_size)
        self.p = check_probability(p, "p")
        self.fill = float(fill)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        return hide_and_seek(x, self.patch_size, self.p, self.training, fill=self.fill)

    def extra_repr(self) -> str:
        return f"patch_size={self.patch_size}, p={self.p:g}, fill={self.fill:g}"


# ----------------------------------------------------------------------------------- mixing
def sample_lambda(alpha: float) -> float:
    """One draw of the mixing weight ``lam ~ Beta(alpha, alpha)``; 1 for ``alpha <= 0`` (no mixing)."""
    if alpha <= 0.0:
        return 1.0
    return float(torch.distributions.Beta(float(alpha), float(alpha)).sample())


def mixup(x: Tensor, alpha: float = 1.0, *, index: Optional[Tensor] = None, lam: Optional[float] = None) -> Mixed:
    """mixup of a batch with a shuffled copy of itself (Zhang et al., arXiv:1710.09412).

    ``mixed = lam * x + (1 - lam) * x[index]`` with one ``lam ~ Beta(alpha, alpha)``
    for the whole batch and ``index`` a random permutation, as in the paper's
    implementation.  The paper uses ``alpha = 1`` on CIFAR and 0.2 to 0.4 on
    ImageNet.  ``x`` may be any tensor with the batch on the first axis, inputs
    or hidden activations.
    """
    if lam is None:
        lam = sample_lambda(alpha)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must lie in [0, 1]")
    if index is None:
        index = torch.randperm(x.shape[0], device=x.device)
    return lam * x + (1.0 - lam) * x[index], index, float(lam)


def cutmix(x: Tensor, alpha: float = 1.0, *, index: Optional[Tensor] = None, lam: Optional[float] = None) -> Mixed:
    """CutMix of a batch ``N x C x H x W`` with a shuffled copy of itself (Yun et al., ICCV 2019).

    A box of the partner replaces the same region of every example.  With
    ``lam ~ Beta(alpha, alpha)`` the box has width ``W * sqrt(1 - lam)`` and
    height ``H * sqrt(1 - lam)`` around a centre drawn uniformly over the image
    (the paper's Eq. 2); it is clipped at the border and its corners are
    rounded, and the returned ``lam`` is recomputed from the area that was
    really replaced, ``1 - box area / (W * H)``, which is the weight to use for
    the labels.  The paper uses ``alpha = 1``.
    """
    if x.ndim != 4:
        raise ValueError("expected a batch N x C x H x W")
    if lam is None:
        lam = sample_lambda(alpha)
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must lie in [0, 1]")
    if index is None:
        index = torch.randperm(x.shape[0], device=x.device)
    height, width = x.shape[2], x.shape[3]
    cut = (1.0 - lam) ** 0.5
    box_w, box_h = width * cut, height * cut
    centre_x = float(torch.rand(())) * width
    centre_y = float(torch.rand(())) * height

    def corner(value: float, limit: int) -> int:
        return int(min(max(value, 0.0), float(limit)) + 0.5)

    x1, x2 = corner(centre_x - box_w / 2, width), corner(centre_x + box_w / 2, width)
    y1, y2 = corner(centre_y - box_h / 2, height), corner(centre_y + box_h / 2, height)
    mixed = x.clone()
    mixed[:, :, y1:y2, x1:x2] = x[index][:, :, y1:y2, x1:x2]
    return mixed, index, 1.0 - (x2 - x1) * (y2 - y1) / float(width * height)


def mixed_targets(targets: Tensor, index: Tensor, lam: float, num_classes: Optional[int] = None) -> Tensor:
    """Labels mixed like the inputs: ``lam * y + (1 - lam) * y[index]``.

    Class indices are turned into one-hot vectors first (``num_classes`` is
    needed then); soft labels are mixed as they are.
    """
    if not targets.is_floating_point():
        if num_classes is None:
            raise ValueError("num_classes is needed to mix class indices")
        targets = F.one_hot(targets, num_classes).to(torch.get_default_dtype())
    return lam * targets + (1.0 - lam) * targets[index]


def mixed_loss(criterion: Callable[[Tensor, Tensor], Tensor], outputs: Tensor, targets: Tensor, index: Tensor,
               lam: float) -> Tensor:
    """``lam * criterion(outputs, y) + (1 - lam) * criterion(outputs, y[index])``.

    For a loss that is linear in the target distribution, such as the
    cross-entropy, this equals the loss against the mixed labels.
    """
    return lam * criterion(outputs, targets) + (1.0 - lam) * criterion(outputs, targets[index])


class _Mixer(nn.Module):
    """Shared behaviour of the mixing modules: no mixing in evaluation mode."""

    def __init__(self, alpha: float) -> None:
        super().__init__()
        if alpha < 0:
            raise ValueError("alpha must not be negative")
        self.alpha = float(alpha)

    def _identity(self, x: Tensor) -> Mixed:
        return x, torch.arange(x.shape[0], device=x.device), 1.0

    def extra_repr(self) -> str:
        return f"alpha={self.alpha:g}"


@register
class Mixup(_Mixer):
    """:func:`mixup` as a module: ``mixed, index, lam = mix(x)``; no mixing in evaluation mode."""

    info = MethodInfo(
        name="mixup", title="mixup", family="data", distribution="lam ~ Beta(alpha, alpha), one per batch",
        granularity="pair of examples", scaling="not applicable",
        source="Zhang, Cisse, Dauphin, Lopez-Paz, arXiv:1710.09412",
        status="paper",
        notes="For image pipelines torchvision.transforms.v2.MixUp does the same on (image, label) batches; "
              "this version works on any tensor, including hidden activations.",
    )

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__(alpha)

    def forward(self, x: Tensor) -> Mixed:
        return mixup(x, self.alpha) if self.training else self._identity(x)


@register
class CutMix(_Mixer):
    """:func:`cutmix` as a module: ``mixed, index, lam = mix(x)``; no mixing in evaluation mode."""

    info = MethodInfo(
        name="cutmix", title="CutMix", family="data", distribution="lam ~ Beta(alpha, alpha), one box per batch",
        granularity="box of a pair of examples", scaling="not applicable",
        source="Yun, Han, Oh, Chun, Choe, Yoo, ICCV 2019, arXiv:1905.04899 (Eq. 1-2)",
        status="paper",
        notes="The box centre is drawn from a continuous uniform law as in Eq. 2, and the corners are clipped "
              "and then rounded to pixels. For image pipelines torchvision.transforms.v2.CutMix is the usual "
              "choice.",
    )

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__(alpha)

    def forward(self, x: Tensor) -> Mixed:
        return cutmix(x, self.alpha) if self.training else self._identity(x)


# ---------------------------------------------------------------------------- Manifold Mixup
@register
class ManifoldMixup(nn.Module):
    """Mix hidden activations at a randomly chosen layer (Manifold Mixup; Verma et al., ICML 2019).

    For every mini-batch one layer ``k`` is drawn uniformly from the eligible
    set, one ``lam ~ Beta(alpha, alpha)`` is drawn, the forward pass runs up to
    ``k``, the activations are mixed with those of a shuffled copy of the batch,
    and the pass continues from there; the gradient flows through all layers.
    Train with the labels mixed the same way::

        mixer = ManifoldMixup(model, ["layer1", "layer2"], alpha=2.0)
        logits, index, lam = mixer(x)
        loss = mixer.loss(F.cross_entropy, logits, y, index, lam)

    Parameters
    ----------
    model:
        The network.
    layers:
        The eligible layers, as modules of ``model`` or as their names.  The
        output of the chosen layer is mixed, so it must be a tensor with the
        batch on the first axis.
    alpha:
        Parameter of the Beta law.  The paper uses 2.0 on CIFAR and SVHN and
        0.2 on Tiny ImageNet.
    include_input:
        Whether the input belongs to the eligible set (``k = 0``, plain mixup),
        as it does in the paper's experiments: input and the first one or two
        residual stages.

    In evaluation mode the wrapper calls the model without mixing and returns
    the identity permutation and ``lam = 1``.
    """

    info = MethodInfo(
        name="manifold_mixup", title="Manifold Mixup", family="data",
        distribution="lam ~ Beta(alpha, alpha) and one layer, drawn per batch",
        granularity="pair of examples, at a hidden layer", scaling="not applicable",
        source="Verma, Lamb, Beckham, Najafi, Mitliagkas, Courville, Lopez-Paz, Bengio, ICML 2019, "
               "arXiv:1806.05236 (Sec. 2, Eq. 1)",
        status="paper",
        notes="The layer is mixed through a forward hook, so the model needs no changes. The paper does not "
              "describe the test-time behaviour; mixing is switched off in evaluation mode here.",
    )

    def __init__(self, model: nn.Module, layers: Sequence[Union[str, nn.Module]] = (), alpha: float = 2.0,
                 include_input: bool = True) -> None:
        super().__init__()
        if alpha < 0:
            raise ValueError("alpha must not be negative")
        self.model = model
        resolved: List[nn.Module] = []
        for layer in layers:
            resolved.append(model.get_submodule(layer) if isinstance(layer, str) else layer)
        if not resolved and not include_input:
            raise ValueError("nothing to mix: give layers or set include_input=True")
        self._layers = resolved                     # a plain list: the modules already belong to the model
        self.alpha = float(alpha)
        self.include_input = bool(include_input)
        self.last_layer: Optional[int] = None

    def forward(self, x: Tensor, *args, **kwargs) -> Tuple[Tensor, Tensor, float]:
        batch = x.shape[0]
        if not self.training:
            self.last_layer = None
            return self.model(x, *args, **kwargs), torch.arange(batch, device=x.device), 1.0
        choices = len(self._layers) + (1 if self.include_input else 0)
        k = int(torch.randint(choices, (1,)))
        lam = sample_lambda(self.alpha)
        index = torch.randperm(batch, device=x.device)
        if self.include_input and k == 0:
            self.last_layer = 0
            return self.model(lam * x + (1.0 - lam) * x[index], *args, **kwargs), index, lam
        layer = self._layers[k - 1 if self.include_input else k]
        self.last_layer = k if self.include_input else k + 1

        def mix(module: nn.Module, inputs, output):
            if not isinstance(output, Tensor):
                raise TypeError(f"the output of {type(module).__name__} is not a tensor and cannot be mixed")
            return lam * output + (1.0 - lam) * output[index]

        handle = layer.register_forward_hook(mix)
        try:
            out = self.model(x, *args, **kwargs)
        finally:
            handle.remove()
        return out, index, lam

    @staticmethod
    def loss(criterion: Callable[[Tensor, Tensor], Tensor], outputs: Tensor, targets: Tensor, index: Tensor,
             lam: float) -> Tensor:
        """The loss against the mixed labels; see :func:`mixed_loss`."""
        return mixed_loss(criterion, outputs, targets, index, lam)

    def extra_repr(self) -> str:
        return f"alpha={self.alpha:g}, layers={len(self._layers)}, include_input={self.include_input}"


from .text import Cutoff, feature_cutoff, span_cutoff, token_cutoff  # noqa: E402
