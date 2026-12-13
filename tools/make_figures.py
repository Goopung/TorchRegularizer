"""Draw the figures of the README files into docs/figures.

    python tools/make_figures.py                   all figures
    python tools/make_figures.py masks families    only the named ones

Every figure is computed with the library itself: the masks are sampled by its
layers, the decision boundaries come from networks trained with its regularizers,
the schedules are the values its scheduler writes, the families are counted in
its registry and each is shown by one of its methods at work, and the keep maps
are read from gates trained with it.  The data are synthetic and are made here;
the photograph of the gallery is ``tools/gallery_picture.jpg``.  The script
needs the package, matplotlib, Pillow and the font Latin Modern Math (none of the
three is a requirement of the package).  The decision boundaries take a few minutes on a CPU.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from torch import nn  # noqa: E402

import torchregularizer as tr  # noqa: E402
from torchregularizer import data as D  # noqa: E402
from torchregularizer import losses, optim, penalties  # noqa: E402
from torchregularizer import schedulers as S  # noqa: E402

OUT = ROOT / "docs" / "figures"
INK = "#1F2933"          # text
MUTED = "#6B7280"        # secondary text
GRID = "#E5E7EB"         # hairlines
FONT = "Latin Modern Math"       # every word of every figure is set in this font
FONT_FILE = "latinmodern-math.otf"


def _font_file() -> str:
    """The file of the font; it is looked up among the installed fonts, then in the usual font folders."""
    import os
    from matplotlib import font_manager

    try:
        return font_manager.findfont(FONT, fallback_to_default=False)
    except ValueError:
        pass
    home = Path.home()
    folders = [Path(os.environ.get("LOCALAPPDATA", home)) / "Microsoft" / "Windows" / "Fonts",
               Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", home / ".fonts", home / ".local/share/fonts",
               Path("/usr/share/fonts"), Path("/usr/share/texmf/fonts"), home / "Library/Fonts",
               Path("/Library/Fonts")]
    for folder in folders:
        if folder.is_dir():
            for found in folder.rglob(FONT_FILE):
                font_manager.fontManager.addfont(str(found))
                return str(found)
    raise SystemExit(f"the figures are set in {FONT}: install {FONT_FILE} (it comes with TeX Live and MiKTeX)")


FONT_PATH = _font_file()

plt.rcParams.update({
    "font.family": FONT, "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": "#9CA3AF", "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "figure.facecolor": "white", "savefig.facecolor": "white", "axes.spines.top": False,
    "axes.spines.right": False,
})


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(FONT_PATH, size)


def _bold(words: str) -> str:
    """The words in the bold letters and digits of the font (it has one weight; these are its bold symbols)."""
    def letter(sign: str) -> str:
        if "A" <= sign <= "Z":
            return chr(0x1D400 + ord(sign) - ord("A"))
        if "a" <= sign <= "z":
            return chr(0x1D41A + ord(sign) - ord("a"))
        if "0" <= sign <= "9":
            return chr(0x1D7CE + ord(sign) - ord("0"))
        return sign
    return "".join(letter(sign) for sign in words)


def _wide(words: str, size: float) -> float:
    """The width of the words at a font size in points, in inches."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath

    return TextPath((0, 0), words, size=size, prop=FontProperties(fname=FONT_PATH)).get_extents().width / 72.0


# ------------------------------------------------------------------------------- the photograph
PICTURE = Path(__file__).resolve().parent / "gallery_picture.jpg"
#: Parts of the photograph as fractions of its width and height: left, top, right, bottom.
WHOLE, CAT, FISH, RAINBOW = (0.0, 0.0, 1.0, 1.0), (0.31, 0.12, 0.63, 0.44), (0.0, 0.47, 0.34, 0.81), \
    (0.62, 0.0, 1.0, 0.38)


def _picture(box=WHOLE, width: int = 224, height: int = 168) -> torch.Tensor:
    """The photograph, or a part of it, as a ``3 x height x width`` tensor in [0, 1]."""
    with Image.open(PICTURE) as source:
        image = source.convert("RGB")
    left, top, right, bottom = box
    image = image.crop((round(left * image.width), round(top * image.height),
                        round(right * image.width), round(bottom * image.height)))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1).contiguous()


# ------------------------------------------------------------------------------- 1. the gallery of masks
def _mask(layer: nn.Module, *shape: int) -> torch.Tensor:
    """The mask that ``layer`` samples in training mode for an input of this shape, without its rescaling.

    The layer is run on a tensor of ones, which returns the mask it applies; the
    mask is divided by its largest entry so that a kept entry shows unchanged.
    """
    mask = layer.train()(torch.ones(*shape))
    return mask / mask.max().clamp_min(1e-12)


def _over(picture: torch.Tensor, mask: torch.Tensor, unit: int) -> torch.Tensor:
    """Lay a mask sampled for a feature map over the picture: one unit covers ``unit x unit`` pixels."""
    return picture * mask.repeat_interleave(unit, dim=-2).repeat_interleave(unit, dim=-1)


def _gallery_tiles(picture: torch.Tensor, partner: torch.Tensor, batch: torch.Tensor, seed: int, unit: int = 4):
    """Twelve ``(label, 3 x H x W tensor)`` pairs: the input, and the same picture through eleven regularizers.

    The masks of the first layers are sampled for a feature map of ``H / unit``
    by ``W / unit`` units and laid over the picture, so a block of pixels stands
    for one unit and a colour channel for one feature map.  ``partner`` is the
    second picture of the two mixing methods and ``batch`` a mini-batch of four
    pictures of half the size.
    """
    torch.manual_seed(seed)
    height, width = picture.shape[-2:]
    rows, columns = height // unit, width // unit
    x = picture.unsqueeze(0)
    tiles = [("input", picture)]
    tiles.append(("Dropout", _over(picture, _mask(tr.Dropout(0.3), 1, 1, rows, columns)[0], unit)))
    tiles.append(("GaussianDropout",
                  _over(picture, tr.GaussianDropout(0.05).train()(torch.ones(1, 1, rows, columns))[0], unit)))
    tiles.append(("SpatialDropout", picture * _mask(tr.SpatialDropout(0.4), 1, 3, 1, 1)[0]))
    tiles.append(("DropBlock2d", _over(picture, _mask(tr.DropBlock2d(0.25, block_size=9), 1, 1, rows, columns)[0],
                                       unit)))
    mean = x.mean(dim=(-2, -1), keepdim=True)                # a feature map behind a normalisation has no mean
    spectral = tr.SpectralDropout(0.3, retain=0.02, transform="spatial", scaling="none").train()
    tiles.append(("SpectralDropout", (spectral(x - mean) + mean)[0]))

    kept = batch * _mask(tr.DropPath(0.3), 4, 1, 1, 1)                                # a mini-batch of four
    half_height, half_width = height // 2, width // 2
    quad = torch.ones(3, height, width)
    for index in range(4):
        row, column = divmod(index, 2)
        quad[:, row * half_height:(row + 1) * half_height, column * half_width:(column + 1) * half_width] = \
            kept[index]
    quad[:, half_height - 2:half_height + 2, :] = 1.0
    quad[:, :, half_width - 2:half_width + 2] = 1.0
    tiles.append(("DropPath", quad))

    patch = width // 8                                                                 # tokens of a small ViT
    tiles.append(("data.Cutout", D.Cutout(size=2 * height // 5).train()(x)[0]))
    tiles.append(("data.HideAndSeek", D.HideAndSeek(patch_size=patch, p=0.4).train()(x)[0]))

    across = width // patch
    tokens = picture.unfold(1, patch, patch).unfold(2, patch, patch)                   # 3 x down x across x p x p
    tokens = tokens.permute(1, 2, 0, 3, 4).reshape(1, (height // patch) * across, -1)
    ids = torch.arange(tokens.shape[1], dtype=tokens.dtype).reshape(1, -1, 1)
    seen = tr.PatchDropout(0.5, num_prefix_tokens=0).train()(torch.cat([tokens, ids], dim=-1))[0]
    canvas = torch.full((3, height, width), 0.90)
    for token in seen:                                                                 # put the kept tokens back
        row, column = divmod(int(token[-1].round()), across)
        canvas[:, row * patch:(row + 1) * patch, column * patch:(column + 1) * patch] = \
            token[:-1].reshape(3, patch, patch)
    tiles.append(("PatchDropout", canvas))

    pair = torch.stack([picture, partner])
    swap = torch.tensor([1, 0])
    tiles.append(("data.Mixup", D.mixup(pair, alpha=3.0, index=swap)[0][0]))
    tiles.append(("data.CutMix", D.cutmix(pair, alpha=1.0, index=swap)[0][0]))
    return tiles


MARGIN = 16                 # white border of the gallery, in pixels


def _gallery_frame(tiles, columns: int = 4) -> Image.Image:
    height, width = tiles[0][1].shape[-2:]
    gap, margin, label = 12, MARGIN, 28
    rows = math.ceil(len(tiles) / columns)
    frame = Image.new("RGB", (2 * margin + columns * width + (columns - 1) * gap,
                              2 * margin + rows * (height + label) + (rows - 1) * gap), (255, 255, 255))
    draw = ImageDraw.Draw(frame)
    font = _font(18)
    for index, (name, tensor) in enumerate(tiles):
        row, column = divmod(index, columns)
        left = margin + column * (width + gap)
        top = margin + row * (height + label + gap)
        pixels = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        frame.paste(Image.fromarray(pixels), (left, top))
        draw.rectangle([left, top, left + width - 1, top + height - 1], outline=(209, 213, 219))
        draw.text((left + width / 2, top + height + label / 2 + 2), name, fill=(31, 41, 51), font=font, anchor="mm")
    return frame


def _with_palette(image: Image.Image) -> Image.Image:
    """The frame with a palette of its own 256 colours, dithered; the ground stays pure white."""
    own = image.quantize(colors=256, method=Image.Quantize.MEDIANCUT, kmeans=3)
    mapped = image.quantize(palette=own, dither=Image.Dither.FLOYDSTEINBERG)
    palette = mapped.getpalette()
    for index in set(mapped.crop((0, 0, mapped.width, MARGIN - 2)).tobytes()):     # the colours of the margin
        palette[3 * index:3 * index + 3] = [255, 255, 255]
    mapped.putpalette(palette)
    return mapped


def _gallery_frames(frames: int, first_seed: int = 0):
    picture, partner = _picture(), _picture(CAT)
    batch = torch.stack([_picture(box, picture.shape[-1] // 2, picture.shape[-2] // 2)
                         for box in (WHOLE, CAT, FISH, RAINBOW)])
    return [_gallery_frame(_gallery_tiles(picture, partner, batch, first_seed + index)) for index in range(frames)]


def figure_masks(frames: int = 10, first_seed: int = 14) -> None:
    """``mask_gallery.gif``: one picture through eleven regularizers, sampled afresh in every frame."""
    quantized = [_with_palette(image) for image in _gallery_frames(frames, first_seed)]
    quantized[0].save(OUT / "mask_gallery.gif", save_all=True, append_images=quantized[1:], duration=900, loop=0,
                      optimize=False, disposal=1)


# ------------------------------------------------------------------------------- 2. decision boundaries
BLUE, ORANGE = "#2F6DB5", "#E0762B"


def _moons(count: int, noise: float, seed: int):
    """Two interleaved half circles with Gaussian noise: synthetic data for the pictures."""
    generator = torch.Generator().manual_seed(seed)
    half = count // 2
    angle = torch.rand(count, generator=generator) * math.pi
    upper = torch.stack([torch.cos(angle[:half]), torch.sin(angle[:half])], dim=1)
    lower = torch.stack([1.0 - torch.cos(angle[half:]), 0.5 - torch.sin(angle[half:])], dim=1)
    points = torch.cat([upper, lower]) + noise * torch.randn(count, 2, generator=generator)
    labels = torch.cat([torch.zeros(half), torch.ones(count - half)]).long()
    return points, labels


def _mlp(seed: int, drop=None, width: int = 128) -> nn.Sequential:
    torch.manual_seed(seed)
    layers = [nn.Linear(2, width), nn.ReLU()]
    if drop is not None:
        layers.append(drop())
    layers += [nn.Linear(width, width), nn.ReLU()]
    if drop is not None:
        layers.append(drop())
    layers.append(nn.Linear(width, 2))
    return nn.Sequential(*layers)


#: One panel each: the line that is added to the plain training loop, and how it is added.
#: The strengths are settings in common use (0.5 for the two masks, 0.01 for the Jacobian term,
#: rho = 0.05 for SAM).  The picture shows what each method does to a decision boundary; it does
#: not rank the methods.
BOUNDARY_METHODS = (
    ("no regularizer", {}),
    ("tr.Dropout(0.5)", {"drop": lambda: tr.Dropout(0.5)}),
    ("tr.DropConnect(0.5)", {"gate": lambda: tr.DropConnect(0.5)}),
    ("1e-3 * penalties.l2(net)", {"l2": 1e-3}),
    ("0.01 * JacobianRegularizer()", {"jacobian": 0.01}),
    ("data.Mixup(alpha=0.4)", {"mixup": 0.4}),
    ("losses.Flooding(0.25)", {"flood": 0.25}),
    ("optim.SAM(opt, rho=0.05)", {"sam": 0.05}),
)


def _fit(options: dict, points, labels, seed: int, steps: int = 2500) -> nn.Module:
    """Train the same small network with one regularizer plugged in, full batch."""
    net = _mlp(seed, options.get("drop"))
    if "gate" in options:
        tr.convert(net, options["gate"](), include="2")                  # the hidden-to-hidden weights
    optimizer = torch.optim.Adam(net.parameters(), lr=5e-3)
    if "sam" in options:
        optimizer = optim.SAM(optimizer, rho=options["sam"])
    mix = D.Mixup(alpha=options["mixup"]) if "mixup" in options else None
    jacobian = penalties.JacobianRegularizer() if "jacobian" in options else None
    flood = losses.Flooding(options["flood"]) if "flood" in options else None
    cross_entropy = nn.functional.cross_entropy
    torch.manual_seed(seed + 1000)
    net.train()
    for _ in range(steps):
        def closure():
            optimizer.zero_grad()
            if mix is not None:
                mixed, index, lam = mix(points)
                loss = D.mixed_loss(cross_entropy, net(mixed), labels, index, lam)
            elif jacobian is not None:
                inputs = points.clone().requires_grad_(True)
                logits = net(inputs)
                loss = cross_entropy(logits, labels) + options["jacobian"] * jacobian(logits, inputs)
            else:
                loss = cross_entropy(net(points), labels)
            if "l2" in options:
                loss = loss + options["l2"] * penalties.l2(net)
            if flood is not None:
                loss = flood(loss)
            loss.backward()
            return loss

        if "sam" in options:
            optimizer.step(closure)
        else:
            closure()
            optimizer.step()
    return net.eval()


def figure_boundaries(seeds: int = 5) -> None:
    """``decision_boundaries.png``: one toy data set and one small network, plain and with seven regularizers."""
    from matplotlib.colors import LinearSegmentedColormap

    colormap = LinearSegmentedColormap.from_list("two_classes", ["#A9C8EC", "#F7F8FA", "#F7C39C"])
    extent = (-1.75, 2.75, -1.35, 1.85)
    side = 220
    xs = torch.linspace(extent[0], extent[1], side)
    ys = torch.linspace(extent[2], extent[3], side)
    mesh = torch.stack(torch.meshgrid(xs, ys, indexing="xy"), dim=-1).reshape(-1, 2)

    figure, axes = plt.subplots(2, 4, figsize=(10.4, 5.05), dpi=200)
    for axis, (label, options) in zip(axes.flat, BOUNDARY_METHODS):
        accuracy = []
        for seed in range(seeds):
            points, labels = _moons(120, 0.30, seed)
            test_points, test_labels = _moons(4000, 0.30, 10_000 + seed)
            net = _fit(options, points, labels, seed)
            with torch.no_grad():
                accuracy.append((net(test_points).argmax(-1) == test_labels).float().mean().item())
                if seed == 0:
                    field = net(mesh).softmax(-1)[:, 1].reshape(side, side).numpy()
                    shown = (points.numpy(), labels.numpy())
        axis.imshow(field, extent=extent, origin="lower", cmap=colormap, vmin=0.0, vmax=1.0, aspect="auto",
                    interpolation="bilinear")
        axis.contour(xs.numpy(), ys.numpy(), field, levels=[0.5], colors=[INK], linewidths=1.1)
        for value, colour in ((0, BLUE), (1, ORANGE)):
            chosen = shown[1] == value
            axis.scatter(shown[0][chosen, 0], shown[0][chosen, 1], s=15, color=colour, edgecolors="white",
                         linewidths=0.6, zorder=3)
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#D1D5DB")
        axis.set_title(label, fontsize=10.2, pad=5, loc="left")
        axis.text(0.975, 0.045, f"test accuracy {100 * float(np.mean(accuracy)):.1f}%", transform=axis.transAxes,
                  ha="right", va="bottom", fontsize=9,
                  bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "none", "alpha": 0.85})
    figure.subplots_adjust(left=0.012, right=0.988, top=0.94, bottom=0.02, wspace=0.05, hspace=0.17)
    figure.savefig(OUT / "decision_boundaries.png")
    plt.close(figure)


# ------------------------------------------------------------------------------- 3. schedules
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")       # categorical colours, in this order
RAMP = ("#f6f9fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")   # one hue, light to dark


def _time_axis(axis, last: float) -> None:
    """Mark the two ends of training on the horizontal axis, with the labels inside the panel."""
    axis.set_xticks([0, last])
    axis.set_xticklabels(["start", "end"], fontsize=8.5)
    for label, side in zip(axis.get_xticklabels(), ("left", "right")):
        label.set_horizontalalignment(side)


def _written_rates(schedule, profile, total: int = 120) -> np.ndarray:
    """The drop rates that the scheduler writes into a stack of DropPath layers: ``layers x steps``."""
    blocks = nn.ModuleList([tr.DropPath() for _ in profile])
    scheduler = S.RegularizationScheduler(S.find_regularizers(blocks, tr.DropPath), schedule, total_steps=total,
                                          scale=profile)
    columns = []
    for _ in range(total):
        columns.append([block.p for block in blocks])
        scheduler.step()
    return np.asarray(columns).T


def figure_schedules() -> None:
    """``schedules.png``: the schedules over training time, and what the scheduler writes over time and depth."""
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("one_hue", RAMP)
    total, rate, depth = 120, 0.3, 12
    curves = (
        ("ConstantSchedule(0.3)", S.ConstantSchedule(rate)),
        ("EarlySchedule(0.3, cutoff=0.25)", S.EarlySchedule(rate, cutoff=0.25)),
        ("LateSchedule(0.3, cutoff=0.6)", S.LateSchedule(rate, cutoff=0.6)),
        ("CurriculumSchedule(0.3)", S.CurriculumSchedule(rate)),
        ("VShapeSchedule(0.3, warmup=0.3)", S.VShapeSchedule(rate, warmup=0.3)),
        ("CosineSchedule(0.3, 0)", S.CosineSchedule(rate, 0.0)),
    )
    maps = (
        ("EarlySchedule(1, cutoff=0.4)\n× depth_profile(12, 0.3)",
         S.EarlySchedule(1.0, cutoff=0.4), S.depth_profile(depth, rate)),
        ("CurriculumSchedule(1, gamma=4)\n× depth_profile(12, 0.3)",
         S.CurriculumSchedule(1.0, gamma=4.0), S.depth_profile(depth, rate)),
        ("LinearSchedule(1, 0)\n× front_loaded_profile(12, 0.1, 0.3)",
         S.LinearSchedule(1.0, 0.0), S.front_loaded_profile(depth, mean_rate=0.1, max_rate=rate)),
    )

    figure = plt.figure(figsize=(10.4, 5.2), dpi=200)
    top = figure.add_gridspec(1, len(curves), left=0.055, right=0.985, top=0.885, bottom=0.66, wspace=0.16)
    steps = np.arange(total)
    for index, (label, schedule) in enumerate(curves):
        axis = figure.add_subplot(top[0, index])
        values = np.asarray(schedule.values(total))
        axis.fill_between(steps, 0.0, values, color=SERIES[0], alpha=0.14, linewidth=0)
        axis.plot(steps, values, color=SERIES[0], linewidth=2.0, solid_capstyle="round")
        axis.set_xlim(0, total - 1)
        axis.set_ylim(0, rate * 1.12)
        _time_axis(axis, total - 1)
        axis.set_yticks([0, rate])
        axis.set_yticklabels(["0", f"{rate:g}"] if index == 0 else ["", ""], fontsize=8.5)
        axis.tick_params(length=2.5, width=0.6)
        name, _, arguments = label.partition("(")
        axis.set_title(name, fontsize=9.4, loc="left", pad=14)
        axis.text(0.0, 1.03, "(" + arguments, transform=axis.transAxes, fontsize=8.4,
                  color=MUTED, va="bottom")
    figure.text(0.012, 0.955, _bold("A schedule sets the drop rate at every training step"), fontsize=10)
    figure.text(0.012, 0.515, _bold("The scheduler writes schedule(step) × profile[layer] into the layers"),
                fontsize=10)

    bottom = figure.add_gridspec(1, len(maps), left=0.055, right=0.905, top=0.405, bottom=0.095, wspace=0.13)
    image = None
    for index, (label, schedule, profile) in enumerate(maps):
        axis = figure.add_subplot(bottom[0, index])
        rates = _written_rates(schedule, profile, total)
        image = axis.imshow(rates, origin="lower", aspect="auto", cmap=ramp, vmin=0.0, vmax=rate,
                            interpolation="nearest", extent=(0, total, 0.5, depth + 0.5))
        _time_axis(axis, total)
        axis.set_yticks([1, depth])
        axis.set_yticklabels(["layer 1", f"layer {depth}"] if index == 0 else ["", ""], fontsize=8.5)
        axis.tick_params(length=2.5, width=0.6)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#D1D5DB")
        axis.set_title(label, fontsize=8.8, loc="left", pad=6, linespacing=1.35)
    bar_axis = figure.add_axes([0.925, 0.095, 0.012, 0.31])
    bar = figure.colorbar(image, cax=bar_axis, ticks=[0, rate / 2, rate])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=0.6, labelsize=8.5)
    bar.set_label("drop rate", fontsize=9)
    figure.savefig(OUT / "schedules.png")
    plt.close(figure)


# ------------------------------------------------------------------------------- 4. the families
#: What a family acts on, the colour of that group, and the families in it, in the order of the tiles.
FAMILY_GROUPS = (
    ("units and weights", SERIES[0], ("stochastic", "adaptive", "structured")),
    ("one architecture", SERIES[1], ("transformer", "recurrent", "graph")),
    ("the data", SERIES[2], ("data",)),
    ("the loss", SERIES[3], ("penalty", "loss")),
    ("the training run", SERIES[4], ("schedule", "optimization")),
)
FAMILY_NAMES = {"stochastic": "Classical", "adaptive": "Adaptive", "structured": "Structured",
                "transformer": "Transformer", "recurrent": "Recurrent", "graph": "Graph", "data": "Data",
                "penalty": "Penalties", "loss": "Losses", "schedule": "Schedules", "optimization": "Optimization"}
OFF, RIM, AXIS = "#E8EBEF", "#C5CAD3", "#9CA3AF"       # what is dropped, the outline of an empty place, a baseline
WORDS = 9.2                                            # the size of the few words inside a tile


def _tint(colour: str, amount: float):
    """The colour mixed with white: ``amount`` 0 is white, 1 the colour itself."""
    from matplotlib.colors import to_rgb

    return tuple(1.0 - amount * (1.0 - channel) for channel in to_rgb(colour))


def _ramp(colour: str):
    """One hue, from nearly white to a dark shade of the colour."""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    dark = tuple(0.5 * channel for channel in to_rgb(colour))
    return LinearSegmentedColormap.from_list("one_hue", [_tint(colour, 0.06), _tint(colour, 0.45), colour, dark])


def _inches(axis):
    """Width and height of a tile in inches, for the tiles that are laid out in inches."""
    box = axis.get_position()
    return box.width * axis.figure.get_figwidth(), box.height * axis.figure.get_figheight()


def _tile_units(axis, colour: str, seed: int = 8) -> None:
    """Classical: the units that ``Dropout(0.5)`` drops from the two hidden layers of a small network."""
    torch.manual_seed(seed)
    sizes = (4, 6, 6, 3)
    alive = [torch.ones(sizes[0])] + [_mask(tr.Dropout(0.5), size) for size in sizes[1:-1]] + [torch.ones(sizes[-1])]
    place = [[(float(layer), (size - 1) / 2.0 - unit) for unit in range(size)] for layer, size in enumerate(sizes)]
    for layer in range(len(sizes) - 1):
        for start, (x0, y0) in enumerate(place[layer]):
            for stop, (x1, y1) in enumerate(place[layer + 1]):
                on = bool(alive[layer][start] > 0) and bool(alive[layer + 1][stop] > 0)
                axis.plot([x0, x1], [y0, y1], color=colour if on else OFF, linewidth=0.9 if on else 0.6,
                          alpha=0.55 if on else 1.0, zorder=2 if on else 1, solid_capstyle="round")
    for layer, nodes in enumerate(place):
        for unit, (x, y) in enumerate(nodes):
            on = bool(alive[layer][unit] > 0)
            axis.scatter([x], [y], s=84, zorder=3, facecolor=colour if on else "white",
                         edgecolor="white" if on else RIM, linewidth=1.2)
    axis.set_xlim(-0.16, len(sizes) - 0.84)
    axis.set_ylim(-2.95, 2.95)


def _tile_rates(axis, colour: str) -> None:
    """Adaptive: the keep probability that ``DynamicDropConnect`` gives each connection of a trained layer."""
    data, held_out = _teacher_data(features=16)
    keep = _keep_map(lambda: tr.DynamicDropConnect(), data, held_out, hidden=12)
    axis.pcolormesh(keep.numpy(), cmap=_ramp(colour), vmin=0.0, vmax=1.0, edgecolors="white", linewidth=1.1)
    axis.set_xlim(0, keep.shape[1])
    axis.set_ylim(keep.shape[0], 0)


def _tile_blocks(axis, colour: str, seed: int = 2) -> None:
    """Structured: the blocks that ``DropBlock2d`` removes from a feature map."""
    from matplotlib.colors import ListedColormap

    torch.manual_seed(seed)
    mask = _mask(tr.DropBlock2d(0.2, block_size=3), 1, 1, 12, 16)[0, 0]
    axis.pcolormesh(mask.numpy(), cmap=ListedColormap([OFF, colour]), vmin=0.0, vmax=1.0, edgecolors="white",
                    linewidth=1.1)
    axis.set_xlim(0, mask.shape[1])
    axis.set_ylim(mask.shape[0], 0)


def _tile_heads(axis, colour: str, seed: int = 10) -> None:
    """Transformer: the attention heads that ``DropHead`` removes (the attention maps are synthetic)."""
    from matplotlib.patches import Rectangle

    generator = torch.Generator().manual_seed(0)
    heads, tokens = 6, 8
    position = torch.arange(tokens, dtype=torch.float32)
    distance = position.reshape(1, -1, 1) - position.reshape(1, 1, -1)
    offset = torch.tensor([0.0, 1.0, -1.0, 2.0, 0.0, -2.0]).reshape(heads, 1, 1)
    width = torch.tensor([0.7, 1.0, 1.0, 1.4, 2.6, 1.4]).reshape(heads, 1, 1)
    logits = -((distance - offset) / width) ** 2 + 0.5 * torch.randn(heads, tokens, tokens, generator=generator)
    attention = logits.softmax(-1).unsqueeze(0)                        # batch x heads x tokens x tokens
    torch.manual_seed(seed)
    kept = tr.DropHead(0.34).train()(attention)[0]
    gap = 0.16
    for head in range(heads):
        row, column = divmod(head, 3)
        left, top = column * (1.0 + gap), row * (1.0 + gap)
        if float(kept[head].abs().max()) > 0.0:
            axis.imshow(kept[head].numpy(), extent=(left, left + 1.0, top + 1.0, top), cmap=_ramp(colour), vmin=0.0,
                        vmax=float(kept[head].max()), interpolation="nearest", aspect="equal")
            axis.add_patch(Rectangle((left, top), 1.0, 1.0, fill=False, edgecolor=RIM, linewidth=0.6))
        else:
            axis.add_patch(Rectangle((left, top), 1.0, 1.0, facecolor="#F7F8FA", edgecolor=RIM, linewidth=0.9,
                                     linestyle=(0, (3, 2))))
    axis.set_xlim(-0.02, 3.0 + 2 * gap + 0.02)
    axis.set_ylim(2.0 + gap + 0.02, -0.02)
    axis.set_aspect("equal")


def _tile_words(axis, colour: str, seed: int = 0) -> None:
    """Recurrent: the tokens of a sentence that ``WordDropout`` replaces by the unknown word."""
    from matplotlib.patches import FancyBboxPatch

    words = "a cat rides a fish under a rainbow".split()
    vocabulary = ["<unk>"] + sorted(set(words))
    tokens = torch.tensor([[vocabulary.index(word) for word in words]])
    torch.manual_seed(seed)
    seen = [vocabulary[index] for index in tr.recurrent.WordDropout(0.3, unk_index=0).train()(tokens)[0].tolist()]
    width, height = _inches(axis)
    size = 9.0
    pad, tall, gap, pitch = 0.09, 0.27, 0.07, 0.4                       # inches
    rows, used = [[]], 0.0
    for word in seen:                                                   # break the sentence into lines
        wide = _wide(word, size) + 2 * pad
        if rows[-1] and used + wide > width:
            rows.append([])
            used = 0.0
        rows[-1].append((word, wide))
        used += wide + gap
    top = height - (height - (len(rows) - 1) * pitch - tall) / 2.0
    for line, row in enumerate(rows):
        x, y = 0.0, top - line * pitch - tall
        for word, wide in row:
            dropped = word == vocabulary[0]
            axis.add_patch(FancyBboxPatch((x, y), wide, tall, boxstyle="round,pad=0,rounding_size=0.07",
                                          facecolor="white" if dropped else _tint(colour, 0.24),
                                          edgecolor=RIM if dropped else "none", linewidth=0.9,
                                          linestyle=(0, (3, 2)) if dropped else "-"))
            axis.text(x + wide / 2.0, y + tall / 2.0 - 0.005, word, fontsize=size,
                      color=MUTED if dropped else INK, ha="center", va="center")
            x += wide + gap
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)


def _tile_graph(axis, colour: str, seed: int = 0) -> None:
    """Graph: the edges that ``DropEdge`` removes from a graph (a jittered grid with a few diagonals)."""
    generator = torch.Generator().manual_seed(seed)
    across, down = 5, 4
    nodes = torch.tensor([[float(column), float(row)] for row in range(down) for column in range(across)])
    nodes = nodes + 0.22 * (2.0 * torch.rand(nodes.shape, generator=generator) - 1.0)
    pairs = []
    for row in range(down):
        for column in range(across):
            here = row * across + column
            if column + 1 < across:
                pairs.append((here, here + 1))
            if row + 1 < down:
                pairs.append((here, here + across))
            if column + 1 < across and row + 1 < down:
                coin = float(torch.rand(1, generator=generator))
                if coin < 0.5:                                          # one diagonal in half of the cells
                    pairs.append((here, here + across + 1) if coin < 0.25 else (here + 1, here + across))
    edge_index = torch.tensor(pairs + [(b, a) for a, b in pairs]).t()
    torch.manual_seed(seed)
    kept = tr.graph.DropEdge(0.35, undirected=True).train()(edge_index)
    alive = {(int(a), int(b)) for a, b in kept.t().tolist()}
    stretch = 1.1                                                       # the tile is wider than the grid
    for a, b in pairs:
        on = (a, b) in alive
        axis.plot([stretch * float(nodes[a, 0]), stretch * float(nodes[b, 0])],
                  [float(nodes[a, 1]), float(nodes[b, 1])], color=colour if on else RIM,
                  linewidth=1.5 if on else 1.0, linestyle="-" if on else (0, (2.5, 2.5)), zorder=2 if on else 1,
                  solid_capstyle="round")
    axis.scatter(stretch * nodes[:, 0].numpy(), nodes[:, 1].numpy(), s=52, zorder=3, facecolor=colour,
                 edgecolor="white", linewidth=1.1)
    axis.set_xlim(stretch * float(nodes[:, 0].min()) - 0.14, stretch * float(nodes[:, 0].max()) + 0.14)
    axis.set_ylim(float(nodes[:, 1].max()) + 0.14, float(nodes[:, 1].min()) - 0.14)
    axis.set_aspect("equal")


def _tile_mixed(axis, colour: str, seed: int = 0) -> None:
    """Data: ``cutmix`` pastes a box of a second picture into the first; the box is outlined."""
    from matplotlib.patches import Rectangle

    first, second = _picture(WHOLE, 448, 336), _picture(CAT, 448, 336)
    torch.manual_seed(seed)
    mixed = D.cutmix(torch.stack([first, second]), alpha=1.0, index=torch.tensor([1, 0]))[0][0]
    changed = ((mixed - first).abs().sum(0) > 1e-6).nonzero()
    (top, left), (bottom, right) = changed.min(0).values.tolist(), changed.max(0).values.tolist()
    axis.imshow(mixed.clamp(0, 1).permute(1, 2, 0).numpy(), interpolation="bilinear", aspect="equal")
    axis.add_patch(Rectangle((-0.5, -0.5), mixed.shape[-1], mixed.shape[-2], fill=False, edgecolor=RIM,
                             linewidth=0.6))
    axis.add_patch(Rectangle((left - 0.5, top - 0.5), right - left + 1, bottom - top + 1, fill=False,
                             edgecolor=colour, linewidth=1.8))


def _tile_levels(axis, colour: str) -> None:
    """Penalties: the weight vectors of two weights on which ``l1`` and on which ``l2`` equal one."""
    side = np.linspace(-1.12, 1.12, 113)
    points = torch.tensor(np.stack(np.meshgrid(side, side), axis=-1), dtype=torch.float32).reshape(-1, 2)
    shift = 2.42
    for place, (name, penalty) in enumerate((("L1", penalties.l1), ("L2", penalties.l2))):
        values = np.asarray([float(penalty(point)) for point in points]).reshape(len(side), len(side))
        axis.contourf(side + place * shift, side, values, levels=[0.0, 1.0], colors=[_tint(colour, 0.22)])
        axis.contour(side + place * shift, side, values, levels=[1.0], colors=[colour], linewidths=1.8)
        axis.plot([place * shift - 1.12, place * shift + 1.12], [0, 0], color=_tint(colour, 0.62), linewidth=0.7)
        axis.plot([place * shift, place * shift], [-1.12, 1.12], color=_tint(colour, 0.62), linewidth=0.7)
        axis.text(place * shift + 0.3, 0.26, name, fontsize=WORDS + 0.6, ha="center", va="center")
    axis.set_xlim(-1.16, shift + 1.16)
    axis.set_ylim(-1.16, 1.16)
    axis.set_aspect("equal")


def _tile_passes(axis, colour: str) -> None:
    """Losses: the class probabilities of one example in two dropout passes; R-Drop adds their distance to the loss.

    The example is the held-out one on which the two passes differ most, among
    those where neither pass gives a class more than three quarters.
    """
    from matplotlib.patches import Polygon, Rectangle

    (x, y), (held_x, held_y) = _teacher_data()
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), tr.Dropout(0.5), nn.Linear(64, 4))
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    net.train()
    for _ in range(200):
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(x), y).backward()
        optimizer.step()
    with torch.no_grad():
        first, second = losses.two_passes(net, held_x[:64])
        gaps = torch.stack([losses.rdrop_loss(first[i:i + 1], second[i:i + 1], held_y[i:i + 1], return_parts=True)[2]
                            for i in range(len(first))])
        first, second = first.softmax(-1), second.softmax(-1)
        gaps[(first.max(-1).values > 0.75) | (second.max(-1).values > 0.75)] = -1.0
        chosen = int(gaps.argmax())
    width, height = _inches(axis)
    left, thick, between = 0.5, 0.28, 0.46                              # inches: the names, a bar, the bands
    lower = (height - 2 * thick - between) / 2.0
    upper = lower + thick + between
    edges = [np.concatenate([[0.0], np.cumsum(passed[chosen].numpy())]) for passed in (first, second)]
    edges = [left + (width - left) * edge / edge[-1] for edge in edges]
    for klass, amount in enumerate((1.0, 0.7, 0.45, 0.25)):
        axis.add_patch(Polygon([(edges[0][klass], upper), (edges[0][klass + 1], upper),
                                (edges[1][klass + 1], lower + thick), (edges[1][klass], lower + thick)],
                               closed=True, facecolor=_tint(colour, 0.3 * amount), edgecolor="white", linewidth=1.0))
        for edge, base in zip(edges, (upper, lower)):
            axis.add_patch(Rectangle((edge[klass], base), edge[klass + 1] - edge[klass], thick,
                                     facecolor=_tint(colour, amount), edgecolor="white", linewidth=1.0))
    for name, base in (("pass 1", upper), ("pass 2", lower)):
        axis.text(0.0, base + thick / 2.0, name, fontsize=WORDS, ha="left", va="center")
    axis.set_xlim(0, width)
    axis.set_ylim(0, height)


def _tile_rate(axis, colour: str) -> None:
    """Schedules: the drop rate that three schedules set from the first step of training to the last."""
    total, rate, pitch = 120, 0.3, 0.43
    steps = np.arange(total)
    schedules = (S.EarlySchedule(rate, cutoff=0.3), S.CurriculumSchedule(rate), S.CosineSchedule(rate, 0.0))
    for row, schedule in enumerate(schedules):
        base = (len(schedules) - 1 - row) * pitch
        values = np.asarray(schedule.values(total))
        axis.fill_between(steps, base, base + values, color=colour, alpha=0.18, linewidth=0)
        axis.plot(steps, base + values, color=colour, linewidth=1.8, solid_capstyle="round")
        axis.plot([0, total - 1], [base, base], color=AXIS, linewidth=0.7)
    axis.text(0, -0.035, "start", fontsize=WORDS, color=MUTED, ha="left", va="top")
    axis.text(total - 1, -0.035, "end of training", fontsize=WORDS, color=MUTED, ha="right", va="top")
    axis.set_xlim(-1, total)
    axis.set_ylim(-0.2, (len(schedules) - 1) * pitch + rate + 0.03)


def _tile_sam(axis, colour: str) -> None:
    """Optimization: one step of ``SAM`` in a valley; the gradient is taken at ``w + e`` and applied at ``w``."""
    from matplotlib.patches import Circle
    from matplotlib.patheffects import withStroke

    turn = math.radians(12.0)
    along = torch.tensor([math.cos(turn), math.sin(turn)])              # the flat direction of the valley
    across = torch.tensor([-math.sin(turn), math.cos(turn)])            # the steep one
    curvature = 2.0 * torch.outer(across, across) + 0.45 * torch.outer(along, along)

    def loss(point: torch.Tensor) -> torch.Tensor:
        return 0.5 * point @ curvature @ point

    rho = 0.45
    weight = nn.Parameter(-1.1 * along + 0.3 * across)
    sam = optim.SAM(torch.optim.SGD([weight], lr=0.25), rho=rho)
    start = weight.detach().clone()
    loss(weight).backward()
    sam.first_step()                                                    # the weights are at w + e now
    nearby = weight.detach().clone()
    loss(weight).backward()
    sam.second_step()                                                   # back at w, then the step
    move = weight.detach().clone() - start

    width, height = _inches(axis)
    wide = 2.22
    high = wide * height / width
    xs = np.linspace(-1.98, -1.98 + wide, 200)
    ys = np.linspace(0.02 - high / 2.0, 0.02 + high / 2.0, 160)
    mesh = torch.tensor(np.stack(np.meshgrid(xs, ys), axis=-1), dtype=torch.float32)
    values = 0.5 * torch.einsum("...i,ij,...j->...", mesh, curvature, mesh).numpy()
    axis.contour(xs, ys, values, levels=[0.015, 0.07, 0.17, 0.32, 0.52, 0.78, 1.1, 1.5], colors=[RIM],
                 linewidths=0.7)
    axis.add_patch(Circle(tuple(start.tolist()), rho, facecolor=_tint(colour, 0.12), edgecolor=_tint(colour, 0.8),
                          linewidth=0.9, linestyle=(0, (3, 2.2))))

    def arrow(tail, head, shade, wide_, scale):
        axis.annotate("", xy=tuple(head.tolist()), xytext=tuple(tail.tolist()), zorder=4,
                      arrowprops={"arrowstyle": "-|>", "color": shade, "linewidth": wide_, "shrinkA": 0,
                                  "shrinkB": 0, "mutation_scale": scale})

    axis.plot([float(start[0]), float(nearby[0])], [float(start[1]), float(nearby[1])], color=INK, linewidth=0.9,
              zorder=4)
    arrow(nearby, nearby + move, _tint(colour, 0.6), 1.3, 8)            # the gradient step, where it is computed
    arrow(start, start + move, colour, 2.4, 11)                         # and where it is taken
    axis.scatter([float(start[0])], [float(start[1])], s=28, color=INK, zorder=5)
    axis.scatter([float(nearby[0])], [float(nearby[1])], s=28, facecolor="white", edgecolor=INK, linewidth=1.0,
                 zorder=5)
    halo = [withStroke(linewidth=2.4, foreground="white")]              # the words stay clear of the contour lines
    axis.text(float(start[0]) + 0.1, float(start[1]) + 0.05, chr(0x1D464), fontsize=WORDS + 0.6, ha="left",
              va="bottom", path_effects=halo)
    axis.text(float(nearby[0]), float(nearby[1]) + 0.11, chr(0x1D464) + " + " + chr(0x1D452), fontsize=WORDS + 0.6,
              ha="center", va="bottom", path_effects=halo)
    axis.set_xlim(xs[0], xs[-1])
    axis.set_ylim(ys[0], ys[-1])
    axis.set_aspect("equal")


#: The caption of every family and the function that draws its tile.
FAMILY_TILES = {
    "stochastic": ("Dropout: units, at random", _tile_units),
    "adaptive": ("a keep rate for each connection", _tile_rates),
    "structured": ("DropBlock: whole blocks", _tile_blocks),
    "transformer": ("DropHead: attention heads", _tile_heads),
    "recurrent": ("WordDropout: whole words", _tile_words),
    "graph": ("DropEdge: edges of a graph", _tile_graph),
    "data": ("CutMix: two pictures in one", _tile_mixed),
    "penalty": ("L1 and L2: sets of equal penalty", _tile_levels),
    "loss": ("R-Drop: two passes must agree", _tile_passes),
    "schedule": ("the drop rate over training", _tile_rate),
    "optimization": ("SAM: a gradient from nearby", _tile_sam),
}


def figure_families() -> None:
    """``families.png``: the families of the registry, each shown by one of its methods at work."""
    counts = {}
    for card in tr.method_table():
        counts[card.family] = counts.get(card.family, 0) + 1
    order = [(family, colour) for _, colour, members in FAMILY_GROUPS for family in members]
    placed = {family for family, _ in order}
    if set(counts) - placed or placed != set(FAMILY_TILES):
        raise SystemExit("every family needs a group in FAMILY_GROUPS and a tile in FAMILY_TILES")

    width, height, columns, rows = 9.4, 6.75, 4, 3                      # inches
    left, top, bottom, gap_x, gap_y, head = 0.25, 0.2, 0.12, 0.36, 0.42, 0.52
    cell_w = (width - 2 * left - (columns - 1) * gap_x) / columns
    cell_h = (height - top - bottom - (rows - 1) * gap_y) / rows
    figure = plt.figure(figsize=(width, height), dpi=220)
    renderer = figure.canvas.get_renderer()

    def corner(slot: int):
        """Left and top edge of a cell, in inches from the left and from the bottom of the figure."""
        row, column = divmod(slot, columns)
        return left + column * (cell_w + gap_x), height - top - row * (cell_h + gap_y)

    for slot, (family, colour) in enumerate(order):
        caption, draw = FAMILY_TILES[family]
        x, y = corner(slot)
        name = figure.text(x / width, y / height, _bold(FAMILY_NAMES[family]), fontsize=11.5, ha="left",
                           va="top")
        after = name.get_window_extent(renderer).x1 / figure.bbox.width
        figure.text(after + 0.09 / width, y / height, str(counts.get(family, 0)), fontsize=11.5, color=MUTED,
                    ha="left", va="top")
        figure.text(x / width, (y - 0.25) / height, caption, fontsize=9.6, color=MUTED, ha="left", va="top")
        axis = figure.add_axes([x / width, (y - cell_h) / height, cell_w / width, (cell_h - head) / height])
        axis.axis("off")
        axis.set_anchor("W")
        draw(axis, colour)
    figure.savefig(OUT / "families.png")
    plt.close(figure)


# ------------------------------------------------------------------------------- 5. what the gates keep
def _teacher_data(seed: int = 0, count: int = 512, features: int = 20, classes: int = 4):
    """The toy problem of the examples: labels from a random teacher network (synthetic)."""
    generator = torch.Generator().manual_seed(seed)
    teacher = nn.Sequential(nn.Linear(features, 16), nn.Tanh(), nn.Linear(16, classes))
    with torch.no_grad():
        for parameter in teacher.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)

    def sample():
        inputs = torch.randn(count, features, generator=generator)
        with torch.no_grad():
            return inputs, teacher(inputs).argmax(-1)

    return sample(), sample()


def _keep_map(make, data, held_out, weight: float = 1.0, steps: int = 300, hidden: int = 64) -> torch.Tensor:
    """Train the toy network with one gate; the keep probabilities of its first layer, ``units x inputs``."""
    x, y = data
    torch.manual_seed(0)
    model = tr.convert(nn.Sequential(nn.Linear(x.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 4)), make())
    optimizer = torch.optim.AdamW(tr.param_groups(model, gate_lr=1e-2), lr=3e-3, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y) + weight * tr.penalty(model)
        loss.backward()
        optimizer.step()
    model.eval()
    return tr.analysis.keep_probabilities(model, data=[held_out])["0"].detach()


def figure_keep_maps(steps: int = 300) -> None:
    """``keep_maps.png``: the keep probability of every connection of one layer, under eight gates."""
    from matplotlib.colors import LinearSegmentedColormap

    ramp = LinearSegmentedColormap.from_list("one_hue", RAMP)
    data, held_out = _teacher_data()
    gates = (
        ("FixedGate(0.8)", lambda: tr.FixedGate(0.8), 1.0),
        ("TargetedDropout(0.5, 0.5)", lambda: tr.TargetedDropout(gamma=0.5, alpha=0.5), 1.0),
        ("DynamicDropConnect()", lambda: tr.DynamicDropConnect(), 1.0),
        ("GuidedDropout(p=0.2)", lambda: tr.GuidedDropout(p=0.2), 1.0),
        ("ConcreteDropout(...)", lambda: tr.ConcreteDropout(*tr.concrete_regularizers(512, classification=True)),
         1.0),
        ("FreeGate(0.8)", lambda: tr.FreeGate(0.8), 1.0),
        ("VariationalDropout()", lambda: tr.VariationalDropout(), 1.0 / 512),
        ("L0Gate()", lambda: tr.L0Gate(), 1.0 / 512),
    )
    figure, axes = plt.subplots(4, 2, figsize=(10.4, 5.85), dpi=200)
    image = None
    for axis, (label, make, weight) in zip(axes.flat, gates):
        keep = _keep_map(make, data, held_out, weight=weight, steps=steps)
        image = axis.imshow(keep.t().numpy(), cmap=ramp, vmin=0.0, vmax=1.0, aspect="auto", interpolation="nearest")
        axis.set_xticks([])
        axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#D1D5DB")
        axis.set_title(label, fontsize=9.6, loc="left", pad=4)
        axis.set_title(f"mean {keep.mean().item():.2f}", fontsize=9, loc="right", pad=4, color=MUTED)
    axes[-1, 0].set_xlabel("64 hidden units →", fontsize=9, loc="left")
    axes[-1, 0].set_ylabel("20 inputs", fontsize=9)
    figure.subplots_adjust(left=0.03, right=0.905, top=0.95, bottom=0.07, wspace=0.05, hspace=0.52)
    bar_axis = figure.add_axes([0.925, 0.07, 0.012, 0.88])
    bar = figure.colorbar(image, cax=bar_axis, ticks=[0, 0.5, 1])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2, width=0.6, labelsize=8.5)
    bar.set_label("keep probability of a connection", fontsize=9)
    figure.savefig(OUT / "keep_maps.png")
    plt.close(figure)


FIGURES = {"masks": figure_masks, "families": figure_families, "boundaries": figure_boundaries,
           "schedules": figure_schedules, "keep_maps": figure_keep_maps}


def main(argv=None) -> int:
    names = list(sys.argv[1:] if argv is None else argv) or list(FIGURES)
    unknown = [name for name in names if name not in FIGURES]
    if unknown:
        print("unknown figure: " + ", ".join(unknown) + "; choose from " + ", ".join(FIGURES))
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        FIGURES[name]()
        print(f"drew {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
