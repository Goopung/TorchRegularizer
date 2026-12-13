# Changelog

## 0.3.3

The figures of the README files are set in Latin Modern Math, and `families.png` shows the eleven
families only. No class, function or default changed.

## 0.3.2

- The figures of the README files: the gallery of masks is drawn on a photograph (`tools/gallery_picture.jpg`),
  `families.png` replaces `method_map.png` and shows every family by one of its methods at work, and the
  figures carry no notes under them. No class, function or default changed.

## 0.3.1

- The README files describe how to use the library and nothing else, and they have five figures. The figures
  are drawn by `tools/make_figures.py` with the library itself and are stored in `docs/figures`.
- `docs/CATALOG.md` replaces `docs/ROADMAP.md`: an index by name of 119 regularization methods that says where
  to find each.
- The texts of the method cards and of the catalog notes are shorter. No class, function or default changed.

## 0.3.0

- Removed: one adaptive gate that 0.1.0 and 0.2.0 shipped, with its tests. `FreeGate` and `relaxed_bernoulli`
  stay and now live in `adaptive/free_gate.py`; `FreeGate` is a generic control for learned gates (status
  `generic`) and has a catalog entry of its own.
- The card status `own` no longer exists. There are 91 method cards.
- The examples of both README files and `examples/02_scale_matched_protocol.py` use Targeted Dropout as the
  gate under study.

## 0.2.0

The number of method cards grows from 28 to 92.

- New methods: Fast Dropout, Variational Dropout with a shared alpha, Advanced Dropout, Beta-Bernoulli
  Dropout, Adaptive Dropout for super-resolution, CDDR, Mixout, Information Dropout, Evolutional Dropout,
  Nested Dropout, Shake-Shake, ShakeDrop, Swapout, ScheduledDropPath, MaxDropout, Adversarial Dropout, Spectral
  Dropout, DropAttention, Explicit Dropout and the layer dropout of "Don't Drop Dropout".
- New penalties and constraints: Jacobian regularization, the Hessian penalty, input-gradient regularization,
  the max-norm constraint, L2-SP, the Parseval retraction, spectral norm regularization and projection, the
  orthogonality regularizers of Bansal et al. and of BigGAN, and part of kernel-based regularization.
- New losses: Fraternal Dropout, virtual adversarial training, Mean Teacher, the Pi-model, Temporal Ensembling,
  expectation-linear dropout, R3F, Multi-Sample Dropout, DeCov, VICReg and Flooding.
- New sub-packages `recurrent`, `graph`, `data` and `optim`, each with a family of cards of its own: Zoneout,
  WeightDrop, recurrent dropout, variational RNN dropout, embedding and word dropout, AR and TAR; DropEdge,
  DropNode, DropMessage and DropGNN; mixup, CutMix, Cutout, Manifold Mixup, Hide-and-Seek and Cutoff; SAM,
  ASAM, Friendly SAM, GSAM, gradient noise and early stopping.
- `tr.catalog()` has a `survey` filter and `Candidate` a `survey` field.
- `tr.residual_drop_path` runs a residual branch only on the examples that keep it.
- Two more example scripts: `05_training_step_regularizers.py` and `06_graph_dropping.py`.
- `convert` and the masked layers refuse a module that cannot be the gate of a layer (one that needs two
  inputs, a layer of its own, DropKey) with a `TypeError` when it is attached; before, the first forward pass
  failed or produced numbers without meaning.
- `patch_dropout` accepts tokens with more than one feature axis and names the expected shape in its error.
- No public name of 0.1.0 was removed and no signature lost a parameter. Three catalog entries changed their
  answer: mixup and CutMix now point to this library instead of torchvision, and "Variational Dropout" points
  to `GaussianVariationalDropout`.

## 0.1.0

First version.

- Core: `MaskGenerator`, `MaskedLinear`, `MaskedConv2d`, `convert`, `fold`, `param_groups`, `penalty`,
  the registry and method cards.
- Classical methods: Dropout, Gaussian Dropout, Spatial Dropout, Alpha Dropout, Feature Alpha Dropout,
  DropConnect (modern and original mode), Gaussian weight and activation noise, Monte Carlo dropout.
- Adaptive methods: Standout (weight-tied), Concrete Dropout, Variational
  Dropout (Kingma et al. and Molchanov et al.), Guided Dropout, Targeted Dropout, SoftDropConnect (paper and
  code definitions), Dynamic DropConnect, L0 gates.
- Structured and transformer methods: DropPath / Stochastic Depth, DropBlock, LayerDrop, Locked Dropout,
  DropKey, DropHead, PatchDropout.
- Schedules over training time and profiles over depth, with a scheduler that applies them.
- Weight penalties, weight-decay groups, R-Drop, confidence penalty.
- Analysis: keep statistics, the scale-matched control, the decomposition of a gain into structure and scale,
  the structural room (plug-in, cross-fitted, feasible, held-out), the alignment of a gate, the oracle gate,
  keep-rate sweeps and diagnostics.
