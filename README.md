# TorchRegularizer
[![PyPI version](https://img.shields.io/pypi/v/torchregularizer.svg)](https://pypi.org/project/torchregularizer/)
[![PyPI downloads](https://img.shields.io/pypi/dm/torchregularizer.svg)](https://pypi.org/project/torchregularizer/)

Regularization for PyTorch, with a few tools to check whether it actually helps.

`dropout=0.5` is not a law of nature.

[中文说明](README.zh-CN.md)

<p align="center">
  <img src="docs/figures/mask_gallery.gif" width="880" alt="One picture passed through eleven regularizers of the library">
</p>

*Eleven regularizers, one picture, a fresh sample in every frame. A block of pixels represents a unit,
and a color channel represents a feature map. DropPath gets a batch of four pictures; Mixup and CutMix
get a close-up as the second image.*

There are three parts to the library. Use whichever ones you need:

- **Regularizers:** 91 method cards across 11 families. Dropout, DropConnect and their learned variants
  (Concrete, Variational, Advanced, Beta-Bernoulli), structured masks (DropPath, DropBlock, Shake-Shake),
  attention, recurrent and graph masks, batch mixing, weight penalties and constraints, consistency
  losses, and sharpness-aware optimizers. Each method has a card documenting what it does and where it comes from.
- **Schedules:** change the regularization strength over training time, network depth, or both.
- **Analysis:** build scale-matched uniform controls, separate structure gain from scale cost, estimate
  structural room, and check how well a learned gate aligns with it.

The analysis part is why this library exists. Adaptive regularizers change both *how much* regularization
is applied and *where* it goes. A fancy gate can beat a uniform baseline simply by picking a better rate.
Before giving the gate credit, let's give the baseline a fair shot.

## Installation


TorchRegularizer is now available on [PyPI](https://pypi.org/project/torchregularizer/).
Install it directly with pip:

```bash
pip install torchregularizer
```

To upgrade to the latest release:

```bash
pip install --upgrade torchregularizer
```

For development or installation from source, run the following from the project directory:

```
pip install .
```

Run this from the project directory. PyTorch >= 2.0 is the only dependency.

## Quick start

All examples below use small synthetic datasets and run in seconds on a CPU.
The numbers are here to show what the API returns, not to claim a new SOTA.

```python
import torch
from torch import nn
import torchregularizer as tr

torch.manual_seed(0)
teacher = nn.Sequential(nn.Linear(20, 16), nn.Tanh(), nn.Linear(16, 4))


def sample(n):                                    # synthetic data: labels from a random teacher network
    inputs = torch.randn(n, 20)
    with torch.no_grad():
        return inputs, teacher(inputs).argmax(-1)


x, y = sample(512)
x_val, y_val = sample(512)


def network(seed=0):                              # the same seed gives the same initial weights
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 4))


def train(model, steps=200):
    optimizer = torch.optim.AdamW(tr.param_groups(model, gate_lr=1e-3), lr=3e-3, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y) + tr.penalty(model)   # zero for this gate
        loss.backward()
        optimizer.step()
    return model.eval()


def risk(model):                                  # loss on held-out data
    with torch.no_grad():
        return nn.functional.cross_entropy(model(x_val), y_val).item()


model = train(tr.convert(network(), tr.TargetedDropout(gamma=0.5, alpha=0.5)))   # gate every nn.Linear layer
print(tr.analysis.keep_statistics(model))
deployed = tr.fold(model)                                   # plain nn.Linear layers that hold kappa * W
```

```text
layer   method                connections    mean     std     min     max    <0.5
0       Targeted Dropout             1280   0.750   0.250   0.500   1.000    0.0%
2       Targeted Dropout              256   0.750   0.250   0.500   1.000    0.0%
pooled                               1536   0.750   0.250
mean of layer means: 0.750
```

Four calls cover the usual gated-model workflow:

- `tr.convert(model, gate)` swaps `nn.Linear` (and optionally `nn.Conv2d`) for gated layers that share
  the original parameters. Each layer gets its own copy of the gate template. Pass a function
  `(name, layer) -> gate` if you want to choose a different gate for each layer.
- `tr.param_groups(model, gate_lr=...)` gives gate parameters their own learning rate and excludes them
  from weight decay.
- `tr.penalty(model)` collects auxiliary losses (KL terms, L0 penalties, Concrete Dropout regularization, etc.).
  Methods without an auxiliary loss contribute zero.
- `tr.fold(model)` folds the inference-time gate into the weights and returns a model with plain layers.

During training, gated layers sample masks. In evaluation mode, they use the expected mask.
`model.eval()` is deterministic unless the method is explicitly stochastic at inference time.

## Methods

<p align="center">
  <img src="docs/figures/families.png" width="880" alt="The 91 methods of the library in eleven families, each family shown by one of its methods at work">
</p>

*One representative per family. The numbers count method cards.*

Not sure what's implemented? Ask the registry:

```python
from collections import Counter

print(len(tr.method_table()), "cards:", dict(Counter(card.family for card in tr.method_table())))
print(tr.available("graph"))
card = tr.info("dropconnect")
print(card.title, "|", card.granularity, "|", card.source)
```

```text
91 cards: {'stochastic': 12, 'adaptive': 16, 'structured': 10, 'transformer': 5, 'recurrent': 7, 'graph': 4, 'data': 6, 'schedule': 1, 'penalty': 11, 'loss': 13, 'optimization': 6}
['drop_edge', 'drop_gnn', 'drop_message', 'drop_node']
DropConnect | connection | Wan, Zeiler, Zhang, LeCun, Fergus, ICML 2013 (Eq. 3, Algorithm 2)
```

Masks and noise layers live at the top level (`tr.DropConnect`). Other families have their own
subpackages (`tr.losses.VICReg`, `tr.optim.SAM`).

| Family | Classes |
|---|---|
| Classical | `Dropout`, `GaussianDropout`, `SpatialDropout`, `AlphaDropout`, `FeatureAlphaDropout`, `DropConnect`, `GaussianWeightNoise`, `GaussianActivationNoise`, `Mixout`, `FastDropoutLinear`, Monte Carlo dropout (`mc_predict`) |
| Adaptive | `Standout`, `ConcreteDropout`, `VariationalDropout` (also sparse), `GaussianVariationalDropout`, `AdvancedDropout`, `BetaBernoulliDropout`, `InformationDropout`, `EvolutionalDropout`, `NestedDropout`, `LayerAdaptiveDropout`, `GuidedDropout`, `TargetedDropout`, `SoftDropConnect`, `DynamicDropConnect`, `L0Gate`, `FreeGate` |
| Structured | `DropPath` (`StochasticDepth`), `DropBlock2d`, `LayerDrop`, `LockedDropout`, `ShakeShake`, `ShakeDrop`, `Swapout`, `MaxDropout`, `SpectralDropout`, `AdversarialDropout` |
| Transformer | `DropKey`, `DropHead`, `DropAttention`, `PatchDropout`, `ExplicitDropout`, `residual_drop_path` |
| Recurrent | `recurrent.Zoneout`, `WeightDrop`, `VariationalRNN`, `RecurrentDropoutLSTMCell`, `RecurrentDropoutGRUCell`, `EmbeddingDropout`, `WordDropout`, `ActivationRegularization` |
| Graph | `graph.DropEdge`, `DropNode`, `DropMessage`, `DropGNN` |
| Data | `data.Mixup`, `CutMix`, `ManifoldMixup`, `Cutout`, `HideAndSeek`, `Cutoff` |
| Schedules | `schedulers.EarlySchedule`, `LateSchedule`, `CurriculumSchedule`, `VShapeSchedule`, `depth_profile`, `front_loaded_profile`, `LossDrivenRate`, `compute_budget` |
| Penalties and constraints | `penalties.l1`, `l2`, `elastic_net`, `group_lasso`, `orthogonal`, `OrthogonalityPenalty`, `BigGANOrthogonality`, `SpectralNormPenalty`, `SpectralProjection`, `MaxNorm`, `Parseval`, `L2SP`, `JacobianRegularizer`, `InputGradientPenalty`, `HessianPenalty`, `RKHSLowerBound`, `decay_groups` |
| Losses | `losses.rdrop_loss`, `confidence_penalty`, `VATLoss`, `MeanTeacher`, `PiModel`, `TemporalEnsemble`, `FraternalDropout`, `ExpectationLinear`, `R3F`, `MultiSampleDropout`, `DeCov`, `VICReg`, `Flooding` |
| Optimization | `optim.SAM` (also ASAM), `FriendlySAM`, `GSAM`, `GradientNoise`, `EarlyStopping`, `PrecheltStopping` |

- [docs/METHODS.md](docs/METHODS.md): method cards covering mask distributions (or what the method acts on),
  training and inference behavior, references, and implementation choices. When the paper leaves a detail
  out or disagrees with its own code, the card tells you which choice was made here.
- [docs/CATALOG.md](docs/CATALOG.md): a searchable index of 119 regularization methods, including those
  already available in PyTorch and torchvision, with pointers to their implementations.

With the same seed, `Dropout`, `SpatialDropout`, `AlphaDropout`, and `FeatureAlphaDropout` reproduce the
outputs of `torch.nn.functional`. `DropPath`, `DropBlock2d`, and `PatchDropout` do the same for their
counterparts in torchvision and timm.

Activation-based methods can be used as regular layers or as gates. The latter gives them access to
the layer's weights, which Concrete Dropout needs for its regularization term:

```python
weight_reg, dropout_reg = tr.concrete_regularizers(dataset_size=512, classification=True)
net = tr.convert(network(), tr.ConcreteDropout(weight_reg, dropout_reg))
loss = nn.functional.cross_entropy(net(x), y) + tr.penalty(net)
mean, std = tr.mc_predict(net, x_val, samples=20, transform=lambda out: out.softmax(-1))
print(tuple(mean.shape), tuple(std.shape))
```

```text
(512, 4) (512, 4)
```

## Schedules

A schedule controls the rate over training steps; a depth profile controls it across layers.
The scheduler multiplies the two and updates the layers for you.

```python
from torchregularizer import schedulers as S

blocks = nn.ModuleList([tr.DropPath() for _ in range(12)])          # one per residual branch
scheduler = S.RegularizationScheduler(S.find_regularizers(blocks, tr.DropPath),
                                      S.EarlySchedule(1.0, cutoff=0.2), total_steps=1000,
                                      scale=S.depth_profile(12, 0.1))
print([round(v, 3) for v in scheduler.current()])
for _ in range(100):
    scheduler.step()                                                 # once per training step
print([round(v, 3) for v in scheduler.current()])
print(S.front_loaded_profile(12, mean_rate=0.1, max_rate=0.3))
```

```text
[0.0, 0.009, 0.018, 0.027, 0.036, 0.045, 0.055, 0.064, 0.073, 0.082, 0.091, 0.1]
[0.0, 0.005, 0.009, 0.014, 0.018, 0.023, 0.027, 0.032, 0.036, 0.041, 0.045, 0.05]
[0.3, 0.3, 0.3, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

<p align="center">
  <img src="docs/figures/schedules.png" width="880" alt="Six schedules over training time, and the drop rates the scheduler writes into twelve layers">
</p>

The scheduler can update any numeric attribute. For example, set `attribute="gamma"` to schedule the
targeted fraction of Targeted Dropout.

`S.compute_budget(profile, schedule, total_steps)` returns the mean drop rate across layers and training
steps: the fraction of residual branches that `tr.residual_drop_path` skips computing.
If you'd rather let the training loss drive the rate, use `S.LossDrivenRate`.

## Losses, penalties, and optimizers

```python
from torchregularizer import losses, penalties

net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), tr.Dropout(0.3), nn.Linear(64, 4)).train()
logits1, logits2 = losses.two_passes(net, x)                         # two passes with different masks
loss = tr.rdrop_loss(logits1, logits2, y, alpha=1.0) + 1e-4 * penalties.group_lasso(net)
optimizer = torch.optim.AdamW(penalties.decay_groups(net, weight_decay=0.05), lr=1e-3)
```

`decay_groups` excludes biases, normalization parameters, and gate parameters from weight decay.
L2 in the loss and decoupled weight decay in AdamW are not interchangeable under adaptive optimization,
so they have separate APIs.

Not every regularizer belongs in `nn.Sequential`. Some live in the training loop.
Here's where Mixup, VAT, SAM, and a max-norm constraint go. They share a loop for the sake of the example;
you don't need to use them together.

```python
from torchregularizer import data, optim

net = network()
sam = optim.SAM(torch.optim.SGD(net.parameters(), lr=0.1), rho=0.05)   # wraps any optimizer
mix = data.Mixup(alpha=0.4)
vat = losses.VATLoss(eps=1.0, xi=1e-2)
clip = penalties.MaxNorm(net, max_norm=3.0)
for _ in range(20):
    mixed, index, lam = mix(x)                                       # the batch mixed with a shuffled copy

    def closure():                                                   # SAM needs the gradient at two points
        sam.zero_grad()
        loss = data.mixed_loss(nn.functional.cross_entropy, net(mixed), y, index, lam) + vat(net, x)
        loss.backward()
        return loss

    sam.step(closure)
    clip.step()                                                      # a constraint: project after the update
print(sam)
```

```text
SAM(SGD, rho=0.05, adaptive=False, norm=2)
```

It's easier to see what regularization does when there are only two dimensions to worry about.
The figure below uses the same network and synthetic data for eight setups: one unregularized model
and seven with a different regularizer each. The numbers are mean test accuracies over five runs.

This is a decision-boundary demo, not a leaderboard.

<p align="center">
  <img src="docs/figures/decision_boundaries.png" width="880" alt="Decision boundaries of one network on toy data, trained without a regularizer and with each of seven">
</p>

## Recurrent networks and graphs

```python
from torchregularizer import graph, recurrent

lstm = recurrent.WeightDrop(nn.LSTM(8, 16, batch_first=True), p=0.5)   # DropConnect on the recurrent weights
output, _ = lstm(torch.randn(4, 10, 8))
loss = recurrent.activation_regularization(output, alpha=2.0)        # AR; TAR is the temporal form

edges = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 0], [1, 0, 2, 1, 3, 2, 0, 3]])    # a ring of four nodes
torch.manual_seed(0)
kept = graph.drop_edge(edges, 0.5, undirected=True)                  # both directions of an edge go together
print(tuple(output.shape), kept.tolist())
```

```text
(4, 10, 16) [[1, 2, 2, 3], [2, 1, 3, 2]]
```

Graph regularizers operate directly on an edge index. No graph-learning library required.
`graph.GraphConv` is a minimal reference layer that works with all of them.

## Did the gate actually help?

A connection-wise gate `kappa` has two components: its *scale* (the mean, `kappa_bar`) and its
*allocation* (the deviation from that mean). Uniform DropConnect has the former but not the latter.

<p align="center">
  <img src="docs/figures/keep_maps.png" width="880" alt="Keep probabilities of the connections of one layer under eight gates">
</p>

Same layer (20 inputs, 64 hidden units), eight different gates. The mean of each map gives the scale;
the pattern tells you which connections the gate prefers.
Use `tr.analysis.keep_probabilities(model)` to get these maps yourself.

To find out what that pattern is worth, compare three models on the same test data:

| Model | Scale | Allocation |
|---|---|---|
| Adaptive gate | Its own `kappa_bar` | Learned |
| Scale-matched control | The same `kappa_bar` | Uniform |
| Tuned uniform baseline | Best uniform keep rate | Uniform |

```
structure gain = risk(matched control) - risk(gate)             what the allocation is worth
scale cost     = risk(matched control) - risk(tuned baseline)   what the gate loses by its scale
net gain       = structure gain - scale cost = risk(tuned baseline) - risk(gate)
```

First, sweep the uniform keep rate. A baseline deserves a little hyperparameter tuning too.

```python
from torchregularizer import analysis as A

seeds = range(3)
landscape = A.keep_rate_sweep(
    lambda keep: [risk(train(tr.convert(network(s), tr.FixedGate(keep)))) for s in seeds],
    keeps=[0.5, 0.7, 0.9, 1.0])
print(landscape)
```

Then train the adaptive gate and its scale-matched control using the same seeds:

```text
  keep        risk       std  runs
   0.5     0.47478   0.00931  3
   0.7     0.29656   0.00858  3
   0.9     0.25111    0.0121  3  <- best
     1     0.27252    0.0208  3
```

```python
gated = [train(tr.convert(network(s), tr.TargetedDropout(gamma=0.5, alpha=0.5))) for s in seeds]
control = A.ScaleMatchedControl.from_models(gated)          # the mean keep rate of the trained gates
print(control)
matched = [train(control.build(network(s))) for s in seeds]  # uniform DropConnect at that rate
tuned = [train(tr.convert(network(s), tr.FixedGate(landscape.best_keep))) for s in seeds]
print(A.decompose_gain([risk(m) for m in gated], [risk(m) for m in matched], [risk(m) for m in tuned],
                       paired=True))
```

```text
ScaleMatchedControl(keep=0.7500, scaling='expectation', match='mean_keep_rate', method='Targeted Dropout')
risk of the gate               0.2700
risk of the matched control    0.2798
risk of the tuned baseline     0.2511
structure gain                 +0.009761 +- 0.0036
scale cost                     +0.02864 +- 0.0024
net gain                       -0.01888 +- 0.0033
(+- one standard error, paired differences; runs: 3, 3, 3)
```

Well, that's awkward. Targeted Dropout learns a useful allocation (`structure gain > 0`), but its
choice of scale costs more than the allocation saves. The tuned uniform baseline still wins.

A head-to-head comparison would have told us only the last line. Now we know why.

> For a real experiment, tune the uniform keep rate on a validation split and report results on a separate
> test split. This toy example reuses a single held-out set to keep things short.

`A.budget_matched(candidates, target)` selects a gate setting with a mean keep rate at or below the
tuned uniform rate, targeting the operating point with the smallest scale cost under the budget-matching
protocol.

### Is there any room left for a better gate?

*Structural room* is the loss that an optimal allocation could recover at a fixed scale, under a
quadratic approximation of the loss as a function of the gate. It depends on the data and the network,
not on the regularizer being evaluated.

*Alignment* (`rho`) measures the curvature-weighted correlation between the learned allocation and
the optimal one. Under that quadratic model, the gain is bounded by `rho^2 * room`.

```python
room = A.estimate_room(tuned[0], (x_val, y_val))            # the tuned uniform baseline, held-out data
print(room)
```

```text
structural room       1.23622  (469% of the held-out loss 0.263487)
  cross-fitted        1.23622  (std over 20 divisions: 0.2)
  plug-in             2.58425
  feasible in [0, 1]  0.353498
  held out            0.0995981  (std over divisions: 0.048)
  samples 512, gated connections 1536, mean keep 0.9
  note: the estimate is larger than the loss itself, so the quadratic model is being extrapolated;
        read it as an ordering of data sets, and check it with the oracle gate
```

Yes, that's 469%. No, the model cannot actually recover more loss than it has.

There are four estimates in the report:

- **Plug-in:** the raw estimate, inflated by gradient sampling noise (here, by roughly half the ratio
  of connections to samples).
- **Cross-fitted:** removes that sampling-noise bias.
- **Feasible:** constrains keep probabilities to `[0, 1]`.
- **Held out:** fits an allocation on one half of the sample and measures its gain on the other.

With three connections per sample and a confident network, even the cross-fitted estimate exceeds
the held-out loss. The quadratic approximation is being pushed well beyond its useful range.
The report flags this rather than pretending the number is an achievable improvement.

```python
print(A.estimate_alignment(gated[0], (x_val, y_val)))
```

```text
alignment rho         +0.1042   (cross-fitted: +0.1586)
relative size r       0.1097
predicted gain        +0.0258706   (bound rho^2 * room: 0.0259427)
room (cross-fitted)   1.03126,  plug-in 2.38948
mean keep             0.75
```

To see how much of that room is actually recoverable, retrain with the oracle allocation from the
same initial weights:

```python
gate = room.curvature.oracle_gate()                         # kappa_bar * 1 + delta*, kept inside [0, 1]
oracle = train(tr.convert(network(0), lambda name, layer: tr.FixedGate(gate[name])))
print(f"oracle gate {risk(oracle):.4f}   uniform gate at the same mean {risk(tuned[0]):.4f}")
```

```text
oracle gate 0.2455   uniform gate at the same mean 0.2635
```

The oracle helps, but recovers only a small fraction of the estimated room. That's precisely why
the oracle check is here.

See [docs/ANALYSIS.md](docs/ANALYSIS.md) for definitions and implementation conventions.
The room and alignment estimators support gated linear layers, including token-wise projections.
Convolutional gates are currently skipped with a warning.

A note on continuous noise (Gaussian, uniform, hard concrete): there is no Bernoulli keep probability
to report, so the library uses the *equivalent* keep probability `E[m]^2 / E[m^2]`.
It reduces to `kappa` for Bernoulli masks and matches the signal-to-noise ratio for other distributions.
Scale-matched controls for these methods come with a warning.

## Bring your own gate

Implement two things: the keep probability of each connection and how to sample a mask.
Here's a toy magnitude-based gate:

```python
class MagnitudeGate(tr.MaskGenerator):
    """Toy gate: large weights are kept more often."""

    def keep_probability(self, weight):
        size = weight.detach().abs()
        return torch.sigmoid(4.0 * (size / size.mean() - 0.5))

    def sample(self, weight):
        return self._bernoulli(self.keep_probability(weight), weight)


toy = train(tr.convert(network(), MagnitudeGate()))
print(round(A.mean_keep(toy), 3), tuple(tr.fold(toy)(x_val).shape))
```

```text
0.621 (512, 4)
```

That's it. Evaluation mode, folding, keep-rate statistics, scale-matched controls, structural room,
and alignment all work with the new gate. To create it by name, give the class a `MethodInfo`
and decorate it with `tr.register`.

## Examples

Six runnable scripts in `examples/`. All use synthetic data and finish in seconds on a CPU.

| Script | What it does |
|---|---|
| `01_tour_of_methods.py` | Trains the same network with every gate and shows what each one does. |
| `02_scale_matched_protocol.py` | Runs the full scale-matched comparison, from the keep-rate sweep to the oracle gate. |
| `03_schedules_and_consistency.py` | Combines time- and depth-dependent stochastic depth with R-Drop. |
| `04_custom_gate.py` | Writes a custom gate and runs the same analysis used for built-in gates. |
| `05_training_step_regularizers.py` | Shows where Mixup, VAT, flooding, input-gradient penalties, SAM, max-norm constraints, and early stopping fit in a training step. |
| `06_graph_dropping.py` | Runs Dropout, DropEdge, DropNode, DropMessage, and DropGNN on a random graph. |

The figures in this README were generated with TorchRegularizer itself. To regenerate them,
run `python tools/make_figures.py` (requires matplotlib and Pillow).

## References

<details>
<summary><b>Classical stochastic regularization</b></summary>

- **Dropout / Gaussian Dropout / MaxNorm** — Srivastava et al. (2014). [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html). *JMLR*.
- **DropConnect** — Wan et al. (2013). [Regularization of Neural Networks using DropConnect](https://proceedings.mlr.press/v28/wan13.html). *ICML*.
- **Fast Dropout** — Wang and Manning (2013). [Fast Dropout Training](https://proceedings.mlr.press/v28/wang13a.html). *ICML*.
- **Gaussian noise** — Bishop (1995). [Training with Noise is Equivalent to Tikhonov Regularization](https://doi.org/10.1162/neco.1995.7.1.108). *Neural Computation*.
- **Spatial Dropout** — Tompson et al. (2015). [Efficient Object Localization Using Convolutional Networks](https://openaccess.thecvf.com/content_cvpr_2015/html/Tompson_Efficient_Object_Localization_2015_CVPR_paper.html). *CVPR*.
- **Alpha Dropout / Feature Alpha Dropout** — Klambauer et al. (2017). [Self-Normalizing Neural Networks](https://arxiv.org/abs/1706.02515). *NeurIPS*.
- **Monte Carlo Dropout** — Gal and Ghahramani (2016). [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html). *ICML*.
- **Mixout** — Lee, Cho and Kang (2020). [Mixout: Effective Regularization to Finetune Large-scale Pretrained Language Models](https://arxiv.org/abs/1909.11299). *ICLR*.

</details>

<details>
<summary><b>Adaptive stochastic regularization</b></summary>

- **Standout** — Ba and Frey (2013). [Adaptive Dropout for Training Deep Neural Networks](https://proceedings.neurips.cc/paper_files/paper/2013/hash/7b5b23f4aadf9513306bcd59afb6e4c9-Abstract.html). *NeurIPS*.
- **Nested Dropout** — Rippel, Gelbart and Adams (2014). [Learning Ordered Representations with Nested Dropout](https://arxiv.org/abs/1402.0915). *ICML*.
- **Variational Dropout** — Kingma, Salimans and Welling (2015). [Variational Dropout and the Local Reparameterization Trick](https://arxiv.org/abs/1506.02557). *NeurIPS*.
- **Evolutional Dropout** — Li, Gong and Yang (2016). [Improved Dropout for Shallow and Deep Learning](https://arxiv.org/abs/1602.02220). *NeurIPS*.
- **Sparse Variational Dropout** — Molchanov, Ashukha and Vetrov (2017). [Variational Dropout Sparsifies Deep Neural Networks](https://proceedings.mlr.press/v70/molchanov17a.html). *ICML*.
- **Concrete Dropout** — Gal, Hron and Kendall (2017). [Concrete Dropout](https://arxiv.org/abs/1705.07832). *NeurIPS*.
- **Information Dropout** — Achille and Soatto (2018). [Information Dropout: Learning Optimal Representations Through Noisy Computation](https://arxiv.org/abs/1611.01353). *IEEE TPAMI*.
- **L0 regularization** — Louizos, Welling and Kingma (2018). [Learning Sparse Neural Networks through L₀ Regularization](https://arxiv.org/abs/1712.01312). *ICLR*.
- **Beta-Bernoulli Dropout** — Lee et al. (2018). [Adaptive Network Sparsification with Dependent Variational Beta-Bernoulli Dropout](https://arxiv.org/abs/1805.10896). *arXiv*.
- **Guided Dropout** — Keshari, Singh and Vatsa (2019). [Guided Dropout](https://doi.org/10.1609/aaai.v33i01.33014065). *AAAI*.
- **Targeted Dropout** — Gomez et al. (2019). [Learning Sparse Networks Using Targeted Dropout](https://arxiv.org/abs/1905.13678). *arXiv*.
- **Advanced Dropout** — Xie et al. (2022). [Advanced Dropout: A Model-Free Methodology for Bayesian Dropout Optimization](https://doi.org/10.1109/TPAMI.2021.3083089). *IEEE TPAMI* (online 2021).
- **SoftDropConnect** — Lyu, Whitlow and Wang (2022). [SoftDropConnect (SDC) -- Effective and Efficient Quantification of the Network Uncertainty in Deep MR Image Analysis](https://arxiv.org/abs/2201.08418). *arXiv*.
- **Dynamic DropConnect** — Yang and Chen (2025). [Dynamic DropConnect: Enhancing Neural Network Robustness through Adaptive Edge Dropping Strategies](https://arxiv.org/abs/2502.19948). *PAKDD*.
- **Layer-adaptive Dropout** — Xu et al. (2025). [Adaptive Dropout: Unleashing Dropout across Layers for Generalizable Image Super-Resolution](https://arxiv.org/abs/2506.12738). *arXiv version*.
- **FreeGate (estimator background)** — Bengio, Léonard and Courville (2013). [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432). *arXiv*. FreeGate itself is a generic control, not a published method.

</details>

<details>
<summary><b>Structured masks and stochastic depth</b></summary>

- **Stochastic Depth / DropPath** — Huang et al. (2016). [Deep Networks with Stochastic Depth](https://arxiv.org/abs/1603.09382). *ECCV*.
- **Swapout** — Singh, Hoiem and Forsyth (2016). [Swapout: Learning an Ensemble of Deep Architectures](https://arxiv.org/abs/1605.06465). *NeurIPS*.
- **Shake-Shake** — Gastaldi (2017). [Shake-Shake Regularization](https://arxiv.org/abs/1705.07485). *arXiv*.
- **Adversarial Dropout** — Park et al. (2018). [Adversarial Dropout for Supervised and Semi-Supervised Learning](https://arxiv.org/abs/1707.03631). *AAAI*.
- **DropBlock** — Ghiasi, Lin and Le (2018). [DropBlock: A Regularization Method for Convolutional Networks](https://arxiv.org/abs/1810.12890). *NeurIPS*.
- **ShakeDrop** — Yamada et al. (2019). [ShakeDrop Regularization for Deep Residual Learning](https://arxiv.org/abs/1802.02375). *IEEE Access*.
- **Spectral Dropout** — Khan, Hayat and Porikli (2019). [Regularization of Deep Neural Networks with Spectral Dropout](https://arxiv.org/abs/1711.08591). *Neural Networks*.
- **LayerDrop** — Fan, Grave and Joulin (2020). [Reducing Transformer Depth on Demand with Structured Dropout](https://arxiv.org/abs/1909.11556). *ICLR*.
- **MaxDropout** — Santos et al. (2020). [MaxDropout: Deep Neural Network Regularization Based on Maximum Output Values](https://arxiv.org/abs/2007.13723). *arXiv version*.
- **Locked Dropout** — see Gal and Ghahramani (2016) and Merity et al. (2018) under recurrent networks.

</details>

<details>
<summary><b>Transformer regularization</b></summary>

- **DropAttention** — Lin et al. (2019). [DropAttention: A Regularization Method for Fully-Connected Self-Attention Networks](https://arxiv.org/abs/1907.11065). *arXiv*.
- **Scheduled DropHead** — Zhou et al. (2020). [Scheduled DropHead: A Regularization Method for Transformer Models](https://aclanthology.org/2020.findings-emnlp.178/). *Findings of EMNLP*.
- **DropKey** — Li et al. (2023). [DropKey for Vision Transformer](https://arxiv.org/abs/2208.02646). *CVPR*.
- **PatchDropout** — Liu et al. (2023). [PatchDropout: Economizing Vision Transformers Using Patch Dropout](https://arxiv.org/abs/2208.07220). *WACV*.
- **Explicit Dropout** — Agrawal, Oleksiienko and Iosifidis (2026). [Explicit Dropout: Deterministic Regularization for Transformer Architectures](https://arxiv.org/abs/2604.20505). *arXiv*.

</details>

<details>
<summary><b>Recurrent network regularization</b></summary>

- **Variational RNN / Locked Dropout** — Gal and Ghahramani (2016). [A Theoretically Grounded Application of Dropout in Recurrent Neural Networks](https://arxiv.org/abs/1512.05287). *NeurIPS*.
- **Recurrent Dropout** — Semeniuta, Severyn and Barth (2016). [Recurrent Dropout without Memory Loss](https://arxiv.org/abs/1603.05118). *COLING*.
- **Zoneout** — Krueger et al. (2017). [Zoneout: Regularizing RNNs by Randomly Preserving Hidden Activations](https://arxiv.org/abs/1606.01305). *ICLR*.
- **Activation Regularization** — Merity, McCann and Socher (2017). [Revisiting Activation Regularization for Language RNNs](https://arxiv.org/abs/1708.01009). *arXiv*.
- **WeightDrop / Embedding Dropout / AR / TAR** — Merity, Keskar and Socher (2018). [Regularizing and Optimizing LSTM Language Models](https://arxiv.org/abs/1708.02182). *ICLR*.

</details>

<details>
<summary><b>Graph neural network regularization</b></summary>

- **DropEdge** — Rong et al. (2020). [DropEdge: Towards Deep Graph Convolutional Networks on Node Classification](https://arxiv.org/abs/1907.10903). *ICLR*.
- **DropNode** — Feng et al. (2020). [Graph Random Neural Networks for Semi-Supervised Learning on Graphs](https://arxiv.org/abs/2005.11079). *NeurIPS*.
- **DropGNN** — Papp et al. (2021). [DropGNN: Random Dropouts Increase the Expressiveness of Graph Neural Networks](https://arxiv.org/abs/2111.06283). *NeurIPS*.
- **DropMessage** — Fang et al. (2023). [DropMessage: Unifying Random Dropping for Graph Neural Networks](https://arxiv.org/abs/2204.10037). *AAAI*.

</details>

<details>
<summary><b>Data-level regularization</b></summary>

- **Cutout** — DeVries and Taylor (2017). [Improved Regularization of Convolutional Neural Networks with Cutout](https://arxiv.org/abs/1708.04552). *arXiv*.
- **Hide-and-Seek** — Singh and Lee (2017). [Hide-and-Seek: Forcing a Network to be Meticulous for Weakly-Supervised Object and Action Localization](https://arxiv.org/abs/1704.04232). *ICCV*.
- **Mixup** — Zhang et al. (2018). [mixup: Beyond Empirical Risk Minimization](https://arxiv.org/abs/1710.09412). *ICLR*.
- **Manifold Mixup** — Verma et al. (2019). [Manifold Mixup: Better Representations by Interpolating Hidden States](https://arxiv.org/abs/1806.05236). *ICML*.
- **CutMix** — Yun et al. (2019). [CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features](https://arxiv.org/abs/1905.04899). *ICCV*.
- **Cutoff** — Shen et al. (2020). [A Simple but Tough-to-Beat Data Augmentation Approach for Natural Language Understanding and Generation](https://arxiv.org/abs/2009.13818). *arXiv version*.

</details>

<details>
<summary><b>Regularization schedules</b></summary>

- **Early regularization** — Golatkar, Achille and Soatto (2019). [Time Matters in Regularizing Deep Networks: Weight Decay and Data Augmentation Affect Early Learning Dynamics, Matter Little Near Convergence](https://arxiv.org/abs/1905.13277). *NeurIPS*.
- **Depth-dependent stochastic depth** — Huang et al. (2016). See *Deep Networks with Stochastic Depth* above.
- **Conditional Dropout with Dynamic Regularization** — Aykaç et al. (2026). [Enhanced Convolutional Neural Networks by Using Adaptive Conditional Dropout with Dynamic Regularization](https://doi.org/10.1038/s41598-026-47812-z). *Scientific Reports*, 16, 23992.

</details>

<details>
<summary><b>Weight penalties and constraints</b></summary>

- **L1** — Tibshirani (1996). [Regression Shrinkage and Selection via the Lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). *JRSS B*.
- **L2** — Hoerl and Kennard (1970). [Ridge Regression: Biased Estimation for Nonorthogonal Problems](https://doi.org/10.1080/00401706.1970.10488634). *Technometrics*.
- **Elastic Net** — Zou and Hastie (2005). [Regularization and Variable Selection via the Elastic Net](https://doi.org/10.1111/j.1467-9868.2005.00503.x). *JRSS B*.
- **Group Lasso** — Yuan and Lin (2006). [Model Selection and Estimation in Regression with Grouped Variables](https://doi.org/10.1111/j.1467-9868.2005.00532.x). *JRSS B*.
- **Parseval** — Cissé et al. (2017). [Parseval Networks: Improving Robustness to Adversarial Examples](https://proceedings.mlr.press/v70/cisse17a.html). *ICML*.
- **Spectral Norm Penalty** — Yoshida and Miyato (2017). [Spectral Norm Regularization for Improving the Generalizability of Deep Learning](https://arxiv.org/abs/1705.10941). *arXiv*.
- **Orthogonality Penalty** — Bansal, Chen and Wang (2018). [Can We Gain More from Orthogonality Regularizations in Training Deep Networks?](https://arxiv.org/abs/1810.09102). *NeurIPS*.
- **L2-SP** — Li, Grandvalet and Davoine (2018). [Explicit Inductive Bias for Transfer Learning with Convolutional Networks](https://arxiv.org/abs/1802.01483). *ICML*.
- **Input Gradient Penalty** — Ross and Doshi-Velez (2018). [Improving the Adversarial Robustness and Interpretability of Deep Neural Networks by Regularizing Their Input Gradients](https://arxiv.org/abs/1711.09404). *AAAI*.
- **BigGAN Orthogonality** — Brock, Donahue and Simonyan (2019). [Large Scale GAN Training for High Fidelity Natural Image Synthesis](https://arxiv.org/abs/1809.11096). *ICLR*.
- **RKHS / Spectral Projection** — Bietti et al. (2019). [A Kernel Perspective for Regularizing Deep Neural Networks](https://arxiv.org/abs/1810.00363). *ICML*.
- **Jacobian Regularization** — Hoffman, Roberts and Yaida (2019). [Robust Learning with Jacobian Regularization](https://arxiv.org/abs/1908.02729). *arXiv*.
- **Decoupled Weight Decay** — Loshchilov and Hutter (2019). [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101). *ICLR*.
- **Hessian Penalty** — Peebles et al. (2020). [The Hessian Penalty: A Weak Prior for Unsupervised Disentanglement](https://arxiv.org/abs/2008.10599). *ECCV*.

</details>

<details>
<summary><b>Consistency losses and representation regularization</b></summary>

- **DeCov** — Cogswell et al. (2016). [Reducing Overfitting in Deep Networks by Decorrelating Representations](https://arxiv.org/abs/1511.06068). *ICLR*.
- **Pi-model / Temporal Ensembling** — Laine and Aila (2017). [Temporal Ensembling for Semi-Supervised Learning](https://arxiv.org/abs/1610.02242). *ICLR*.
- **Confidence Penalty** — Pereyra et al. (2017). [Regularizing Neural Networks by Penalizing Confident Output Distributions](https://arxiv.org/abs/1701.06548). *arXiv*.
- **Expectation-linear Dropout** — Ma et al. (2017). [Dropout with Expectation-linear Regularization](https://arxiv.org/abs/1609.08017). *ICLR*.
- **Mean Teacher** — Tarvainen and Valpola (2017). [Mean Teachers Are Better Role Models: Weight-Averaged Consistency Targets Improve Semi-Supervised Deep Learning Results](https://arxiv.org/abs/1703.01780). *NeurIPS*.
- **Fraternal Dropout** — Zolna et al. (2018). [Fraternal Dropout](https://arxiv.org/abs/1711.00066). *ICLR*.
- **VAT** — Miyato et al. (2019). [Virtual Adversarial Training: A Regularization Method for Supervised and Semi-Supervised Learning](https://arxiv.org/abs/1704.03976). *IEEE TPAMI*.
- **Multi-Sample Dropout** — Inoue (2019). [Multi-Sample Dropout for Accelerated Training and Better Generalization](https://arxiv.org/abs/1905.09788). *arXiv*.
- **Flooding** — Ishida et al. (2020). [Do We Need Zero Training Loss After Achieving Zero Training Error?](https://arxiv.org/abs/2002.08709). *ICML*.
- **R3F** — Aghajanyan et al. (2021). [Better Fine-Tuning by Reducing Representational Collapse](https://arxiv.org/abs/2008.03156). *ICLR*.
- **R-Drop** — Liang et al. (2021). [R-Drop: Regularized Dropout for Neural Networks](https://arxiv.org/abs/2106.14448). *NeurIPS*.
- **VICReg** — Bardes, Ponce and LeCun (2022). [VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning](https://arxiv.org/abs/2105.04906). *ICLR*.

</details>

<details>
<summary><b>Optimization and early stopping</b></summary>

- **Early Stopping** — Prechelt (1998). [Early Stopping — But When?](https://doi.org/10.1007/3-540-49430-8_3). *Neural Networks: Tricks of the Trade*.
- **Gradient Noise** — Neelakantan et al. (2015). [Adding Gradient Noise Improves Learning for Very Deep Networks](https://arxiv.org/abs/1511.06807). *arXiv*.
- **SAM** — Foret et al. (2021). [Sharpness-Aware Minimization for Efficiently Improving Generalization](https://arxiv.org/abs/2010.01412). *ICLR*.
- **ASAM** — Kwon et al. (2021). [ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks](https://arxiv.org/abs/2102.11600). *ICML*.
- **GSAM** — Zhuang et al. (2022). [Surrogate Gap Minimization Improves Sharpness-Aware Training](https://arxiv.org/abs/2203.08065). *ICLR*.
- **Friendly SAM** — Li et al. (2024). [Friendly Sharpness-Aware Minimization](https://arxiv.org/abs/2403.12350). *CVPR*.
</details>

## License

MIT. See [LICENSE](LICENSE).

Using TorchRegularizer in research? Citation details are in [CITATION.cff](CITATION.cff).
