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

## License

MIT. See [LICENSE](LICENSE).

Using TorchRegularizer in research? Citation details are in [CITATION.cff](CITATION.cff).
