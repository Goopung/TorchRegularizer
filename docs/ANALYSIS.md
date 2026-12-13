# The analysis tools: definitions and choices

This page fixes what the functions of `torchregularizer.analysis` compute. Where a definition leaves room,
the choice the library makes is stated and marked as a choice. Code references are to functions of
`torchregularizer.analysis`, imported below as `A`.

## 1. Gate, scale, allocation

A gated layer uses the weights `W * M` with a random mask `M`. The *gate* `kappa` is the vector of keep
probabilities of all gated connections of the network, `kappa_ij = P(M_ij = 1)`. Write

```
kappa = kappa_bar * 1 + delta,        sum(delta) = 0 .
```

`kappa_bar` is the *scale* of the gate and `delta` its *allocation*. Uniform DropConnect has `delta = 0`.

**Choice: how the mean is pooled.** `kappa_bar` is the mean over all gated connections of the network
(`pooling="connections"`), so a wide layer counts for more than a narrow one. The mean of the per-layer means
is available as `pooling="layers"` and is printed by `A.keep_statistics` next to the pooled mean, because the
two differ whenever layers differ in size and in keep rate. With `match="per_layer"` every layer keeps its own
mean and the allocation sums to zero within each layer.

**Scaling conventions.** Under `scaling="expectation"` (the DropConnect paper) the mask is applied as it
is in training and the layer uses `kappa * W` at inference. Under `scaling="inverted"` (`torch.nn.Dropout`)
the mask is divided by the keep probability in training and the layer uses `W` at inference. A gate and its
control must use the same convention; `A.ScaleMatchedControl` reads it from the gate and refuses a model that
mixes the two.

**Choice: continuous noise.** A mask that is not Bernoulli has no keep probability. The library reports the
*equivalent* keep probability `E[m]^2 / E[m^2]`. For a Bernoulli mask this is `kappa` under both conventions;
for other laws it is the Bernoulli mask with the same ratio of signal to noise. It is a convention for
comparing strengths, not an equivalence of the methods, and the analysis tools warn when it is used.

## 2. The scale-matched comparison

Three models are trained with the same recipe and evaluated on the same test data:

| | scale | allocation | built by |
|---|---|---|---|
| the gate | `kappa_bar` | learned | `tr.convert(model, gate)` |
| the scale-matched control | `kappa_bar` | none | `A.ScaleMatchedControl.from_model(gated).build(model)` |
| the tuned baseline | best uniform rate | none | `A.keep_rate_sweep`, then `tr.FixedGate(rate)` |

```
structure gain  D = R(control)  - R(gate)
scale cost      C = R(control)  - R(tuned)
net gain        G = D - C = R(tuned) - R(gate)
```

`A.decompose_gain(gate, matched, tuned)` takes one risk per model or one per run. With several runs it reports
standard errors: of the difference of two independent means by default, of the mean of the paired differences
with `paired=True` (run `i` of the three models shares its seed).

The control is built *after* the gate has been trained, because the scale of a learned gate is only known
then: `from_model` reads the mean keep probability of the trained gate, `from_models` averages it over seeds.
The control gates the layers that the gate gates, with `tr.FixedGate` in the same scaling convention.

**The operating point.** `A.budget_matched(candidates, target)` returns the smallest threshold whose mean keep
rate after training does not exceed the tuned uniform rate. `candidates` maps thresholds to the measured mean
keep rates, which have to come from training runs.

## 3. The structural room

Take a network with the uniform gate `kappa_bar * 1` and a set of held-out examples. For every gated
connection let

```
psi_ij = - w_ij * dL/dw~_ij              (minus the derivative of the loss with respect to kappa_ij)
a_ij   = 1/2 * w_ij^2 * F_ij             F_ij = mean over examples of the squared per-example gradient
```

where `w~ = kappa * w` is the weight the layer uses and `w` the raw weight. Under the quadratic model
`L(kappa_bar + delta) = L - sum(psi * delta) + sum(a * delta^2)`, the best allocation with `sum(delta) = 0` is

```
delta*_ij = (psi_ij - psi_bar) / (2 a_ij),      psi_bar = sum(psi / a) / sum(1 / a)
```

and it recovers the loss

```
room = 1/4 * sum((psi - psi_bar)^2 / a) .
```

`A.estimate_room(model, data)` returns four numbers, from optimistic to conservative.

| field | what it is |
|---|---|
| `plug_in` | the formula with `psi` and `a` from all examples. Biased upwards: the sampling noise of `psi` adds up to `connections / (2 * examples)`, and close to that much when the mean gradient of a connection is small against its spread |
| `cross_fit` | the examples are divided into two halves; the room is `1/4 * sum((psi1 - psi_bar1) * (psi2 - psi_bar2) / a)` with the averaged curvature, averaged over 20 random divisions. The noise of the two halves is independent, so the bias is gone. It can be negative. **This is the number to report.** |
| `feasible` | the gain of the best allocation whose keep probabilities stay in `[0, 1]`, the exact solution of the quadratic problem with the box constraint |
| `held_out` | the gain, on one half, of the feasible allocation fitted on the other half; what the oracle gate built from this sample can be expected to recover under the quadratic model |

`percent` is the room in percent of the held-out loss.

**Choices.**

- *Damping.* `a` gets `1e-3` times its mean within the layer added (`damping`), so that connections with
  almost no curvature do not dominate.
- *Blocks.* The examples are assigned to 8 balanced blocks at random and a division takes 4 blocks per half.
  Examples that must stay together (crops of one image) can be given as `groups`.
- *What is evaluated.* The network is put in evaluation mode with every gate replaced by the uniform gate,
  through `tr.fixed_gate`, so batch normalization and other layers behave as at test time.
- *Inverted scaling.* For a gate with inverted scaling the uniform gate is the one of that convention: the
  layer uses `W` at inference, and the raw weight of the decomposition is `W / kappa_bar`. This reading is a
  choice of the library; the quadratic model is written for the expectation convention.
- *Zero curvature.* A connection without curvature has no gradient either. It costs and gains nothing and
  takes up budget for free; in the box-constrained problem it is treated as the limit of vanishing curvature.

**When the room exceeds the loss.** A loss cannot fall by more than itself. With few examples per connection
or with a confident network (small squared gradients, hence little curvature), the quadratic model puts
`delta*` far outside `[0, 1]` and the room comes out larger than the loss. `RoomEstimate.extrapolated` is then
`True` and the printed report carries a note. The number still orders data sets by how unevenly their evidence
is spread over the connections; it is not a loss that a gate can recover. Read `feasible` and `held_out`, and
run the oracle check.

**The oracle check.** `room.curvature.oracle_gate()` returns `kappa_bar * 1 + delta*` clipped to `[0, 1]`, one
tensor per layer. Fix the gate at these values with `tr.FixedGate`, retrain from the same initial weights and
compare with the uniform gate at `kappa_bar`. The connections of two networks with different initial weights
do not correspond, so the initial weights must be the same.

**Not covered.** Convolutional gates are skipped with a warning: the estimator needs per-example gradients
of the weights, which it builds from the inputs and the output gradients of fully connected layers (including
those applied to every token of a sequence).

## 4. The alignment of a gate

For a trained gate with allocation `delta`, in the inner product `<u, v>_a = sum(a * u * v)`,

```
rho = <delta, delta*>_a / (|delta|_a * |delta*|_a)          alignment
r   = |delta|_a / |delta*|_a                                 relative size
gain = (2 * rho * r - r^2) * room   <=   rho^2 * room
```

`A.estimate_alignment(model, data)` computes all of it within one network: it reads the gate of `model`,
replaces it by the uniform gate of its mean, collects `psi` and `a` on `data` and compares the two
allocations. `predicted_gain` is `sum(psi * delta) - sum(a * delta^2)`, which equals the formula above with the
plug-in room, and `bound` is `rho^2` times the plug-in room (zero for `rho <= 0`).

- `rho` uses the plug-in `delta*`, whose sampling noise pulls `rho` towards zero.
- `rho_cross_fit` replaces `|delta*|_a^2` by the cross-fitted room. **This is an addition of the library**; it
  is undefined when the cross-fitted room is not positive and it can exceed one by chance.
- A gate whose keep probabilities agree to within `1e-7` of their mean is uniform, and its alignment is
  undefined (`defined=False`).
- For gates that depend on the input (Standout), the keep probabilities are averaged over `data` first.

## 5. Other tools

| function | what it gives |
|---|---|
| `A.keep_statistics(model)` | mean, spread and range of the keep probabilities per layer and pooled |
| `A.mask_statistics(layer)` | sampled mean, variance and equivalent keep probability of the mask of one layer |
| `A.keep_rate_sweep(evaluate, keeps)` | risk of uniform DropConnect at each rate (the regularization landscape) |
| `A.effective_rank(weight)` | exponential of the entropy of the normalized singular values |
| `A.overhead(model)` | parameters of the network and of its gates |
| `A.time_forward(model, inputs)` | seconds per forward pass |
| `A.generalization_gap(train, test)` | their difference |

A `Curvature` object can be stored with `torch.save(curvature.state_dict(), path)` and restored with
`A.Curvature.from_state_dict`, so that the gradients of a large network are collected once.
