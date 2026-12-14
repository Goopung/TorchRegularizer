# TorchRegularizer
[![PyPI version](https://img.shields.io/pypi/v/torchregularizer.svg)](https://pypi.org/project/torchregularizer/)
[![PyPI downloads](https://img.shields.io/pypi/dm/torchregularizer.svg)](https://pypi.org/project/torchregularizer/)

PyTorch 正则化工具箱。收了 91 张方法卡片，也写了一套工具来检查这些方法到底有没有用。

毕竟，`dropout=0.5` 不是什么祖传常数。

[English](README.md)

<p align="center">
  <img src="docs/figures/mask_gallery.gif" width="880" alt="同一张图经过库里的十一种正则化方法">
</p>

*拿同一张图试了 11 种正则化方法，每帧重新采样。一小块像素代表一个单元，一个颜色通道代表一张特征图。
DropPath 用的是四张图组成的 mini-batch；Mixup 和 CutMix 混入的是另一张特写。*

这个库主要做三件事，可以分开用：

- **Regularizers** — 91 张方法卡片，11 个方法族。经典 Dropout、DropConnect、各种可学习门控、结构化掩码、注意力 / RNN / GNN 正则化、数据混合、损失项、约束和优化器都在这里。每个方法附定义和论文出处。
- **Schedulers** — 按训练步数、网络深度调整正则化强度，不必再让每一层共享一个写死的丢弃率。
- **Analysis** — 尺度匹配对照、结构增益与尺度代价、结构空间估计，以及门控的对齐度。

写这个库主要是为了最后一项。自适应正则化既能改变整体强度，也能改变正则化在连接间的分配。如果 baseline 的丢弃率没调好，一个复杂的门控可能只是赢在了一个超参数上。

所以，先给它找个公平的对手，再看门控学到了什么。详见[结构分析](#门控到底学到了什么)。

## Installation

## 安装

TorchRegularizer 现已发布至 [PyPI](https://pypi.org/project/torchregularizer/)，可直接通过 pip 安装：

```bash
pip install torchregularizer
```

更新至最新版本：

```bash
pip install --upgrade torchregularizer
```

也可以在项目根目录下从源码安装：

```
pip install .
```

在仓库根目录执行即可。唯一的运行依赖是 PyTorch >= 2.0。

## Quick start

下面的例子用合成数据，CPU 上几秒就能跑完。不需要 GPU，也不用先下载一个几十 GB 的数据集。输出仅供演示，不是 benchmark。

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

常用的就这四个 API：

- `tr.convert(model, gate)`：给 `nn.Linear`（也可选 `nn.Conv2d`）装上门控，保留原有参数。每层会复制一份 `gate` 模板，也可以传入 `(name, layer) -> gate` 为不同层挑选方法。
- `tr.param_groups(model, gate_lr=...)`：把普通参数和门控参数分组；后者使用独立的学习率，不参与 weight decay。
- `tr.penalty(model)`：收集模型中的附加损失（KL、L0、Concrete Dropout 的正则项等）。没有就返回 `0`。
- `tr.fold(model)`：将推理时的门控折叠进权重，得到只含普通层的模型。

`train()` 时采样掩码，`eval()` 时取掩码的期望。除非方法本身要求推理时也采样，否则每次评估都是确定性的。

## Methods

<p align="center">
  <img src="docs/figures/families.png" width="880" alt="库里的 91 个方法分属十一个方法族，每个方法族用其中一个方法的实际效果来表示">
</p>

*11 个方法族，各挑一个代表方法画出来。图中的数字是方法卡片数。*

记不住类名很正常，直接问注册表：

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

掩码和噪声层可以直接从 `tr` 取（如 `tr.DropConnect`）；其余方法放在相应的子包中（如 `tr.losses.VICReg`、`tr.optim.SAM`）。

| 类别 | 类 |
|---|---|
| 经典方法 | `Dropout`、`GaussianDropout`、`SpatialDropout`、`AlphaDropout`、`FeatureAlphaDropout`、`DropConnect`、`GaussianWeightNoise`、`GaussianActivationNoise`、`Mixout`、`FastDropoutLinear`、蒙特卡洛 Dropout（`mc_predict`） |
| 自适应 | `Standout`、`ConcreteDropout`、`VariationalDropout`（含稀疏版）、`GaussianVariationalDropout`、`AdvancedDropout`、`BetaBernoulliDropout`、`InformationDropout`、`EvolutionalDropout`、`NestedDropout`、`LayerAdaptiveDropout`、`GuidedDropout`、`TargetedDropout`、`SoftDropConnect`、`DynamicDropConnect`、`L0Gate`、`FreeGate` |
| 结构化 | `DropPath`（`StochasticDepth`）、`DropBlock2d`、`LayerDrop`、`LockedDropout`、`ShakeShake`、`ShakeDrop`、`Swapout`、`MaxDropout`、`SpectralDropout`、`AdversarialDropout` |
| Transformer | `DropKey`、`DropHead`、`DropAttention`、`PatchDropout`、`ExplicitDropout`、`residual_drop_path` |
| 循环网络 | `recurrent.Zoneout`、`WeightDrop`、`VariationalRNN`、`RecurrentDropoutLSTMCell`、`RecurrentDropoutGRUCell`、`EmbeddingDropout`、`WordDropout`、`ActivationRegularization` |
| 图网络 | `graph.DropEdge`、`DropNode`、`DropMessage`、`DropGNN` |
| 数据 | `data.Mixup`、`CutMix`、`ManifoldMixup`、`Cutout`、`HideAndSeek`、`Cutoff` |
| 调度 | `schedulers.EarlySchedule`、`LateSchedule`、`CurriculumSchedule`、`VShapeSchedule`、`depth_profile`、`front_loaded_profile`、`LossDrivenRate`、`compute_budget` |
| 惩罚项与约束 | `penalties.l1`、`l2`、`elastic_net`、`group_lasso`、`orthogonal`、`OrthogonalityPenalty`、`BigGANOrthogonality`、`SpectralNormPenalty`、`SpectralProjection`、`MaxNorm`、`Parseval`、`L2SP`、`JacobianRegularizer`、`InputGradientPenalty`、`HessianPenalty`、`RKHSLowerBound`、`decay_groups` |
| 损失 | `losses.rdrop_loss`、`confidence_penalty`、`VATLoss`、`MeanTeacher`、`PiModel`、`TemporalEnsemble`、`FraternalDropout`、`ExpectationLinear`、`R3F`、`MultiSampleDropout`、`DeCov`、`VICReg`、`Flooding` |
| 优化 | `optim.SAM`（含 ASAM）、`FriendlySAM`、`GSAM`、`GradientNoise`、`EarlyStopping`、`PrecheltStopping` |

- [METHODS.md](docs/METHODS.md) — 每个方法的定义、作用对象、掩码分布、训练 / 推理行为和出处。论文没交代清楚的细节，以及论文和官方代码对不上的地方，也有记录。毕竟复现时遇到的麻烦不一定都叫 bug。
- [CATALOG.md](docs/CATALOG.md) — 119 个正则化方法的索引，包括 PyTorch 和 torchvision 已经实现的那些，方便查找。

关于和现有实现的兼容性：在相同的随机种子下，`Dropout`、`SpatialDropout`、`AlphaDropout`、`FeatureAlphaDropout` 与 `torch.nn.functional`
给出相同的数值，`DropPath`、`DropBlock2d`、`PatchDropout` 与 torchvision、timm 里对应的实现给出相同的数值。

激活正则化既可以直接放进网络，也可以通过 `convert()` 挂到现有层上。后者允许方法访问该层权重，例如 Concrete Dropout 就需要它来计算正则项：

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

## Schedulers

学习率都能 schedule，丢弃率当然也可以。

时间调度决定当前训练步的强度，深度分布决定各层的强度，调度器将两者相乘后写入各层：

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
  <img src="docs/figures/schedules.png" width="880" alt="六种随训练时间变化的调度，以及调度器写进十二层的丢弃率">
</p>

调度器不限于 `p`。例如，指定 `attribute="gamma"` 就可以调整 Targeted Dropout 的目标比例。

`S.compute_budget(profile, schedule, total_steps)` 返回跨层、跨训练步的平均丢弃率，也就是 `tr.residual_drop_path` 跳过计算的残差分支比例。想让 loss 决定丢弃率而不是训练步数的话，用 `S.LossDrivenRate`。

## Losses, penalties & optimizers

```python
from torchregularizer import losses, penalties

net = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), tr.Dropout(0.3), nn.Linear(64, 4)).train()
logits1, logits2 = losses.two_passes(net, x)                         # two passes with different masks
loss = tr.rdrop_loss(logits1, logits2, y, alpha=1.0) + 1e-4 * penalties.group_lasso(net)
optimizer = torch.optim.AdamW(penalties.decay_groups(net, weight_decay=0.05), lr=1e-3)
```

`decay_groups` 会把 bias、归一化层参数和门控参数排除在 weight decay 之外。顺便提醒一下，在自适应优化器里，往 loss 加 L2 和 AdamW 的 decoupled weight decay 不是一回事，这里也没有把它们当成一回事。

有些方法不是 `nn.Module` 式的插拔层，需要动一下训练循环。下面把四种方法塞进同一个训练步，看看各自该写在哪。它们可以独立使用，不建议为了凑满这段代码而全部打开。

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

为了看看正则化到底改变了什么，同一个小网络在同一份二维合成数据上训练八次：一次不加正则化，其余七次各加一种。下图展示决策边界，数字为五次运行的平均测试准确率。

只是个 toy example，请不要拿它去更新 SOTA 表格。

<p align="center">
  <img src="docs/figures/decision_boundaries.png" width="880" alt="同一个网络在玩具数据上的决策边界：不加正则化，以及分别加上七种正则化">
</p>

## RNNs & GNNs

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

图正则化直接操作 `edge_index`，不需要额外安装图学习框架。仓库里还放了一个简单的参考层 `graph.GraphConv`，可以直接配合这些方法使用。

## 门控到底学到了什么？

假设一个方法给每条连接都学了一个保留概率 `kappa`。这组概率包含两部分：整体尺度（均值 `kappa_bar`）和连接间的分配（各自偏离均值的部分）。均匀 DropConnect 的后一项为零。

门控画得再漂亮，也不代表它比一个调过保留率的 DropConnect 更好。

<p align="center">
  <img src="docs/figures/keep_maps.png" width="880" alt="八种门控下同一层各条连接的保留概率">
</p>

上图是同一个小网络（20 个输入、64 个隐藏单元）的同一层，用八种门控分别训练。每张图的均值是尺度，图案是分配。想看自己的模型，可以调用 `tr.analysis.keep_probabilities(model)`。

比较时需要三个模型：

| 模型 | 尺度 | 分配 |
|---|---|---|
| 门控 | 它自己的 `kappa_bar` | 学出来的 |
| 尺度匹配的对照 | 相同的 `kappa_bar` | 无 |
| 调优后的基线 | 最好的均匀保留率 | 无 |

```
structure gain = risk(matched control) - risk(gate)             what the allocation is worth
scale cost     = risk(matched control) - risk(tuned baseline)   what the gate loses by its scale
net gain       = structure gain - scale cost = risk(tuned baseline) - risk(gate)
```

`structure gain` 是分配本身带来的收益；`scale cost` 是选择了这个尺度付出的代价。两者一减，才是相对调优基线真正赚到的东西。

先扫一遍均匀保留率：

```python
from torchregularizer import analysis as A

seeds = range(3)
landscape = A.keep_rate_sweep(
    lambda keep: [risk(train(tr.convert(network(s), tr.FixedGate(keep)))) for s in seeds],
    keeps=[0.5, 0.7, 0.9, 1.0])
print(landscape)
```

```text
  keep        risk       std  runs
   0.5     0.47478   0.00931  3
   0.7     0.29656   0.00858  3
   0.9     0.25111    0.0121  3  <- best
     1     0.27252    0.0208  3
```

再训练自适应门控、尺度匹配对照和调优基线：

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

结果有点尴尬：结构增益是正的，净增益却是负的。Targeted Dropout 确实学到了有用的分配，可惜选的尺度把收益吃掉了，最后还是输给均匀基线。只比较最终风险，就只能看到最后一行。

> **Note:** 正式实验请在验证集上选择均匀保留率，在独立测试集上报告结果。这里为了演示 API，两者共用了一份留出数据。

`A.budget_matched(candidates, target)` 可以从候选设置中选取平均保留率不超过目标（调优后的均匀保留率）的门控工作点，用于控制尺度代价。

### Structural room & alignment

有些任务值得学一个门控，有些可能不值得。先估计一下还有多少提升空间。

- **Structural room**：固定尺度后，最优分配可以挽回多少损失。用损失关于门控的二次模型来估计，取决于数据和网络，而不是某个具体正则化方法。
- **Alignment (`rho`)**：实际分配与最优分配之间的曲率加权相关系数。在该二次模型下，增益上界为 `rho^2 * room`。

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

报告里有四种估计：

- `plug-in`：直接估计，容易被梯度采样噪声抬高。
- `cross-fitted`：交叉拟合，用来消除这部分偏差。
- `feasible`：把保留概率限制在 `[0, 1]` 内。
- `held out`：在一半样本上拟合分配，用另一半样本检查增益。

是的，上面的 `469%` 没有打错。这个例子的连接数是样本数的三倍，网络预测又很自信，二次近似被外推得太远了。报告会提醒你这一点。`plug-in` 的噪声偏差在这里约为连接数与样本数之比的一半。别把结构空间直接当作可以兑现的 loss 降幅。

再看看学到的门控和最优方向有多接近：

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

最后做个 sanity check：直接把二次模型给出的最优分配装进网络，从相同的初始权重重新训练（oracle gate）：

```python
gate = room.curvature.oracle_gate()                         # kappa_bar * 1 + delta*, kept inside [0, 1]
oracle = train(tr.convert(network(0), lambda name, layer: tr.FixedGate(gate[name])))
print(f"oracle gate {risk(oracle):.4f}   uniform gate at the same mean {risk(tuned[0]):.4f}")
```

```text
oracle gate 0.2455   uniform gate at the same mean 0.2635
```

oracle 的实际收益只有估计值的一小部分。也正因如此，值得多跑这一次。

数学定义和估计细节见 [ANALYSIS.md](docs/ANALYSIS.md)。目前这两个估计量适用于带门控的全连接层，包括作用于每个 token 的线性层。卷积门控暂不参与估计，遇到时会发出警告。

另一个需要留意的细节：高斯、均匀和 hard concrete 这类连续噪声并没有同伯努利掩码完全对应的保留概率。这里用 `E[m]^2 / E[m^2]` 作为等效保留概率。对伯努利掩码它等于 `kappa`，对其他分布则按信噪比折算。为这类方法构建尺度匹配对照时，库会给出警告。

## Bring your own gate

91 张卡片里还没有你想要的方法？可以自己写。继承 `MaskGenerator`，实现两个方法：一个算保留概率，一个采样掩码。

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

评估模式、权重折叠、保留率统计、尺度匹配和结构分析都由库处理，不用为新门控再写一遍。

加上 `MethodInfo` 和 `tr.register` 装饰器，之后也能通过注册表按名字创建。

## Examples

不想从头搭训练循环的话，直接跑 [`examples/`](examples/) 里的脚本。六个例子都用合成数据，CPU 即可。

| 脚本 | 展示什么 |
|---|---|
| `01_tour_of_methods.py` | 同一个网络配上每一种门控各训练一次，看每种门控做了什么 |
| `02_scale_matched_protocol.py` | 尺度匹配比较的完整流程，从保留率扫描到 oracle 门控 |
| `03_schedules_and_consistency.py` | 随时间和深度调度的随机深度，配合 R-Drop 训练 |
| `04_custom_gate.py` | 自己写一个门控，并让它走一遍和内置门控相同的分析 |
| `05_training_step_regularizers.py` | mixup、虚拟对抗训练、flooding、输入梯度惩罚、SAM、max-norm 约束和早停各自接在训练步骤的哪个位置 |
| `06_graph_dropping.py` | 随机图上的 Dropout、DropEdge、DropNode、DropMessage 和 DropGNN |

README 里的图也由库本身生成。运行 `python tools/make_figures.py` 即可重画（需要额外安装 matplotlib 和 Pillow）。

## License

[MIT](LICENSE)。如果在论文里用到了本库，可以参考 [CITATION.cff](CITATION.cff) 引用。
